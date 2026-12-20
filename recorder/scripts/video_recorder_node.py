#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""数据集录制节点：把 /camera/rgb/image_raw 稳定落盘成视频。

设计要点（针对"车一提起来录制就中断"这类问题）：
  1. 图像回调只做 cv_bridge 转换 + 入队，绝不碰磁盘；写盘由独立线程负责。
  2. 队列有界，满了丢最旧帧（并计数），永不阻塞回调 → 节点不会被写盘拖死。
  3. 视频按 --seg-sec 秒切段（默认 60s），每段写完立即 close 收尾；
     进程在任何时刻被杀，最多损失当前这一段，之前的段都能正常播放。
  4. 相机掉线 / 丢帧 / 帧间隔 >1s 不退出，只打 warn 并新开一段继续等。
  5. 磁盘剩余空间低于 --min-free-mb 时体面收尾，不会写满盘把系统搞崩。
  6. Ctrl-C / SIGINT 会走正常收尾流程，写完文件头再退出。
"""

import argparse
import csv
import json
import os
import queue
import shutil
import threading
import time

import cv2
import rospy
from cv_bridge import CvBridge
from sensor_msgs.msg import Image


def parse_opt():
    p = argparse.ArgumentParser(description="YOLO 数据集视频录制节点")
    p.add_argument("--topic", default="/camera/rgb/image_raw", help="图像话题")
    p.add_argument("--out", default=os.path.expanduser("~/dataset_raw"), help="输出根目录")
    p.add_argument("--name", default="", help="本次录制子目录名，默认 rec_时间戳")
    p.add_argument("--duration", type=float, default=600.0, help="录制时长(秒)，<=0 表示不限")
    p.add_argument("--seg-sec", type=float, default=60.0, help="单个分段文件时长(秒)")
    p.add_argument("--fps", type=float, default=30.0, help="写视频用的帧率(仅影响回放速度)")
    p.add_argument("--fourcc", default="MJPG", help="编码，MJPG 最稳；也可试 XVID/H264")
    p.add_argument("--queue", type=int, default=60, help="内存帧缓冲队列长度")
    p.add_argument("--min-free-mb", type=int, default=500, help="磁盘剩余低于此值则收尾")
    p.add_argument("--sub-queue", type=int, default=1, help="ROS 订阅队列(1 表示只取最新帧)")
    p.add_argument("--dry-run", action="store_true", help="只统计不断盘，用于验证链路")
    p.add_argument("--no-csv", action="store_true", help="不写时间戳 csv")
    return p.parse_known_args()[0]


class VideoRecorder(object):
    def __init__(self, opt):
        self.opt = opt
        self.bridge = CvBridge()
        self.q = queue.Queue(maxsize=max(2, opt.queue))
        self.stop_evt = threading.Event()

        self.rec_dir = os.path.join(
            os.path.expanduser(opt.out),
            opt.name or time.strftime("rec_%Y%m%d_%H%M%S"),
        )
        os.makedirs(self.rec_dir, exist_ok=True)

        self.csv_f = None
        self.csv_w = None
        if not opt.no_csv:
            self.csv_f = open(os.path.join(self.rec_dir, "frames.csv"), "w", newline="")
            self.csv_w = csv.writer(self.csv_f)
            self.csv_w.writerow(["index", "segment", "ros_stamp", "wall_time"])

        self.writer = None
        self.seg_path = ""
        self.seg_frames = 0
        self.seg_start = 0.0
        self.seg_index = -1
        self.segments = []

        self.frames_in = 0
        self.frames_written = 0
        self.dropped = 0
        self.last_stamp = None
        self.last_frame_wall = time.time()
        self._last_warn = 0.0

        self.start_wall = time.time()
        self.end_wall = None
        self.stopped_reason = ""
        self.thread = None
        self._lock = threading.Lock()

    # ---------------- ROS 回调：只入队，绝不阻塞 ----------------
    def on_image(self, msg):
        if self.stop_evt.is_set():
            return
        try:
            img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as e:
            rospy.logwarn_throttle(5.0, "cv_bridge 转换失败: %s" % e)
            return
        self.frames_in += 1
        item = (msg.header.stamp.to_sec(), time.time(), img)
        try:
            self.q.put_nowait(item)
        except queue.Full:
            # 丢最旧的，保住最新帧；绝不在这里等待
            try:
                self.q.get_nowait()
                self.dropped += 1
            except queue.Empty:
                pass
            try:
                self.q.put_nowait(item)
            except queue.Full:
                self.dropped += 1

    # ---------------- 分段文件管理 ----------------
    def _open_segment(self, img):
        with self._lock:
            self.seg_index += 1
            path = os.path.join(self.rec_dir, "seg_%03d.avi" % self.seg_index)
            h, w = img.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*self.opt.fourcc)
            wr = cv2.VideoWriter(path, fourcc, self.opt.fps, (w, h))
            if not wr.isOpened():
                raise RuntimeError("VideoWriter 打不开 %s (fourcc=%s)" % (path, self.opt.fourcc))
            self.writer = wr
            self.seg_path = path
            self.seg_frames = 0
            self.seg_start = time.time()
            rospy.loginfo("新分段 %s  %dx%d @ %.0f fps %s",
                          os.path.basename(path), w, h, self.opt.fps, self.opt.fourcc)

    def _close_segment(self):
        with self._lock:
            if self.writer is None:
                return
            self.writer.release()   # 关键：真正写完 AVI 头，文件立即可播放
            self.writer = None
            if self.seg_frames > 0:
                size = os.path.getsize(self.seg_path) if os.path.exists(self.seg_path) else 0
                self.segments.append((os.path.basename(self.seg_path), self.seg_frames, size))
                rospy.loginfo("分段完成 %s  %d 帧  %.1f MB",
                              os.path.basename(self.seg_path), self.seg_frames, size / 1048576.0)

    def _free_mb(self):
        try:
            return shutil.disk_usage(self.rec_dir).free / 1048576.0
        except Exception:
            return 1e9

    def _request_stop(self, reason):
        if not self.stop_evt.is_set():
            self.stopped_reason = reason
            self.stop_evt.set()

    # ---------------- 写盘线程 ----------------
    def run(self):
        deadline = self.start_wall + self.opt.duration if self.opt.duration > 0 else None
        while True:
            if self.stop_evt.is_set() and self.q.empty():
                break
            try:
                stamp, wall, img = self.q.get(timeout=0.5)
            except queue.Empty:
                now = time.time()
                if now - self.last_frame_wall > 5.0 and not self.stop_evt.is_set() \
                        and now - self._last_warn > 10.0:
                    self._last_warn = now
                    rospy.logwarn(
                        "已 %.0f 秒没收到图像（相机掉线 / USB 松了？）录制保持等待，不退出"
                        % (now - self.last_frame_wall))
                if deadline and now > deadline:
                    self._request_stop("duration")
                continue

            self.last_frame_wall = time.time()
            gap = self.last_stamp is not None and (stamp - self.last_stamp) > 1.0
            self.last_stamp = stamp

            try:
                if self.opt.dry_run:
                    self.frames_written += 1
                    continue

                need_new = (
                    self.writer is None
                    or gap
                    or (time.time() - self.seg_start) >= self.opt.seg_sec
                )
                if need_new:
                    self._close_segment()
                    self._open_segment(img)
                    if self._free_mb() < self.opt.min_free_mb:
                        self._request_stop("disk_low")
                self.writer.write(img)
                self.seg_frames += 1
                self.frames_written += 1
                if self.csv_w is not None:
                    self.csv_w.writerow([self.frames_written,
                                         os.path.basename(self.seg_path),
                                         "%.3f" % stamp, "%.3f" % wall])
            except Exception as e:
                rospy.logerr("写盘失败: %s → 停止录制并收尾" % e)
                self._request_stop("write_error: %s" % e)
                break

            if self.frames_written % 150 == 0:
                el = max(1e-6, time.time() - self.start_wall)
                rospy.loginfo("已录 %d 帧 | %.1f FPS | 丢弃 %d | 剩余磁盘 %.1f GB",
                              self.frames_written, self.frames_written / el,
                              self.dropped, self._free_mb() / 1024.0)
                if self._free_mb() < self.opt.min_free_mb:
                    self._request_stop("disk_low")

            if deadline and wall > deadline:
                self._request_stop("duration")

        self._finalize()

    def _finalize(self):
        self._close_segment()
        self.end_wall = time.time()
        el = max(1e-6, self.end_wall - self.start_wall)
        total_mb = sum(s[2] for s in self.segments) / 1048576.0
        summary = {
            "rec_dir": self.rec_dir,
            "topic": self.opt.topic,
            "duration_sec": round(el, 1),
            "frames_received": self.frames_in,
            "frames_written": self.frames_written,
            "frames_dropped": self.dropped,
            "avg_fps": round(self.frames_written / el, 2),
            "segments": [{"file": s[0], "frames": s[1], "bytes": s[2]} for s in self.segments],
            "total_mb": round(total_mb, 1),
            "reason": self.stopped_reason or "finished",
        }
        try:
            with open(os.path.join(self.rec_dir, "meta.json"), "w") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
        except Exception:
            pass
        if self.csv_f is not None:
            self.csv_f.flush()
            self.csv_f.close()
        rospy.loginfo("=" * 60)
        rospy.loginfo("录制结束(%s)：%d 帧 / %.1f 秒 / %.1f FPS / 丢 %d 帧 / %.1f MB / %d 段",
                      summary["reason"], self.frames_written, el,
                      self.frames_written / el, self.dropped, total_mb, len(self.segments))
        rospy.loginfo("输出目录: %s", self.rec_dir)
        rospy.loginfo("=" * 60)

    def start(self):
        self.thread = threading.Thread(target=self.run, name="writer", daemon=True)
        self.thread.start()

    def shutdown(self):
        if not self.stop_evt.is_set():
            self.stopped_reason = "ctrl_c"
        self.stop_evt.set()
        if self.thread is not None:
            self.thread.join(timeout=15.0)


def main():
    opt = parse_opt()
    cv2.setNumThreads(1)          # 别和 TensorRT/相机抢线程
    rospy.init_node("video_recorder", anonymous=False)

    rec = VideoRecorder(opt)
    rospy.on_shutdown(rec.shutdown)
    rospy.Subscriber(opt.topic, Image, rec.on_image,
                     queue_size=max(1, opt.sub_queue), buff_size=2 ** 24)

    if not opt.dry_run and rec._free_mb() < opt.min_free_mb * 2:
        rospy.logwarn("磁盘剩余只有 %.0f MB，可能录不了 10 分钟", rec._free_mb())

    dur_txt = "不限" if opt.duration <= 0 else (
        "%.0f 分钟" % (opt.duration / 60.0) if opt.duration >= 60 else "%.0f 秒" % opt.duration)
    rospy.loginfo("开始录制: topic=%s 时长=%s 分段=%.0fs 输出=%s",
                  opt.topic, dur_txt, opt.seg_sec, rec.rec_dir)

    rec.start()
    rec.thread.join()
    rospy.signal_shutdown("record done")


if __name__ == "__main__":
    main()
