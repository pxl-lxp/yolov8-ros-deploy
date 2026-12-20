#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从录制好的分段视频里抽帧，给标注用（labelImg / labelme 直接读 images/）。

用法：
    python3 extract_frames.py ~/dataset_raw/rec_20261217_143000 --stride 5
    python3 extract_frames.py <rec_dir> --stride 1 --out ~/dataset_yolo/images

输出：
    <out>/images/seg000_000030.jpg ...
    <out>/frames.txt   每行 "文件名 源视频 帧号 视频内时间(s)"
"""

import argparse
import glob
import os

import cv2


def parse_opt():
    p = argparse.ArgumentParser()
    p.add_argument("rec_dir", help="录制目录（含 seg_*.avi）")
    p.add_argument("--stride", type=int, default=5, help="每 N 帧取一张，默认 5（30fps → 6 张/秒）")
    p.add_argument("--out", default="", help="输出目录，默认 <rec_dir>/frames")
    p.add_argument("--quality", type=int, default=95, help="jpg 质量")
    p.add_argument("--resize", default="", help="可选缩放，如 640x480；留空保持原尺寸")
    return p.parse_args()


def main():
    opt = parse_opt()
    rec_dir = os.path.expanduser(opt.rec_dir)
    out = os.path.expanduser(opt.out) if opt.out else os.path.join(rec_dir, "frames")
    img_dir = os.path.join(out, "images")
    os.makedirs(img_dir, exist_ok=True)

    size = None
    if opt.resize:
        w, h = opt.resize.lower().split("x")
        size = (int(w), int(h))

    segs = sorted(glob.glob(os.path.join(rec_dir, "**", "seg_*.avi"), recursive=True))
    if not segs:
        raise SystemExit("没找到 seg_*.avi，检查目录: %s" % rec_dir)

    total = 0
    with open(os.path.join(out, "frames.txt"), "w") as lst:
        for si, path in enumerate(segs):
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                print("跳过（打不开）:", path)
                continue
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            idx = 0
            saved = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx % opt.stride == 0:
                    if size is not None:
                        frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                    name = "seg%03d_%06d.jpg" % (si, idx)
                    cv2.imwrite(os.path.join(img_dir, name), frame,
                                [int(cv2.IMWRITE_JPEG_QUALITY), opt.quality])
                    lst.write("%s %s %d %.3f\n" % (name, os.path.basename(path), idx, idx / fps))
                    saved += 1
                idx += 1
            cap.release()
            total += saved
            print("%s: %d 帧 → 抽 %d 张" % (os.path.basename(path), idx, saved))

    print("完成：共 %d 张，目录 %s" % (total, img_dir))


if __name__ == "__main__":
    main()
