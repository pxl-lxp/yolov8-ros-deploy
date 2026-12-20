#!/usr/bin/env python3
"""ROS1 (Noetic) node: subscribe a camera image, run YOLOv8 ONNX on CPU, publish boxes.

Designed for the WheelTec V550 / Jetson Orin NX bringup:
  in : sensor_msgs/Image  on /camera/rgb/image_raw     (Astra Pro RGB, 640x480)
  out: sensor_msgs/Image  on /yolo/image_raw           (annotated frame, for rqt/web_video_server)
       darknet_ros_msgs/BoundingBoxes on /darknet_ros/bounding_boxes  (drop-in for drive_decision_node)

Also serves a built-in MJPEG preview, so you can watch the boxes in a normal browser with no
X11 forwarding and no extra ROS package:
    http://<car-ip>:8080

Nothing is written to disk. FPS is drawn in the top-right corner.

Usage (on the car):
    python3 yolo_node.py --weights yolov8n_480x640.onnx
    python3 yolo_node.py --weights yolov8n_480x640.onnx --conf 0.3 --http 8080
"""

import argparse
import ast
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import onnxruntime as ort

import rospy
from cv_bridge import CvBridge
from sensor_msgs.msg import Image

try:  # the WheelTec image has darknet_ros_msgs built in the same workspace
    from darknet_ros_msgs.msg import BoundingBox, BoundingBoxes
except Exception:  # pragma: no cover
    BoundingBox = BoundingBoxes = None

COCO80 = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
]


# --------------------------------------------------------------------------- model
def load_names(sess):
    """Class names embedded by export.py, else COCO-80."""
    meta = sess.get_modelmeta().custom_metadata_map or {}
    try:
        names = ast.literal_eval(meta["names"])
        return [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
    except Exception:
        return COCO80


def letterbox(im, new_shape, color=(114, 114, 114), stride=32, auto=True):
    """Ultralytics-style letterbox -> (image, ratio, (pad_left, pad_top))."""
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)
    h0, w0 = im.shape[:2]
    r = min(new_shape[0] / h0, new_shape[1] / w0)
    nw, nh = int(round(w0 * r)), int(round(h0 * r))
    dw, dh = new_shape[1] - nw, new_shape[0] - nh
    if auto:
        dw, dh = int(np.mod(dw, stride)), int(np.mod(dh, stride))
    dw, dh = dw / 2, dh / 2
    if (w0, h0) != (nw, nh):
        im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    if any((top, bottom, left, right)):
        im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return im, r, (left, top)


def nms(boxes, scores, iou_thres):
    """Greedy NMS on xyxy boxes."""
    if not len(boxes):
        return np.zeros(0, dtype=np.int64)
    x1, y1, x2, y2 = boxes.T
    areas = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thres]
    return np.array(keep, dtype=np.int64)


class YOLOOnnx:
    """Minimal YOLOv8 ONNX Runtime wrapper (CPU)."""

    def __init__(self, weights, conf=0.25, iou=0.45, threads=0, agnostic=False):
        self.weights = str(weights)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads if threads > 0 else 0
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(self.weights, sess_options=so, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        shape = self.sess.get_inputs()[0].shape
        self.dynamic = any(isinstance(d, str) for d in shape[2:])
        if self.dynamic:
            raise SystemExit("Dynamic-shape ONNX is not supported here; export a fixed 480x640 model.")
        self.in_h, self.in_w = int(shape[2]), int(shape[3])
        self.auto = True  # 480x640 == native camera aspect, stride-aligned padding adds nothing
        self.names = load_names(self.sess)
        self.nc = len(self.names)
        self.conf, self.iou, self.agnostic = conf, iou, agnostic

    def preprocess(self, frame):
        im, r, pad = letterbox(frame, (self.in_h, self.in_w), auto=self.auto)
        im = im[:, :, ::-1].transpose(2, 0, 1)  # BGR->RGB, HWC->CHW
        im = np.ascontiguousarray(im, dtype=np.float32) / 255.0
        return im[None], r, pad

    def postprocess(self, out, r, pad, shape):
        pred = out[0].T
        boxes, scores = pred[:, :4], pred[:, 4:]
        conf = scores.max(1)
        keep = conf > self.conf
        if not keep.any():
            return np.zeros((0, 6), dtype=np.float32)
        boxes, scores, conf = boxes[keep], scores[keep], conf[keep]
        cls = scores.argmax(1)
        cx, cy, w, h = boxes.T
        xyxy = np.stack((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), 1)
        xyxy[:, [0, 2]] -= pad[0]
        xyxy[:, [1, 3]] -= pad[1]
        xyxy /= r
        H, W = shape[:2]
        xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, W - 1)
        xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, H - 1)

        if self.agnostic:
            idx = nms(xyxy, conf, self.iou)
            dets = np.concatenate((xyxy[idx], conf[idx, None], cls[idx, None].astype(np.float32)), 1)
        else:
            parts = []
            for c in np.unique(cls):
                m = cls == c
                idx = np.where(m)[0][nms(xyxy[m], conf[m], self.iou)]
                parts.append(np.concatenate((xyxy[idx], conf[idx, None], cls[idx, None].astype(np.float32)), 1))
            dets = np.concatenate(parts, 0) if parts else np.zeros((0, 6), dtype=np.float32)
        return dets[np.argsort(-dets[:, 4])] if len(dets) else dets

    def __call__(self, frame):
        t0 = time.perf_counter()
        im, r, pad = self.preprocess(frame)
        out = self.sess.run(None, {self.input_name: im})[0]
        t1 = time.perf_counter()
        return self.postprocess(out, r, pad, frame.shape), (t1 - t0) * 1000


class _CudaRT:
    """Tiny ctypes wrapper over the CUDA runtime: just malloc + memcpy.

    Keeps the node free of pycuda/cuda-python builds (both are painful on JetPack 5 + Python 3.8).
    """

    H2D, D2H = 1, 2

    def __init__(self, dev=0):
        import ctypes

        self.ct = ctypes
        self.lib = ctypes.CDLL("libcudart.so")
        self.lib.cudaSetDevice.restype = ctypes.c_int
        self.lib.cudaMalloc.restype = ctypes.c_int
        self.lib.cudaMemcpy.restype = ctypes.c_int
        rc = self.lib.cudaSetDevice(ctypes.c_int(dev))
        if rc != 0:
            raise RuntimeError("cudaSetDevice failed rc=%d" % rc)

    def malloc(self, nbytes):
        ptr = self.ct.c_void_p()
        rc = self.lib.cudaMalloc(self.ct.byref(ptr), self.ct.c_size_t(nbytes))
        if rc != 0:
            raise RuntimeError("cudaMalloc(%d) failed rc=%d" % (nbytes, rc))
        return ptr.value

    def free(self, ptr):
        self.lib.cudaFree(self.ct.c_void_p(ptr))

    def copy(self, dst, src, nbytes, kind):
        rc = self.lib.cudaMemcpy(self.ct.c_void_p(dst), self.ct.c_void_p(src),
                                 self.ct.c_size_t(nbytes), self.ct.c_int(kind))
        if rc != 0:
            raise RuntimeError("cudaMemcpy failed rc=%d" % rc)

    def h2d(self, dev_ptr, host):
        self.copy(dev_ptr, host.ctypes.data, host.nbytes, self.H2D)

    def d2h(self, host, dev_ptr):
        self.copy(host.ctypes.data, dev_ptr, host.nbytes, self.D2H)


class YOLOTrT(YOLOOnnx):
    """Same interface as YOLOOnnx, but runs a TensorRT engine (FP16) on the Jetson GPU."""

    def __init__(self, engine_path, conf=0.25, iou=0.45, agnostic=False):
        # TRT 8.x's python nptype() still refers to np.bool, removed in numpy>=1.24
        if not hasattr(np, "bool"):
            np.bool = bool
        import tensorrt as trt

        self.cu = _CudaRT(0)
        logger = trt.Logger(trt.Logger.WARNING)
        with open(str(engine_path), "rb") as f:
            runtime = trt.Runtime(logger)
            self.engine = runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise SystemExit("cannot deserialize engine: %s (TRT/CUDA version mismatch?)" % engine_path)
        self.exec_ctx = self.engine.create_execution_context()

        self.bindings = []
        self.host_in, self.host_out, self.dev_in, self.dev_out = [], [], [], []
        self.input_shape = self.out_shape = None
        for i in range(self.engine.num_bindings):
            shape = tuple(self.engine.get_binding_shape(i))
            dtype = trt.nptype(self.engine.get_binding_dtype(i))
            host = np.empty(int(np.prod(shape)), dtype)
            dev = self.cu.malloc(host.nbytes)
            self.bindings.append(int(dev))
            if self.engine.binding_is_input(i):
                self.input_shape = shape
                self.host_in.append(host)
                self.dev_in.append(dev)
            else:
                self.out_shape = shape
                self.host_out.append(host)
                self.dev_out.append(dev)

        self.in_h, self.in_w = int(self.input_shape[2]), int(self.input_shape[3])
        self.auto = True
        self.nc = int(self.out_shape[1]) - 4
        self.names = _engine_names(engine_path, self.nc)
        self.conf, self.iou, self.agnostic = conf, iou, agnostic

    def __call__(self, frame):
        t0 = time.perf_counter()
        im, r, pad = self.preprocess(frame)
        np.copyto(self.host_in[0], im.ravel())
        self.cu.h2d(self.dev_in[0], self.host_in[0])
        self.exec_ctx.execute_v2(self.bindings)
        self.cu.d2h(self.host_out[0], self.dev_out[0])
        out = self.host_out[0].reshape(self.out_shape)
        t1 = time.perf_counter()
        return self.postprocess(out, r, pad, frame.shape), (t1 - t0) * 1000


def _engine_names(engine_path, nc):
    """Class names from a names.txt sitting next to the engine, else 0..nc-1."""
    import os as _os

    path = _os.path.join(_os.path.dirname(_os.path.abspath(engine_path)), "names.txt")
    names = []
    if _os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            names = [line.strip() for line in f if line.strip()]
    if len(names) != nc:
        names = (names + [str(i) for i in range(nc)])[:nc]
    return names



def color_for(cls):
    rng = np.random.default_rng(int(cls) + 7)
    return tuple(int(v) for v in rng.integers(64, 255, 3))


def draw(frame, dets, names, fps, infer_ms):
    for x1, y1, x2, y2, score, cls in dets:
        c = color_for(cls)
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(frame, p1, p2, c, 2, cv2.LINE_AA)
        label = f"{names[int(cls)] if int(cls) < len(names) else int(cls)} {score:.2f}"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y_text = p1[1] - 4 if p1[1] - th - 6 >= 0 else p1[1] + th + 6
        cv2.rectangle(frame, (p1[0], y_text - th - 4), (p1[0] + tw + 4, y_text + base), c, -1, cv2.LINE_AA)
        cv2.putText(frame, label, (p1[0] + 2, y_text - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    text = f"FPS {fps:5.1f}"
    sub = f"{infer_ms:.1f} ms  {len(dets)} obj"
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    (sw, sh), _ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    h, w = frame.shape[:2]
    x = w - max(tw, sw) - 14
    cv2.rectangle(frame, (x - 8, 8), (w - 8, th + sh + 26), (0, 0, 0), -1, cv2.LINE_AA)
    cv2.putText(frame, text, (x, th + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(frame, sub, (x, th + sh + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
    return frame


# --------------------------------------------------------------------------- MJPEG preview
class _Jpeg:
    def __init__(self):
        self.lock = threading.Lock()
        self.buf = None

    def put(self, buf):
        with self.lock:
            self.buf = buf

    def get(self):
        with self.lock:
            return self.buf


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = (b"<html><body style='margin:0;background:#111'>"
                    b"<img src='/stream' style='width:100%;display:block'></body></html>")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path not in ("/stream", "/stream.mjpg"):
            self.send_error(404)
            return

        self.send_response(200)
        self.send_header("Cache-Control", "no-cache, private")
        self.send_header("Pragma", "no-cache")
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        try:
            while True:
                buf = self.server.jpeg.get()
                if buf is None:
                    time.sleep(0.02)
                    continue
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(buf))
                self.wfile.write(buf)
                self.wfile.write(b"\r\n")
                time.sleep(1.0 / 30)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *args):
        pass


def start_mjpeg(port, jpeg):
    srv = ThreadingHTTPServer(("0.0.0.0", port), _Handler)
    srv.daemon_threads = True
    srv.jpeg = jpeg
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


# --------------------------------------------------------------------------- node
class YoloNode:
    def __init__(self, opt):
        rospy.init_node("yolov8_onnx_node", anonymous=False)
        self.opt = opt
        engine = getattr(opt, "engine", "")
        if engine and not os.path.isfile(engine):
            rospy.logwarn("engine not found: %s -> falling back to ONNX (CPU)", engine)
            engine = ""
        if engine:
            self.model = YOLOTrT(engine, conf=opt.conf, iou=opt.iou, agnostic=opt.agnostic)
            self.backend = "TensorRT"
        else:
            self.model = YOLOOnnx(opt.weights, conf=opt.conf, iou=opt.iou, threads=opt.threads, agnostic=opt.agnostic)
            self.backend = "ORT-CPU"
        self.bridge = CvBridge()
        self.busy = False
        self.fps = 0.0
        self.infer_ms = 0.0
        self.t_last = time.perf_counter()
        self.n_frame = 0
        self.jpeg = _Jpeg()
        self.do_jpeg = opt.http > 0
        self.jpeg_quality = [int(cv2.IMWRITE_JPEG_QUALITY), opt.jpeg_quality]

        self.pub_img = rospy.Publisher(opt.out_topic, Image, queue_size=1)
        self.pub_bb = None
        if BoundingBoxes is not None:
            self.pub_bb = rospy.Publisher(opt.bbox_topic, BoundingBoxes, queue_size=1)
        else:
            rospy.logwarn("darknet_ros_msgs not found: only the annotated image will be published")

        rospy.Subscriber(opt.topic, Image, self.callback, queue_size=1, buff_size=2 ** 24)
        rospy.loginfo("yolov8 node: %s -> %s (+%s) | input %dx%d | %d classes | %s",
                      opt.topic, opt.out_topic, opt.bbox_topic,
                      self.model.in_w, self.model.in_h, self.model.nc, self.backend)

    def callback(self, msg):
        if self.busy:
            return  # drop frames instead of queueing, keeps latency low
        self.busy = True
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            dets, self.infer_ms = self.model(frame)

            now = time.perf_counter()
            dt = now - self.t_last
            self.t_last = now
            if dt > 0:
                inst = 1.0 / dt
                self.fps = inst if self.fps == 0 else 0.9 * self.fps + 0.1 * inst

            draw(frame, dets, self.model.names, self.fps, self.infer_ms)

            out = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
            out.header = msg.header
            self.pub_img.publish(out)

            if self.do_jpeg:  # only when the built-in MJPEG preview is enabled
                ok, enc = cv2.imencode(".jpg", frame, self.jpeg_quality)
                if ok:
                    self.jpeg.put(enc.tobytes())

            if self.pub_bb is not None:
                self.publish_boxes(msg.header, dets)

            self.n_frame += 1
            if self.n_frame % 30 == 0:
                rospy.loginfo("frame %d | %.1f FPS | %.1f ms | %d obj", self.n_frame, self.fps, self.infer_ms, len(dets))
        except Exception as e:  # keep the node alive on a bad frame
            rospy.logwarn_throttle(5.0, "inference error: %s", e)
        finally:
            self.busy = False

    def publish_boxes(self, header, dets):
        bb = BoundingBoxes()
        bb.header = header
        bb.image_header = header
        for x1, y1, x2, y2, score, cls in dets:
            b = BoundingBox()
            b.Class = str(self.model.names[int(cls)]) if int(cls) < len(self.model.names) else str(int(cls))
            b.probability = float(score)
            b.xmin, b.ymin = int(x1), int(y1)
            b.xmax, b.ymax = int(x2), int(y2)
            bb.bounding_boxes.append(b)
        self.pub_bb.publish(bb)


def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default="yolov8n_480x640.onnx", help="fixed-shape .onnx path")
    parser.add_argument("--engine", type=str, default="", help="TensorRT .engine path (overrides --weights)")
    parser.add_argument("--topic", type=str, default="/camera/rgb/image_raw", help="input image topic")
    parser.add_argument("--out-topic", type=str, default="/yolo/image_raw", help="annotated image topic")
    parser.add_argument("--bbox-topic", type=str, default="/darknet_ros/bounding_boxes", help="darknet_ros_msgs output")
    parser.add_argument("--conf", type=float, default=0.25, help="confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--agnostic", action="store_true", help="class-agnostic NMS")
    parser.add_argument("--threads", type=int, default=0, help="ORT threads (0 = all cores)")
    parser.add_argument("--http", type=int, default=8080, help="MJPEG preview port (0 = off)")
    parser.add_argument("--jpeg-quality", type=int, default=70, help="MJPEG jpeg quality")
    # parse_known_args: roslaunch 会追加 __name:= / __log:= 等重映射参数，不能报错
    return parser.parse_known_args()[0]


def main():
    opt = parse_opt()
    node = YoloNode(opt)
    if opt.http:
        start_mjpeg(opt.http, node.jpeg)
        rospy.loginfo("MJPEG preview: http://%s:%d", rospy.get_param("/yolov8_http_host", "127.0.0.1"), opt.http)
    rospy.spin()


if __name__ == "__main__":
    try:
        main()
    except rospy.ROSInterruptException:
        sys.exit(0)
