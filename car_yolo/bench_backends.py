#!/usr/bin/env python3
"""Compare / benchmark the ORT-CPU and TensorRT backends on the car.

    source /opt/ros/noetic/setup.bash && source ~/wheeltec_robot/devel/setup.bash
    /usr/bin/python3 bench_backends.py [engine]
"""
import sys
import time

import numpy as np

from yolo_node import YOLOOnnx, YOLOTrT

ONNX = "yolov8n_480x640.onnx"
ENGINE = sys.argv[1] if len(sys.argv) > 1 else "yolov8n_480x640_fp16.engine"
N = 20

rng = np.random.default_rng(0)
frame = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)


def bench(model, name):
    for _ in range(3):  # warmup
        model(frame)
    ts = []
    for _ in range(N):
        t0 = time.perf_counter()
        dets, ms = model(frame)
        ts.append((time.perf_counter() - t0) * 1000)
    ts = np.array(ts)
    print("%-10s mean %6.2f ms  min %6.2f  max %6.2f  -> %5.1f FPS" %
          (name, ts.mean(), ts.min(), ts.max(), 1000.0 / ts.mean()))
    return ts


print("frame 640x480, batch 1, %d iters" % N)
onnx_model = YOLOOnnx(ONNX)
bench(onnx_model, "ORT-CPU")

try:
    trt_model = YOLOTrT(ENGINE)
    bench(trt_model, "TensorRT")
    dets_o, _ = onnx_model(frame)
    dets_t, _ = trt_model(frame)
    print("boxes on the same random frame: ONNX %d, TRT %d" % (len(dets_o), len(dets_t)))
except Exception as e:
    print("TRT backend failed: %r" % (e,))
