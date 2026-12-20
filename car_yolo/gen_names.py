#!/usr/bin/env python3
"""Dump class names from the ONNX metadata into names.txt (used by the TensorRT backend)."""
import ast
import sys

import onnxruntime as ort

onnx_path = sys.argv[1] if len(sys.argv) > 1 else "yolov8n_480x640.onnx"
out_path = sys.argv[2] if len(sys.argv) > 2 else "names.txt"

sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
meta = sess.get_modelmeta().custom_metadata_map or {}
try:
    names = ast.literal_eval(meta["names"])
    names = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
except Exception:
    names = []
    print("no names in metadata, falling back to index labels")

with open(out_path, "w", encoding="utf-8") as f:
    for n in names:
        f.write("%s\n" % n)
print("wrote %d names -> %s : %s" % (len(names), out_path, names[:5]))
