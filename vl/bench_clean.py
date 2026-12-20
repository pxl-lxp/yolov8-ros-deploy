# -*- coding: utf-8 -*-
"""干净对比：3 张不同的图，每张各测一次原图 / 640宽 / 448宽（无缓存干扰）。"""

import glob
import os
import statistics
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_vl import IMG_DIR, ask, build_prompt  # noqa: E402

PROMPT = build_prompt("bicycle 1个", "你看到了什么？")


def encode(img, q=88):
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    return buf.tobytes()


def main():
    files = sorted(glob.glob(os.path.join(IMG_DIR, "*.jpg")))[:3]
    res = {"原图": [], "640宽": [], "448宽": []}
    for p in files:
        raw = open(p, "rb").read()
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        variants = {
            "原图": raw,
            "640宽": encode(cv2.resize(img, (640, int(640 * h / w)), interpolation=cv2.INTER_AREA)),
            "448宽": encode(cv2.resize(img, (448, int(448 * h / w)), interpolation=cv2.INTER_AREA)),
        }
        print("%s (%dx%d)" % (os.path.basename(p), w, h))
        for tag, data in variants.items():
            ans, dt, r = ask(data, PROMPT)
            res[tag].append((dt, r.get("prompt_eval_count", 0)))
            print("   %-5s %5.2f s  %4d tokens  → %s" % (tag, dt, r.get("prompt_eval_count", 0), ans))
        print()

    print("=== 汇总（3 张图平均）===")
    for tag, v in res.items():
        ts = [x[0] for x in v]
        tk = statistics.mean([x[1] for x in v])
        print("%-5s 平均 %.2f s  中位 %.2f s  最慢 %.2f s  视觉token≈%d"
              % (tag, statistics.mean(ts), statistics.median(ts), max(ts), int(tk)))


if __name__ == "__main__":
    main()
