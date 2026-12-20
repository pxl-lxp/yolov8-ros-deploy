# -*- coding: utf-8 -*-
"""比较：原图直送 vs 先缩到 448 宽 送，看视觉 token 与耗时差异（同一张图，各测 3 次）。"""

import glob
import io
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_vl import IMG_DIR, ask, build_prompt  # noqa: E402


def encode(img_bgr, quality=88):
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return buf.tobytes()


def main():
    path = sorted(glob.glob(os.path.join(IMG_DIR, "*.jpg")))[10]
    raw = open(path, "rb").read()
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    print("原图: %s  %dx%d  %.0f KB" % (os.path.basename(path), w, h, len(raw) / 1024.0))

    small = cv2.resize(img, (448, int(448 * h / w)), interpolation=cv2.INTER_AREA)
    small_bytes = encode(small)
    print("缩放后: %dx%d  %.0f KB\n" % (small.shape[1], small.shape[0], len(small_bytes) / 1024.0))

    prompt = build_prompt("bicycle 1个", "你看到了什么？")
    for tag, data in (("原图", raw), ("448宽", small_bytes)):
        times, ans, pk = [], "", 0
        for _ in range(3):
            a, dt, raw_resp = ask(data, prompt)
            times.append(dt); ans = a; pk = raw_resp.get("prompt_eval_count", 0)
        print("%s: 视觉+提示 %d tokens | 平均 %.2f s (最快 %.2f)" % (tag, pk, sum(times)/3, min(times)))
        print("   → %s\n" % ans)


if __name__ == "__main__":
    main()
