# -*- coding: utf-8 -*-
"""连测 3 张随机 bicycle 图，看回答一致性和耗时。"""

import glob
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_vl import IMG_DIR, ask, build_prompt  # noqa: E402


def main():
    files = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        files += glob.glob(os.path.join(IMG_DIR, ext))
    picks = random.sample(files, 3)
    yolo_text = "bicycle 1个"
    for p in picks:
        img = open(p, "rb").read()
        ans, dt, _ = ask(img, build_prompt(yolo_text, "你看到了什么？"))
        print("%s  (%.0f KB)  %.2f s\n   → %s"
              % (os.path.basename(p), len(img) / 1024.0, dt, ans))


if __name__ == "__main__":
    main()
