# -*- coding: utf-8 -*-
"""笔记本端 VL 服务联调脚本：抽一张图 → 拼 YOLO 先验提示词 → 调 Ollama → 打印回答与耗时。"""

import base64
import glob
import json
import os
import random
import sys
import time
import urllib.request

HOST = os.environ.get("VL_HOST", "http://127.0.0.1:11434")
MODEL = os.environ.get("VL_MODEL", "qwen2.5vl:3b")
IMG_DIR = r"E:\fog\dataset\images\bicycle"


def build_prompt(yolo_text, question):
    return (
        "YOLO检测结果：%s\n"
        "请结合图片和这份检测信息回答问题，用一句不超过40字的中文回答，"
        "适合语音播报，不要分点，不要说“根据图片”。\n"
        "问题：%s" % (yolo_text, question)
    )


def ask(img_bytes, prompt, num_predict=64):
    body = {
        "model": MODEL,
        "stream": False,
        "options": {"temperature": 0.2, "num_predict": num_predict},
        "messages": [{
            "role": "user",
            "content": prompt,
            "images": [base64.b64encode(img_bytes).decode()],
        }],
    }
    req = urllib.request.Request(
        HOST + "/api/chat",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=180) as r:
        resp = json.loads(r.read())
    dt = time.time() - t0
    return resp["message"]["content"].strip(), dt, resp


def main():
    files = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        files += glob.glob(os.path.join(IMG_DIR, ext))
    if not files:
        sys.exit("目录里没有图片: %s" % IMG_DIR)

    random.seed()
    path = random.choice(files)
    img = open(path, "rb").read()
    print("测试图片: %s  (%.1f KB)" % (path, len(img) / 1024.0))

    # 模拟车端 YOLO 输出的结构化文本（雾天 bicycle 图，按真实检测习惯写）
    yolo_text = "bicycle 1个"
    prompt = build_prompt(yolo_text, "你看到了什么？")
    print("提示词:\n" + prompt + "\n")

    # 第一次调用包含模型加载，单独计时
    ans1, dt1, raw1 = ask(img, prompt)
    print("[第1次/含加载] %.2f s" % dt1)
    print("回答: %s\n" % ans1)

    ans2, dt2, raw2 = ask(img, prompt)
    print("[第2次/已热] %.2f s" % dt2)
    print("回答: %s" % ans2)

    ev = raw2.get("eval_count", 0)
    ev_d = raw2.get("eval_duration", 1) / 1e9
    pev = raw2.get("prompt_eval_count", 0)
    print("\n统计: 输出 %d tokens / %.2f s (%.1f tok/s) | 输入 %d tokens"
          % (ev, ev_d, ev / ev_d if ev_d else 0, pev))


if __name__ == "__main__":
    main()
