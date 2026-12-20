# yolov8-ros-deploy

轮趣 WheelTec V550 麦轮小车上跑 YOLOv8 目标检测的完整部署代码：**TensorRT 加速的 ROS1 节点 + 数据集录制包 + 多模态大模型问答联调脚本**。

检测模型不依赖 `ultralytics` 包，推理、预处理、NMS 全部在本仓库内实现。

## 硬件与环境

| 项目 | 配置 |
|---|---|
| 车端 | Jetson Orin NX Super 16GB，轮趣 V550 麦轮底盘 |
| 相机 | 奥比中光 Astra Pro（`/camera/rgb/image_raw`，640×480 @30 Hz） |
| 系统 | JetPack 5.1.4 (L4T R35.6.0) / Ubuntu 20.04.6 / Python 3.8.10 |
| 加速库 | CUDA 11.4 + TensorRT 8.5.2.2 |
| ROS | Noetic（原生安装，非容器） |
| 模型 | YOLOv8n，输入 `1×3×480×640`，输出 `(1, 84, 6300)`，COCO-80 |
| 笔记本 | RTX 4060 Laptop 8GB，跑 Qwen2.5-VL 做问答 |

## 目录结构

```
car_yolo/      车端 ROS 包 yolo_v8（对应车上 ~/yolo）
  yolo_node.py    检测节点：ORT-CPU 与 TensorRT 双后端
  yolo.launch     roslaunch 入口，可传 engine/rviz/http 参数
  yolo.rviz       rviz 配置（Fixed Frame: camera_color_optical_frame）
  package.xml     包名 yolo_v8
  start_all.sh    一键起 roscore + 相机 + 节点 + rviz
  gen_names.py    ONNX metadata → names.txt（80 类名）
  grab_frame.py   从内置 MJPEG 抓一帧
  bench_backends.py  ORT vs TensorRT 延时对比

recorder/      数据集录制包 video_recorder（catkin 包，对应车上 ~/dataset_ws）
  scripts/video_recorder_node.py
  launch/record.launch
  tools/extract_frames.py   从分段视频抽帧做数据集
  record.sh                 一键录制

vl/            笔记本端多模态问答联调
  test_vl.py         单图测试：随机抽图 → 拼 YOLO 先验 → 调 VL → 打印回答与耗时
  test_vl_batch.py   连测多张
  bench_clean.py     不同输入尺寸的耗时对比

deploy/        运维脚本
  ssh_car.py         通过 SSH 在车上执行命令 / 上传脚本
  pull_car_code.py   把车端代码整目录拉回本地并校验

docs/rviz_trt.png   TensorRT 后端跑起来时的 rviz 画面（右上角 FPS 面板）
```

## 快速开始（车端）

```bash
# 1. 环境变量（换网络后必须，否则 rospy.init_node 会静默卡死）
export ROS_MASTER_URI=http://127.0.0.1:11311
export ROS_IP=$(hostname -I | awk '{print $1}')
export ROS_HOSTNAME=$ROS_IP
source /opt/ros/noetic/setup.bash
source ~/wheeltec_robot/devel/setup.bash

# 2. 放好包（无需 catkin_make，靠 ROS_PACKAGE_PATH 找到）
export ROS_PACKAGE_PATH=$ROS_PACKAGE_PATH:$HOME/yolo

# 3. 启动
bash ~/yolo/start_all.sh              # 节点 + rviz
bash ~/yolo/start_all.sh rviz:=false  # 只跑节点
```

构建 TensorRT engine（Orin NX 上约 14 分钟）：

```bash
/usr/src/tensorrt/bin/trtexec --onnx=yolov8n_480x640.onnx \
  --saveEngine=yolov8n_480x640_fp16.engine --fp16 --memPoolSize=workspace:2048
```

节点参数：`--engine` 指向 engine 则走 TensorRT，文件不存在会自动回落 ONNX-CPU；日志会打印 `| TensorRT` 或 `| ORT-CPU`。

## 实测性能

| 后端 | 单帧耗时 | 节点端到端 |
|---|---|---|
| ORT-CPU（4 线程） | 56.5 ms | 10~14 FPS |
| TensorRT FP16 | 11.9~13.4 ms | **30.6 FPS（相机 30 Hz 上限）** |
| trtexec 纯 GPU Compute | 4.36 ms | — |

GPU 占空比只有约 13%，算力仍有约 7 倍余量，瓶颈在相机采集频率而不是显卡。换 yolov8s/m 仍能在 30 FPS 内跑完。

## 数据集录制

```bash
bash ~/record.sh          # 默认录 10 分钟，60 秒一段
bash ~/record.sh 2        # 录 2 分钟
bash ~/record.sh 10 30    # 10 分钟，30 秒一段（更抗中断）
```

设计要点（针对"写盘把回调卡死、进程一挂视频就废"这类问题）：

- 图像回调只入队，写盘在独立线程，队列满丢最旧帧，**永不阻塞回调**；
- 每 60 秒切一段并立刻 `release()`，进程被杀最多丢当前这一段；
- 相机掉线只打 warn 不退出；磁盘剩余不足自动收尾；
- Ctrl-C 走正常收尾，AVI 头完整写完。

实测：连录 2 分钟 3607 帧 / 30.05 FPS / 丢 0 帧 / 帧间隔最大 50 ms；`kill -9` 强杀时已完成的段全部可播。

抽帧做数据集：

```bash
python3 recorder/tools/extract_frames.py <rec_dir> --stride 5
```

## 多模态问答（YOLO 先验 + VL）

链路：

```
语音/回车触发 → 抓同帧 Astra 图 + YOLO 结构化结果
   → HTTP POST 到笔记本 Ollama（qwen2.5vl:3b）
   → 返回一句中文 → TTS 播报
```

笔记本侧：

```bash
ollama pull qwen2.5vl:3b
set OLLAMA_HOST=0.0.0.0:11434     # 允许局域网访问
ollama serve
python vl/test_vl.py              # 单图联调
```

实测（RTX 4060 Laptop 8GB，qwen2.5vl:3b Q4）：显存 4.3 GB，每张新图 2.5~2.6 s，同图重复提问 0.6~0.9 s（prompt cache），生成约 52 tok/s。

## 踩过的坑

1. **`.bashrc` 里写死 `ROS_MASTER_URI` 会导致静默卡死**：换网后 `rospy.init_node` 阻塞在 socket connect，PEP 475 又会自动重试被信号打断的 connect，Ctrl-C 都杀不掉（只能 Ctrl-\）。所有脚本都要自己覆盖 `ROS_MASTER_URI / ROS_IP / ROS_HOSTNAME`。
2. **`onnxruntime==1.17.3` 在 aarch64 + cp38 上不存在**，最高 1.16.3；装完 numpy 会被升到 1.24。
3. **TensorRT 8.5 的 `trt.nptype()` 引用了 `np.bool`**（numpy ≥1.24 已删除），节点里打了 `np.bool = bool` 补丁。
4. **pycuda / cuda-python 在 JetPack 5.1 + py3.8 上编不出来**，改用 `ctypes` 直接调 `libcudart.so`（`_CudaRT` 类）做显存拷贝，配合 `execute_v2` 同步执行。
5. **`pkill -f '<字符串>'` 会匹配到自己那条 ssh 命令**把 shell 杀掉，用方括号技巧：`pkill -f 'yolo_node[.]py'`。
6. **rviz 的 Image 面板会被 Qt 默认布局压成 0 高度**，需要删掉 `Panels` 里的 Displays 项并用 `xdotool` 拖分隔条，再 File→Save Config 存回 `.rviz`。
7. **`--imgsz 480x640` 非正方形输入**需要自己解析 `WxH`，官方 export 只吃单个整数。

## 说明

本仓库只含部署与联调代码，训练部分在另一个独立项目里（自写 Detect 头、复用 yolov5 的数据层，不依赖 `ultralytics`）。模型权重 `.onnx` / `.engine` 未入库：`.engine` 与特定 GPU + TensorRT 版本绑定，换机必须重建。

## License

MIT
