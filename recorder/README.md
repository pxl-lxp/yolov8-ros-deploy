# video_recorder — 数据集视频录制包（ROS1 Noetic）

用途：启动一次录 10 分钟视频，事后抽帧做 YOLO 数据集。

## 为什么旧版本"车一提起来录制就中断"

不是速度太快，而是**写盘发生在 ROS 图像回调里**，一旦遇到下面任一情况就会表现为"录制立刻停住 / 视频 0 秒"：

1. **回调被磁盘阻塞**：`cv2.VideoWriter.write()` 是同步写，SD 卡/SSD 一时抖动就卡几百毫秒，回调队列堆积，节点看起来死了（其实是在等 IO），按 Ctrl-C 也进不去。
2. **进程被杀时 AVI 文件头没写**：AVI 的长度信息在 `release()` 时才回填。进程被强杀或异常退出，整个文件就是"有数据但播放器认为 0 帧"，看着像"一中断就废了"。
3. **写满盘**：640×480@30 MJPG 实测 1.66 MB/s，10 分钟约 1 GB；若用过高分辨率或无损格式，很容易把 18 GB 的系统盘写满，OpenCV 会静默停止写入。
4. 抱起来时相机 USB 可能松一下，没有新帧后，如果代码里用"收到 N 帧"循环、或者用 `rospy.Rate` 卡节奏，就会直接退出。

本包逐条针对：

| 问题 | 处理 |
|---|---|
| 回调阻塞 | 回调用 `put_nowait` 入队，满了丢最旧帧并计数，**永不等待磁盘** |
| 强杀丢全部 | 每 `--seg-sec` 秒切一段并立刻 `release()` 收尾，**最多丢当前这一段** |
| 写满盘 | 每段检查剩余空间，低于 `--min-free-mb` 自动收尾并落盘 meta.json |
| 相机掉线 | 帧停止 >5s 只打 warn（10s 一次），**进程不退出**，来帧就新开一段继续 |
| Ctrl-C | `rospy.on_shutdown` 走正常收尾，文件头写完再退 |
| 帧间隔跳变（USB 抖动） | 相邻帧时间差 >1s 自动切新段，避免播放速度错乱 |

## 位置

- 工作空间：`~/dataset_ws`（catkin，只有这一个包）
- 包源码：`~/dataset_ws/src/video_recorder`
- 录制输出：`~/dataset_raw/rec_YYYYmmdd_HHMMSS/`

## 用法

```bash
bash ~/record.sh            # 10 分钟，60s 一段 → ~/dataset_raw
bash ~/record.sh 2          # 先录 2 分钟试水
bash ~/record.sh 10 30      # 10 分钟，30s 一段（更抗中断）

# 或者直接 roslaunch
roslaunch video_recorder record.launch duration:=600 seg_sec:=60
```

每段（60 s）约 **95~100 MB**，10 分钟大约 **1 GB**（室内静止场景实测 1.66 MB/s；走动/室外会更小一点，因为 MJPG 只压帧内）。录前先 `df -h ~` 看一眼。

## 产物

```
~/dataset_raw/rec_20261217_143000/
├── seg_000.avi      640x480 MJPG 30fps，可单独播放
├── seg_001.avi
├── ...
├── frames.csv       index,segment,ros_stamp,wall_time（可做时间对齐）
└── meta.json        帧数/时长/丢帧/分段列表/结束原因
```

## 抽帧做数据集

```bash
# 每 5 帧取一张（30fps → 每秒 6 张）
python3 ~/dataset_ws/src/video_recorder/tools/extract_frames.py ~/dataset_raw/rec_20261217_143000 --stride 5

# 输出到独立目录、顺手缩放到 640x480
python3 ~/dataset_ws/src/video_recorder/tools/extract_frames.py <rec_dir> --stride 3 --out ~/dataset_yolo
```

产出 `<out>/images/*.jpg` + `<out>/frames.txt`（文件名、源视频、帧号、视频内时间），直接用 labelImg 打开 `images/` 标注。

## 实测（本车 Orin NX + Astra Pro）

| 场景 | 结果 |
|---|---|
| 正常录 24s | 722 帧 / 30.0 FPS / 丢 0 帧 / 3 段全部可播 |
| 连录 3.6 分钟后 Ctrl-C | 6524 帧 / 29.98 FPS / 丢 0 帧 / 4 段（最后一截 1112 帧）/ 343 MB，`reason: ctrl_c` |
| `kill -9` 强杀 | seg_000~002 完好（各 181 帧），仅当前段 seg_003 丢（0 帧，1 MB 残片） |
| Ctrl-C | 全部段完好，含不完整的最后一段（24 帧）+ meta.json |
| 无人发布图像 6s | 进程存活、5s 时 warn 一次、6.0s 准点收尾，总耗时 8s |

## 重建工作空间

```bash
source /opt/ros/noetic/setup.bash
cd ~/dataset_ws && catkin_make
source ~/dataset_ws/devel/setup.bash
```

## 坑

1. 运行前必须自己覆盖 `ROS_MASTER_URI/ROS_IP`——`~/.bashrc` 里写死的是 `192.168.0.100`，换网后会静默卡死。`record.sh` 已经处理。
2. `--fps` 只影响视频回放速度，不影响实际采集节奏；采集恒为相机真实帧率。
3. 想更省空间可试 `--fourcc XVID`（H.264 在 JetPack 的 opencv 里通常没有编码器）。
4. 输出目录别放系统盘根目录，最好挂 U 盘：`--out /media/wheeltec/USB/dataset_raw`。
