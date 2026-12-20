#!/bin/bash
# 一键录制：bash ~/record.sh [分钟数] [分段秒数] [输出目录]
#   bash ~/record.sh              → 10 分钟，60s 一段，存 ~/dataset_raw
#   bash ~/record.sh 2            → 2 分钟试水
#   bash ~/record.sh 10 30 /media/wheeltec/USB/ds
set -e
MIN="${1:-10}"
SEG="${2:-60}"
OUT="${3:-$HOME/dataset_raw}"

if [ "$(python3 -c "print(1 if float('$MIN')<=0 else 0)")" = "1" ]; then
  echo "分钟数必须大于 0（想要不限时请直接用 rosrun 加 --duration -1）" >&2
  exit 2
fi

export ROS_MASTER_URI=http://127.0.0.1:11311
export ROS_IP=$(hostname -I | awk '{print $1}')
export ROS_HOSTNAME=$ROS_IP
source /opt/ros/noetic/setup.bash
source "$HOME/wheeltec_robot/devel/setup.bash"
source "$HOME/dataset_ws/devel/setup.bash"

# 相机没起来就先起相机
if ! timeout 3 rostopic list 2>/dev/null | grep -q "^/camera/rgb/image_raw$"; then
  echo "[相机] 没在发布，先启动 wheeltec_camera.launch"
  nohup roslaunch wheeltec_camera wheeltec_camera.launch > "$HOME/rec_camera.log" 2>&1 &
  sleep 8
fi

DUR=$(python3 -c "print(int(float('$MIN')*60))")
echo "[录制] ${MIN} 分钟 / 每 ${SEG}s 一段 / 输出 ${OUT}"
echo "[提示] 中途 Ctrl-C 也会正常收尾；被杀最多丢当前这一段"
exec rosrun video_recorder video_recorder_node.py \
  --duration "$DUR" --seg-sec "$SEG" --out "$OUT"
