#!/bin/bash
# 一键启动：roscore + Astra 相机 + YOLOv8 检测节点（标准 ROS 节点 + rviz 看图）
#   bash ~/yolo/start_all.sh              # 带 rviz（需要有桌面显示）
#   bash ~/yolo/start_all.sh rviz:=false  # 只起节点，不开 rviz
cd "$(dirname "$0")" || exit 1

# 关键：不要用 .bashrc 里写死的 192.168.0.100，换网就挂
export ROS_MASTER_URI=http://127.0.0.1:11311
export ROS_IP=$(hostname -I | awk '{print $1}')
export ROS_HOSTNAME=$ROS_IP
export DISPLAY=${DISPLAY:-:0}

source /opt/ros/noetic/setup.bash
source "$HOME/wheeltec_robot/devel/setup.bash"
# 让 roslaunch 找到本目录的 yolo_v8 包（不需要 catkin_make）
export ROS_PACKAGE_PATH=$ROS_PACKAGE_PATH:$HOME/yolo

if ! pgrep -x rosmaster >/dev/null; then
    echo "[1/3] roscore"
    nohup roscore > roscore.log 2>&1 &
    sleep 5
else
    echo "[1/3] roscore 已在运行"
fi

if ! pgrep -f astra_camera >/dev/null; then
    echo "[2/3] 相机"
    nohup roslaunch turn_on_wheeltec_robot wheeltec_camera.launch > camera.log 2>&1 &
    sleep 10
else
    echo "[2/3] 相机已在运行"
fi

echo "[3/3] 检测节点 + rviz"
pkill -f yolo_node.py 2>/dev/null
sleep 1
nohup roslaunch yolo_v8 yolo.launch "$@" > yolo.log 2>&1 &
sleep 10
grep -E "yolov8 node|ERROR|error" yolo.log | tail -n 5
echo
echo "图像话题: /yolo/image_raw   检测框: /darknet_ros/bounding_boxes"
echo "日志: ~/yolo/yolo.log       停止: pkill -f yolo_node.py; pkill -f 'rviz.*yolo.rviz'"
