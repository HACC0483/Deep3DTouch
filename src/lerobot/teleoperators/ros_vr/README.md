# 
## 启动VR

打开VR的 open XR的app

## 连接设备
```
cd /workspace/deeptouch/src/deeptouch_vr/platform-tools/
./adb devices
```

## 端口转发
PC 端 Python 服务器监听 127.0.0.1:9001（或 0.0.0.0:9001）
```
./adb reverse tcp:9001 tcp:9001 
```

## 链接头显，及手柄功能 
```
cd /workspace/deeptouch
source install/setup.bash   
source /opt/ros/jazzy/setup.bash
ros2 launch /workspace/deeptouch/src/deeptouch_vr/launch/tele_opt_bringup.launch.py
```
- 注意链接到usb2.0，供电不足，会出现使用中> 充电，手柄小于30%及时更换电池

## 启动realman机械臂控制节点
```
cd /workspace/deeptouch
source /opt/ros/jazzy/setup.bash
source install/setup.bash
ros2 launch deeptouch_arm_controller dual_arms_control_node.launch.py
```
- 注意ROS相关修改后需要重新编译
    ```
    # 构建ROS包
    colcon build
    ```

# root终端进行ros桥接：
cd /workspace/deeptouch
source install/setup.bash   
source /opt/ros/jazzy/setup.bash
ros2 launch rosbridge_server rosbridge_websocket_launch.xml delay_between_messages:=0.0

# 以下为roslibpy实例代码（勿删）
#连接到刚才启动的 rosbridge
client = roslibpy.Ros(host='localhost', port=9090)
client.run()
import roslibpy
import time
#连接到本地的 rosbridge (端口 9090)
client = roslibpy.Ros(host='localhost', port=9090)
def on_connect():
    print("✅ [成功] LeRobot 环境已连接到 ROS 2 系统！")
def on_disconnect():

    print("❌ [断开] 连接丢失")
client.on_ready(on_connect)

client.on_close(on_disconnect)

client.run()

## deeptouch数采启动命令， 在lerobot 环境下运行
python /workspace/lerobot/src/lerobot/scripts/lerobot_record_vr.py \
  --robot.type=realman_robot \
  --robot.use_ros_controller=true \
  --robot.left_ip="192.168.0.18" \
  --robot.right_ip="192.168.0.19" \
  --robot.cameras='{
        "cam0": {"type": "intelrealsense", "serial_number_or_name": "427622274259", "width": 224, "height": 224, "fps": 30},
        "cam1": {"type": "intelrealsense", "serial_number_or_name": "427622271648", "width": 224, "height": 224, "fps": 30},
        "cam3": {"type": "intelrealsense", "serial_number_or_name": "913522071103", "width": 224, "height": 224, "fps": 30}
    }' \
  --teleop.type=ros_vr_teleop \
  --teleop.rosbridge_host="localhost" \
  --teleop.left_topic="/teleoperation/left_cmd" \
  --teleop.right_topic="/teleoperation/right_cmd" \
  --dataset.repo_id="deeptouch/realman_action_test" \
  --dataset.root="/workspace/outputs/recordings_action_test1" \
  --dataset.fps=10 \
  --dataset.single_task="vr test" \
  --dataset.video=true \
  --play_sounds=False