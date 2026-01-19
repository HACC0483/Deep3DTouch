# lerobot_robot_realman

LeRobot 插件：将 Realman 机械臂接入 LeRobot 生态，统一摄像头与控制接口，可用于录制/评测/训练/在线推理。

- 包名以 `lerobot_robot_` 前缀命名，便于 `lerobot` 自动发现
- 提供 `RealmanRobotConfig` 与 `RealmanRobot`，可在 CLI 与代码中引用

## 安装

```bash
pip install -e .
```

## 用法示例（代码）

```python
from lerobot_robots import make_robot_from_config
from lerobot_robot_realman.realman_robot import RealmanRobotConfig

cfg = RealmanRobotConfig(
    left_ip="192.168.0.18",
    right_ip="192.168.0.19",
    port=8080,
    cameras={
        "cam_1": {"type": "opencv", "index_or_path": 2, "fps": 30, "width": 640, "height": 480},
    },
    arm="right_arm",
)
robot = make_robot_from_config(cfg)
robot.connect()
obs = robot.get_observation()
action = {"a0":0.0, "a1":0.0, "a2":0.0, "a3":0.0, "a4":0.0, "a5":0.0, "grip":1.0}
robot.send_action(action)
```

## 与现有 Realman 控制器配合

内部包装了 `Realman/robot_controller.py`，在 `get_observation()` 中读取相机与机器人状态；在 `send_action()` 中发送关节或笛卡尔增量并控制夹爪。
