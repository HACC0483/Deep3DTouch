"""realman_config.py

模块说明：
    - 定义 `RealmanRobotConfig` 与简化的 `SimpleCameraConfig`，用于描述 Realman 机械臂的
        网络地址、摄像头配置、初始关节位姿与动作缩放等运行时参数。
    - 该配置对象由框架的 `RobotConfig` 注册并用于创建 Realman 机器人实例。

使用提示：
    - 修改默认的摄像头分辨率或帧率，请调整 `SimpleCameraConfig` 的默认值或在运行时通过
        配置传入不同的参数。
    - 如需新增配置字段（例如控制频率或安全参数），可以在 `RealmanRobotConfig` 中添加字段，
        并在 `realman_robot.py` 中读取使用。
"""

from dataclasses import dataclass, field
from lerobot.robots import RobotConfig
from typing import Dict, List

# 简化的摄像头配置：可以替换为 OpenCVCameraConfig 等
@dataclass
class SimpleCameraConfig:
    index_or_path: int | str
    fps: int = 30
    width: int = 640
    height: int = 480


@RobotConfig.register_subclass("realman_robot")
@dataclass
class RealmanRobotConfig(RobotConfig):
    left_ip: str = "192.168.0.18"
    right_ip: str = "192.168.0.19"
    port: int = 8080
    arm: str = "left_arm"  # 控制单臂，可选 left_arm/right_arm
    use_dual: bool = False
    cameras: Dict[str, SimpleCameraConfig] = field(default_factory=lambda: {
        "cam_1": SimpleCameraConfig(index_or_path=2, fps=30, width=640, height=480),
    })
    # 关节初始化位姿（7 关节）。如未使用可保持默认。
    left_init_joint_positions: List[float] = field(
        default_factory=lambda: [16.737,52.108,29.185,83.404,18.195,90.774,87.215] #[15.0, 50.0, 30.0, 90.0, 20.0, 90.0, 90.0]
    )
    right_init_joint_positions: List[float] = field(
        default_factory=lambda: [5.875,-72.779,93.664,84.180,11.549,94.480,47.923] #[4.47, -66.00, 96.600, 96.051, 2.66, 90.589, 48.145]
    )
    # 控制模式：joint_delta 或 osc_delta
    action_mode: str = "osc_delta"
    # 缩放（根据策略输出调节）
    scale_joint: float = 1.0
    scale_trans: float = 1.0
    scale_rot: float = 1.0
    scale_gripper: float = 1.0
    # 最大关节速度增量（rad/s）用于软件限幅以防抖动
    max_joint_delta_rad_per_sec: float = 3
    # 期望的控制器循环频率（Hz），用于估计每次发送允许的最大增量
    control_rate_hz: float = 120.0
    # Optional fields present in env JSONs
    tool_frame_id: str = "gripper"
    urdf_path: str | None = None
    # When disconnecting, optionally move the arm back to its configured
    # initial joint pose to leave the robot in a predictable state.
    restore_on_disconnect: bool = True
    # Velocity (deg/s or unit expected by controller) used for the restore move.
    restore_movej_velocity: float = 5.0
    # When True, avoid connecting to real hardware and run in dry-run (simulation) mode.
    dry_run: bool = False

# Also register a short alias 'realman' so config files using "type": "realman"
# will be recognized by draccus-based loaders.
RobotConfig.register_subclass("realman")(RealmanRobotConfig)
