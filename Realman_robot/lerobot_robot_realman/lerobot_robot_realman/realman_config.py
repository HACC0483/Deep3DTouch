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
        default_factory=lambda: [15.0, 50.0, 30.0, 90.0, 20.0, 90.0, 90.0]
    )
    right_init_joint_positions: List[float] = field(
        default_factory=lambda: [-12.079, -51.562, 143.600, 8.051, -22.66, 94.589, 87.145] #[165.0, -50.0, 150.0, 90.0, -20.0, 90.0, 90.0]
    )
    # 控制模式：joint_delta 或 osc_delta
    action_mode: str = "osc_delta"
    # 缩放（根据策略输出调节）
    scale_joint: float = 1.0
    scale_trans: float = 1.0
    scale_rot: float = 1.0
    scale_gripper: float = 1.0
