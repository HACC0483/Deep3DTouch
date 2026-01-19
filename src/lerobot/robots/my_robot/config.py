"""Configuration for MyRobot.

填入真实的连接参数（IP/串口等）、关节/夹爪限制、相机配置等。
"""
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional

from lerobot.cameras import CameraConfig
from ..config import RobotConfig


@RobotConfig.register_subclass("my_robot")
@dataclass
class ConfigMyRobot(RobotConfig):
    """Config dataclass for MyRobot.

    必填/需核实字段：
    - ip/port：控制器通信端点。
    - dof：机械臂关节数（不含夹爪）。
    - joint_limits：各关节位置/开度范围（弧度或工程单位）。
    - gripper_limits：夹爪闭合/张开范围值。
    - control_mode："joint_velocity" | "joint_position" | "cartesian_delta"。
    - cameras：若使用相机，需提供每路相机的 width/height/fps。
    - calibration_dir：标定/归零数据保存目录（可留空使用默认）。
    """

    id: str = "my_robot"  # factory key
    description: str = "Custom robot placeholder. Replace with actual hardware description."

    # Connection parameters (fill with real values)
    ip: str = "0.0.0.0"  # Robot controller IP
    port: int = 0  # API/control port
    aux_ports: Dict[str, int] = field(default_factory=dict)  # e.g., {"telemetry": 12345}

    # Degrees of freedom (arm joints excluding gripper)
    dof: int = 6
    has_gripper: bool = True

    # Joint limits (min, max) per joint index
    joint_limits: List[Tuple[float, float]] = field(default_factory=lambda: [(-3.14, 3.14)] * 6)
    gripper_limits: Tuple[float, float] = (0.0, 1.0)  # closed, open

    # Safety limits (velocity, effort)
    max_joint_velocity: float = 1.0  # rad/s
    max_joint_accel: Optional[float] = None

    # Control mode: choose based on SDK capability
    control_mode: str = "joint_velocity"

    # Cameras: name -> CameraConfig（若不使用相机可留空）
    cameras: Dict[str, CameraConfig] = field(default_factory=dict)

    # Calibration storage
    # RobotConfig 已支持 Path 类型的 calibration_dir；可留空使用默认路径
    # calibration_dir: Path | None = None

    # Action scaling override: raw policy output to SDK units
    action_scale_joint: float = 1.0
    action_scale_gripper: float = 1.0

    # Optional custom metadata
    extra: Dict[str, str] = field(default_factory=dict)

    def validate(self) -> None:  # 可在使用前手动调用
        assert self.dof == len(self.joint_limits), "dof 必须等于 joint_limits 的长度"
        assert self.control_mode in {"joint_velocity", "joint_position", "cartesian_delta"}
        if self.has_gripper:
            assert self.gripper_limits[0] < self.gripper_limits[1], "gripper_limits 非法"
