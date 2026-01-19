from dataclasses import dataclass
from ..config import TeleoperatorConfig


@TeleoperatorConfig.register_subclass("vr")
@dataclass
class VRTeleopConfig(TeleoperatorConfig):
    # ROS topic to listen for TeleOptCmd messages
    topic: str = '/teleoperation/right_cmd'
    # When true, try to use a reliable QoS for ROS subscriptions (if using ROS2)
    qos_reliable: bool = False
    # Name for the ros node created by the teleop (internal)
    node_name: str = 'lerobot_vr_teleop'
    # If rclpy is not available, use rosbridge websocket at this URL
    websocket_url: str = 'ws://localhost:9090'
