"""
This file was intentionally removed from active use.
The project no longer supports ROS-based control for Realman robots.
Keep this placeholder to avoid accidental imports; it's safe but inert.
"""

from typing import Any

def __getattr__(name: str) -> Any:
    raise ImportError("ros_robot_controller has been removed. Use the SDK RobotController instead.")
