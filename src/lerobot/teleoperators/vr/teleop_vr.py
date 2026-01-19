import threading
import time
from typing import Any

import numpy as np

from ..teleoperator import Teleoperator
from ..utils import TeleopEvents
from .configuration_vr import VRTeleopConfig


class VRTeleop(Teleoperator):
    """Simple ROS2-based VR teleoperator that subscribes to `TeleOptCmd`.

    This class listens for `deeptouch_interface/TeleOptCmd` messages and
    converts them into a small action dict compatible with LeRobot teleop
    pipelines (delta_x, delta_y, delta_z, gripper).
    """

    config_class = VRTeleopConfig
    name = "vr"

    def __init__(self, config: VRTeleopConfig):
        super().__init__(config)
        self.config = config
        self._last_cmd = None
        self._prev_pos = None
        self._node = None
        self._spin_thread = None
        self._connected = False

    @property
    def action_features(self) -> dict:
        # action now includes translation deltas + orientation quaternion + gripper (gripper at last index)
        return {
            "dtype": "float32",
            "shape": (8,),
            "names": {
                "delta_x": 0,
                "delta_y": 1,
                "delta_z": 2,
                "qx": 3,
                "qy": 4,
                "qz": 5,
                "qw": 6,
                "gripper": 7,
            },
        }

    @property
    def feedback_features(self) -> dict:
        return {}

    def is_connected(self) -> bool:
        return self._connected

    def connect(self, calibrate: bool = True) -> None:
        # Prefer rclpy if available, otherwise fallback to rosbridge websocket
        try:
            import rclpy
            from rclpy.node import Node
            from deeptouch_interface.msg import TeleOptCmd
            from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy
            use_rclpy = True
        except Exception:
            use_rclpy = False

        if use_rclpy:
            # init rclpy if not already
            try:
                if not rclpy.ok():
                    rclpy.init()
            except Exception:
                pass

            # Create node and subscription, spin in background thread
            self._node = Node(self.config.node_name)

            qos = QoSProfile(reliability=QoSReliabilityPolicy.RELIABLE if self.config.qos_reliable else QoSReliabilityPolicy.BEST_EFFORT,
                             history=QoSHistoryPolicy.KEEP_LAST, depth=5)

            def _cb(msg: Any):
                # store latest TeleOptCmd
                self._last_cmd = msg

            self._sub = self._node.create_subscription(TeleOptCmd, self.config.topic, _cb, qos)

            def _spin():
                try:
                    rclpy.spin(self._node)
                except Exception:
                    pass

            self._spin_thread = threading.Thread(target=_spin, daemon=True)
            self._spin_thread.start()

            # small wait to ensure subscription is active
            time.sleep(0.05)
            self._connected = True
            self._use_ws = False
            return

        # Fallback: use rosbridge websocket
        try:
            import websocket
            import json
        except Exception as e:
            raise RuntimeError("Neither rclpy nor websocket-client available: %s" % e)

        self._use_ws = True
        self._ws_url = getattr(self.config, "websocket_url", "ws://localhost:9090")
        self._ws_app = None

        topic = self.config.topic

        def _on_message(ws, message):
            try:
                data = json.loads(message)
            except Exception:
                return
            if data.get("op") != "publish":
                return
            if data.get("topic") != topic:
                return
            msg = data.get("msg")
            if not msg:
                return
            # store dict message
            self._last_cmd = msg

        def _on_error(ws, err):
            pass

        def _on_close(ws, code, reason):
            pass

        def _on_open(ws):
            # subscribe to topic
            sub = {"op": "subscribe", "topic": topic}
            try:
                ws.send(json.dumps(sub))
            except Exception:
                pass

        self._ws_app = websocket.WebSocketApp(self._ws_url, on_message=_on_message, on_error=_on_error, on_close=_on_close, on_open=_on_open)

        def _ws_thread():
            try:
                self._ws_app.run_forever()
            except Exception:
                pass

        self._spin_thread = threading.Thread(target=_ws_thread, daemon=True)
        self._spin_thread.start()
        # give some time for connection
        time.sleep(0.1)
        self._connected = True

    def get_action(self) -> dict[str, Any]:
        # If no command yet, return zero action
        if self._last_cmd is None:
            return {"delta_x": 0.0, "delta_y": 0.0, "delta_z": 0.0, "gripper": 1.0}

        cmd = self._last_cmd

        # Two supported formats:
        # - rclpy message object with .hand_pose.position.x
        # - dict coming from rosbridge JSON
        dx = dy = dz = 0.0
        gripper = 1.0
        qx = qy = qz = qw = 0.0
        try:
            # rclpy message
            p = cmd.hand_pose.position
            cx = float(p.x); cy = float(p.y); cz = float(p.z)
            # compute delta relative to previous position
            if self._prev_pos is None:
                dx = dy = dz = 0.0
            else:
                dx = float(cx - self._prev_pos[0]); dy = float(cy - self._prev_pos[1]); dz = float(cz - self._prev_pos[2])
            self._prev_pos = (cx, cy, cz)
            gripper = 1.0 if bool(cmd.gripper_cmd) else 0.0
            o = cmd.hand_pose.orientation
            qx = float(o.x); qy = float(o.y); qz = float(o.z); qw = float(o.w)
        except Exception:
            # try dict from websocket/rosbridge
            try:
                hp = cmd.get("hand_pose") or cmd.get("handPose") or {}
                pos = hp.get("position") if isinstance(hp, dict) else None
                if pos:
                    cx = float(pos.get("x", 0.0)); cy = float(pos.get("y", 0.0)); cz = float(pos.get("z", 0.0))
                    if self._prev_pos is None:
                        dx = dy = dz = 0.0
                    else:
                        dx = float(cx - self._prev_pos[0]); dy = float(cy - self._prev_pos[1]); dz = float(cz - self._prev_pos[2])
                    self._prev_pos = (cx, cy, cz)
                ori = hp.get("orientation") if isinstance(hp, dict) else None
                if ori:
                    qx = float(ori.get("x", 0.0)); qy = float(ori.get("y", 0.0)); qz = float(ori.get("z", 0.0)); qw = float(ori.get("w", 1.0))
                gripper = 1.0 if bool(cmd.get("gripper_cmd") or cmd.get("gripperCmd") or cmd.get("gripper")) else 0.0
            except Exception:
                dx = dy = dz = 0.0

        return {
            "delta_x": np.float32(dx),
            "delta_y": np.float32(dy),
            "delta_z": np.float32(dz),
            "qx": np.float32(qx),
            "qy": np.float32(qy),
            "qz": np.float32(qz),
            "qw": np.float32(qw),
            "gripper": np.float32(gripper),
        }

    def get_teleop_events(self) -> dict[str, Any]:
        # Provide minimal events interface used by processors. Use `is_follow` as intervention flag.
        if self._last_cmd is None:
            return {
                TeleopEvents.IS_INTERVENTION: False,
                TeleopEvents.TERMINATE_EPISODE: False,
                TeleopEvents.SUCCESS: False,
                TeleopEvents.RERECORD_EPISODE: False,
            }

        cmd = self._last_cmd
        try:
            is_intervention = bool(cmd.is_follow)
        except Exception:
            is_intervention = bool(cmd.get("is_follow") or cmd.get("isFollow")) if isinstance(cmd, dict) else False
        # record_state could be inspected for advanced behaviours; keep simple for now
        return {
            TeleopEvents.IS_INTERVENTION: is_intervention,
            TeleopEvents.TERMINATE_EPISODE: False,
            TeleopEvents.SUCCESS: False,
            TeleopEvents.RERECORD_EPISODE: False,
        }

    def disconnect(self) -> None:
        try:
            if getattr(self, "_use_ws", False):
                try:
                    if self._ws_app is not None:
                        try:
                            self._ws_app.close()
                        except Exception:
                            pass
                except Exception:
                    pass
            else:
                if self._node is not None:
                    try:
                        self._node.destroy_node()
                    except Exception:
                        pass
                    self._node = None
                try:
                    import rclpy
                    if rclpy.ok():
                        rclpy.shutdown()
                except Exception:
                    pass
        finally:
            self._connected = False

    def calibrate(self) -> None:
        # No hardware calibration required
        pass

    def is_calibrated(self) -> bool:
        return True

    def configure(self) -> None:
        # No-op
        pass

    def send_feedback(self, feedback: dict) -> None:
        # Not implemented for VR teleop
        pass
