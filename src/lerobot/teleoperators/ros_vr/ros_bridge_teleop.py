import logging
import numpy as np
import roslibpy
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import sys
import time

from lerobot.teleoperators.teleoperator import Teleoperator
from lerobot.teleoperators.config import TeleoperatorConfig
from lerobot.teleoperators.utils import TeleopEvents

from lerobot.robots.realman.robot_controller import RobotController

@dataclass
class RosBridgeTeleopConfig(TeleoperatorConfig):
    type: str = "ros_vr_teleop"
    
    # RosBridge 连接配置
    rosbridge_host: str = "localhost"
    rosbridge_port: int = 9090
    
    # 话题配置
    left_topic: str = "/teleoperation/left_cmd"
    right_topic: str = "/teleoperation/right_cmd"
    
    calibration_dir: Path = Path(".cache/calibration/ros_vr_teleop")

TeleoperatorConfig.register_subclass("ros_vr_teleop", RosBridgeTeleopConfig)


class RosBridgeTeleop(Teleoperator):
    config_class = RosBridgeTeleopConfig
    name = "ros_vr_teleop"

    def __init__(self, config: RosBridgeTeleopConfig):
        super().__init__(config)
        self.config = config
        self.logger = logging.getLogger(self.name)
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter("[%(name)s] %(levelname)s: %(message)s")
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
        self.logger.setLevel(logging.INFO)

        # 1. 初始化 RosBridge (保留用于监听录制事件/按钮状态)
        self.client = roslibpy.Ros(host=config.rosbridge_host, port=config.rosbridge_port)
        
        # 缓存消息用于事件判断 (record_state, rating 等)
        self.latest_msgs = {'left': None, 'right': None}
        
        self.ros_record_state = "stop_record"
        self.ros_primary_thumb = 0
        self._prev_record_state = "idle"
        self._debug_msg_count = 0
        
        # 2. 初始化默认动作
        self.default_actions = {}
        suffixes = ['x', 'y', 'z', 'qx', 'qy', 'qz', 'qw', 'gripper']
        for arm in ['left', 'right']:
            for suffix in suffixes:
                self.default_actions[f"{arm}_arm_{suffix}"] = 0.0
        
        self.left_listener = roslibpy.Topic(self.client, config.left_topic, 'deeptouch_interface/msg/TeleOptCmd')
        self.right_listener = roslibpy.Topic(self.client, config.right_topic, 'deeptouch_interface/msg/TeleOptCmd')

        # --- [新增] 初始化 RobotController ---
        # 这里的配置应该与 robot_controller.py 中的一致
        # 如果您的 IP 不同，请修改这里
        self.robot_configs = {
            'left_arm': {
                'ip': '192.168.0.18', 'port': 8080,
                'udp': {'port': 8008, 'target_ip': '192.168.0.10'}, # 注意端口不要与 Robot 类冲突
                'has_gripper': True
            },
            'right_arm': {
                'ip': '192.168.0.19', 'port': 8080,
                'udp': {'port': 8009, 'target_ip': '192.168.0.10'},
                'has_gripper': True
            }
        }
        self.logger.info("Initializing RobotController for state reading...")
        self.arm_controller = RobotController(self.robot_configs)
        # ------------------------------------

    @property
    def action_features(self) -> dict:
        # 保持原样，定义数据结构
        return {
            "dtype": "float32",
            "shape": (8,),
            "names": [
                "left_arm_x", "left_arm_y", "left_arm_z",
                "left_arm_qx", "left_arm_qy", "left_arm_qz", "left_arm_qw",
                "left_arm_gripper",
            ],
        }

    @property
    def feedback_features(self) -> dict:
        return {}

    @property
    def is_connected(self) -> bool:
        return self.client.is_connected

    def connect(self):
        try:
            # 连接 ROS
            self.logger.info(f"Connecting to RosBridge...")
            self.client.run(timeout=10)
            self.left_listener.subscribe(lambda msg: self._on_msg('left', msg))
            self.right_listener.subscribe(lambda msg: self._on_msg('right', msg))
            
            # --- [新增] 连接机械臂 ---
            self.logger.info("Connecting to Robots via SDK...")
            results = self.arm_controller.connect_all()
            self.logger.info(f"Robot connection results: {results}")
            # -----------------------

        except Exception as e:
            self.logger.error(f"Connection failed: {e}")
            raise ConnectionError(f"Connection failed: {e}")

    def disconnect(self):
        # 断开 ROS
        if self.client.is_connected:
            self.left_listener.unsubscribe()
            self.right_listener.unsubscribe()
            self.client.terminate()
        
        # --- [新增] 断开机械臂 ---
        if hasattr(self, 'arm_controller'):
            self.arm_controller.disconnect_all()
            self.arm_controller.shutdown_executor()
        # -----------------------
        
        self.logger.info("Disconnected.")

    def calibrate(self):
        pass

    def configure(self):
        pass

    @property
    def is_calibrated(self) -> bool:
        return True

    def _on_msg(self, arm_name, msg):
        """仅用于接收录制状态(record_state)和按钮事件，不再用于获取动作"""
        try:
            self.latest_msgs[arm_name] = msg
            if isinstance(msg, dict):
                if 'record_state' in msg:
                    val = msg.get('record_state')
                    if val is not None:
                        self.ros_record_state = str(val)
                if 'primary_thumb' in msg:
                    try:
                        val = msg.get('primary_thumb')
                        self.ros_primary_thumb = int(float(val)) if val is not None else 0
                    except ValueError:
                        pass
        except Exception as e:
            self.logger.error(f"Error inside _on_msg: {e}")

    def get_action(self) -> dict[str, Any]:
        """
        [修改] 从 RobotController 获取真实机械臂状态作为 Action
        """
        actions = self.default_actions.copy()
        
        # 获取所有手臂的最新状态
        # get_all_states 返回格式: {'left_arm': {...state_dict...}, 'right_arm': ...}
        # state_dict 包含 'pose_quaternion' (np.array) 和 'gripper_info' (dict)
        states = self.arm_controller.get_all_states()

        for arm_key in ['left', 'right']:
            full_arm_name = f"{arm_key}_arm" # e.g. "left_arm"
            
            # 检查是否有数据
            if full_arm_name in states and states[full_arm_name] is not None:
                state = states[full_arm_name]
                
                # 1. 解析位姿 [x, y, z, qx, qy, qz, qw]
                if 'pose_quaternion' in state:
                    pq = state['pose_quaternion']
                    actions[f"{full_arm_name}_x"] = float(pq[0])
                    actions[f"{full_arm_name}_y"] = float(pq[1])
                    actions[f"{full_arm_name}_z"] = float(pq[2])
                    actions[f"{full_arm_name}_qx"] = float(pq[3])
                    actions[f"{full_arm_name}_qy"] = float(pq[4])
                    actions[f"{full_arm_name}_qz"] = float(pq[5])
                    actions[f"{full_arm_name}_qw"] = float(pq[6])

                # 2. 解析夹爪
                # robot_controller.py 中: gripper_close=1 为闭合, 其他为松开
                if 'gripper_info' in state:
                    g_info = state['gripper_info']
                    is_closed = (g_info.get('gripper_close', -1) == 1)
                    actions[f"{full_arm_name}_gripper"] = 1.0 if is_closed else 0.0
            
            else:
                # 如果没有读到数据，保持默认值 (0.0) 或打印警告
                # self.logger.warning(f"No state data for {full_arm_name}")
                pass

        return actions

    def send_feedback(self, feedback: dict[str, Any]) -> None:
        pass

    def get_teleop_events(self) -> dict[str, Any]:
        # 保持原有逻辑不变，继续使用从 ROS 消息中解析出的事件
        events: dict[TeleopEvents, Any] = {
            TeleopEvents.IS_INTERVENTION: False,
            TeleopEvents.TERMINATE_EPISODE: False,
            TeleopEvents.SUCCESS: False,
            TeleopEvents.FAILURE: False,
            TeleopEvents.RERECORD_EPISODE: False,
        }

        right_msg = self.latest_msgs.get("right")
        left_msg = self.latest_msgs.get("left")
        
        # 简单的干预检测：如果有 ROS 消息进来且 follow 为 true (虽然现在 action 不用它，但逻辑保留)
        try:
            is_follow_left = bool(left_msg.get("is_follow", False)) if isinstance(left_msg, dict) else False
            is_follow_right = bool(right_msg.get("is_follow", False)) if isinstance(right_msg, dict) else False
        except Exception:
            is_follow_left = False; is_follow_right = False
        events[TeleopEvents.IS_INTERVENTION] = is_follow_left or is_follow_right

        # 状态机逻辑
        record_state = self.ros_record_state
        rating = 0
        if isinstance(right_msg, dict):
            if "record_state" in right_msg:
                try: record_state = str(right_msg.get("record_state", record_state))
                except: pass
            if "rating" in right_msg:
                try: rating = int(right_msg.get("rating", 0))
                except: pass

        prev_state = self._prev_record_state
        cur_state = record_state
        self._prev_record_state = cur_state
        self.ros_record_state = cur_state

        if prev_state == cur_state:
            return events

        if cur_state == "recording" and prev_state == "idle":
            self.logger.info("State: idle -> recording")
        
        if cur_state == "stop_record" and prev_state == "recording":
             self.logger.info("State: recording -> stop_record (Confirm save within 10s)")

        if cur_state == "save" and prev_state == "stop_record":
            events[TeleopEvents.TERMINATE_EPISODE] = True
            if rating == 1: events[TeleopEvents.SUCCESS] = True
            elif rating == 255: events[TeleopEvents.FAILURE] = True
            self.logger.info(f"State: stop_record -> save (Rating: {rating})")

        elif cur_state == "idle" and prev_state in ["recording", "stop_record"]:
            events[TeleopEvents.TERMINATE_EPISODE] = True
            events[TeleopEvents.RERECORD_EPISODE] = True
            self.logger.info("State: -> idle (Discarded)")

        return events