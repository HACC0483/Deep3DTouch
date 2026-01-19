import logging
import time
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict

from lerobot.robots.robot import Robot
from lerobot.robots.config import RobotConfig
from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.cameras import CameraConfig

# 尝试导入 RobotController
try:
    from lerobot.robots.realman.robot_controller import RobotController, ArmControlMode
except ImportError:
    RobotController = None
    ArmControlMode = None

@dataclass
class RealmanRobotConfig(RobotConfig):
    type: str = "realman_robot"
    
    # 机械臂 IP 配置
    left_ip: str = "192.168.0.18"
    right_ip: str = "192.168.0.19"
    
    # （已移除：ROS 控制相关选项，项目仅使用 SDK 控制）
    
    # 默认校准路径
    calibration_dir: Path = Path(".cache/calibration/realman_robot")
    
    # 相机配置 (支持通过命令行覆盖)
    cameras: dict[str, CameraConfig] = field(default_factory=dict)

    # 当为 True 时，认为外部 ROS 控制节点负责下发运动指令；
    # 本 RealmanRobot 仅用于读取状态 / 相机观测，不主动 send_action。
    # 用于 "use_ros_controller=true" 的录制场景，避免双通路同时控制机械臂。
    use_ros_controller: bool = False

    # 允许的最大相对移动量 (用于安全限制，可选)
    max_relative_target: float | None = None

    # 可选：URDF 路径与工具坐标系名称，主要用于上层
    # HIL‑SERL 的 IK / 可视化等组件；在机器人本身可以不强制使用。
    urdf_path: str | None = None
    tool_frame_id: str | None = None

# 注册配置
RobotConfig.register_subclass("realman_robot", RealmanRobotConfig)


class RealmanRobot(Robot):
    config_class = RealmanRobotConfig
    name = "realman_robot"

    def __init__(self, config: RealmanRobotConfig):
        super().__init__(config)
        self.config = config
        self.logger = logging.getLogger(self.name)

        if RobotController is None:
            raise ImportError("Could not import RobotController. Please check lerobot/robots/realman/robot_controller.py")

        # 构造 RobotController 需要的配置字典
        controller_config = {
            'left_arm': {
                'ip': config.left_ip, 
                'port': 8080, 
                'has_gripper': True,
                'udp': {'target_ip': '192.168.0.10', 'port': 8008}
            },
            'right_arm': {
                'ip': config.right_ip, 
                'port': 8080, 
                'has_gripper': True,
                'udp': {'target_ip': '192.168.0.10', 'port': 8009}
            }
        }

        self.logger.info(f"Initializing SDK RobotController (Direct IP Control)")
        self._controller = RobotController(controller_config)

        # 2. 初始化相机 (使用 LeRobot 标准工具)
        self.cameras = make_cameras_from_configs(config.cameras)
        self.logger.info(f"Initialized {len(self.cameras)} cameras: {list(self.cameras.keys())}")

    @property
    def observation_features(self) -> dict:
        features: Dict[str, Any] = {}
        # 1. 机械臂状态特征（全部为标量 float，方便数据集拼成 observation.state 向量）
        for arm in ["left_arm", "right_arm"]:
            # 7 个关节角
            for i in range(7):
                features[f"{arm}_joint_{i}"] = float

            # 末端位姿四元数 [x, y, z, qx, qy, qz, qw]
            for coord in ["x", "y", "z", "qx", "qy", "qz", "qw"]:
                features[f"{arm}_{coord}"] = float

        # 2. 自动添加相机特征：key 用相机短名（如 "cam1"），值为 (H, W, 3)
        for cam_name, cam in self.cameras.items():
            cfg = self.config.cameras[cam_name]
            features[cam_name] = (cfg.height, cfg.width, 3)

        return features

    @property
    def action_features(self) -> dict:
        # 动作空间：8维 (7维位姿 + 1维夹爪)
        # [x, y, z, qx, qy, qz, qw, gripper]
        features = {}
        for arm in ['left_arm', 'right_arm']:
            features[f"action.{arm}_x"] = float
            features[f"action.{arm}_y"] = float
            features[f"action.{arm}_z"] = float
            features[f"action.{arm}_qx"] = float
            features[f"action.{arm}_qy"] = float
            features[f"action.{arm}_qz"] = float
            features[f"action.{arm}_qw"] = float
            features[f"action.{arm}_gripper"] = float
        return features

    @property
    def is_connected(self) -> bool:
        return len(self._controller.connected_arms) > 0

    def connect(self):
        self.logger.info("Connecting to Realman Robot...")
        # Controller 在 init 时已经尝试连接了
        
        # 连接相机
        for name, cam in self.cameras.items():
            if not cam.is_connected:
                self.logger.info(f"Connecting camera: {name}")
                cam.connect()
        
        self.logger.info("Realman Robot Connected.")

    def disconnect(self):
        self.logger.info("Disconnecting Realman Robot...")
        self._controller.disconnect_all()
        for cam in self.cameras.values():
            cam.disconnect()

    def calibrate(self):
        pass

    def configure(self):
        pass
        
    @property
    def is_calibrated(self) -> bool:
        return True

    def get_observation(self) -> dict:
        """获取观测数据：机械臂状态 (含末端位姿) + 相机图像"""
        obs: Dict[str, Any] = {}

        # 1. 获取机械臂状态: 关节角 + 末端 pose_quaternion
        states = self._controller.get_all_states()

        for arm in ["left_arm", "right_arm"]:
            state = states.get(arm)
            if not state:
                continue

            # 关节角 7 维 -> 展开为 7 个标量
            joint_positions = state.get("joint_positions")
            if joint_positions is not None:
                for i in range(7):
                    obs[f"{arm}_joint_{i}"] = float(joint_positions[i])

            # 末端位姿四元数 7 维 [x, y, z, qx, qy, qz, qw] -> 展开为 7 个标量
            pose_quaternion = state.get("pose_quaternion")
            if pose_quaternion is not None and len(pose_quaternion) >= 7:
                obs[f"{arm}_x"] = float(pose_quaternion[0])
                obs[f"{arm}_y"] = float(pose_quaternion[1])
                obs[f"{arm}_z"] = float(pose_quaternion[2])
                obs[f"{arm}_qx"] = float(pose_quaternion[3])
                obs[f"{arm}_qy"] = float(pose_quaternion[4])
                obs[f"{arm}_qz"] = float(pose_quaternion[5])
                obs[f"{arm}_qw"] = float(pose_quaternion[6])

        # 2. 获取相机图像 (使用 async_read，提高稳定性；失败时立即抛出异常)
        for name, cam in self.cameras.items():
            try:
                # 使用 async_read，增加超时时间到 1s，确保高负载下能等到帧
                image = cam.async_read(timeout_ms=1000)
            except Exception as e:
                # 不再使用缓存帧或全黑帧兜底，直接失败以便及早暴露问题
                self.logger.error(f"Failed to read image from camera '{name}': {e}")
                raise

            if image is None:
                # 明确禁止返回 None，避免后续默默录制黑图
                raise RuntimeError(f"Camera '{name}' returned None image in get_observation().")

            # 与 observation_features 中的键名保持一致：使用相机短名
            obs[name] = image
                
        return obs

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        """
        执行动作。
        当前约定：
        - `action` 为字典，包含 16 个标量：
          `left_arm_x ... left_arm_qw, left_arm_gripper, right_arm_x ... right_arm_qw, right_arm_gripper`；
        - 也兼容带前缀形式：`action.left_arm_x` 等；如果短名和长名都存在，优先使用短名。
        """
        # 录制场景：由外部 ROS 控制器负责控制机械臂时，本类不主动下发任何命令，
        # 仅用于 get_observation() / 相机采集，避免与 ROS 控制链路相互干扰。
        if getattr(self.config, "use_ros_controller", False):
                self.logger.debug("RealmanRobot.send_action skipped because use_ros_controller=True")
                return action

        # 准备每条手臂的上次发送时间（用于简单节流）
        if not hasattr(self, "_last_send_times"):
            self._last_send_times = {"left_arm": 0.0, "right_arm": 0.0}
        min_interval = 0.0  # seconds; set >0 to throttle

        def _maybe_send(arm_name: str, pose: np.ndarray, gripper_close: bool):
            # Throttle
            now = time.time()
            if now - self._last_send_times.get(arm_name, 0.0) < min_interval:
                self.logger.debug(f"Throttled send for {arm_name}")
                return

            # Apply max_relative_target clamping if configured
            try:
                if self.config.max_relative_target is not None:
                    states = self._controller.get_all_states()
                    st = states.get(arm_name) or {}
                    cur_pose = st.get("pose_quaternion")
                    if cur_pose is not None and len(cur_pose) >= 7:
                        cur_pos = np.asarray(cur_pose[:3], dtype=np.float32)
                        req_pos = np.asarray(pose[:3], dtype=np.float32)
                        delta = req_pos - cur_pos
                        norm = float(np.linalg.norm(delta))
                        max_rel = float(self.config.max_relative_target)
                        if norm > max_rel and norm > 0:
                            scaled_delta = (delta / norm) * max_rel
                            new_pos = cur_pos + scaled_delta
                            pose = np.array(list(new_pos) + list(pose[3:7]), dtype=np.float32)
                            self.logger.debug(
                                f"Clamped {arm_name} move from {norm:.3f} to {max_rel:.3f} by scaling delta"
                            )
            except Exception as e:
                self.logger.warning(f"Failed to apply max_relative_target for {arm_name}: {e}")

            # Send with exception handling
            try:
                self._controller.send_command(arm_name, ArmControlMode.OSC_CARTESIAN_POSE, pose, gripper_close=gripper_close)
                self._last_send_times[arm_name] = now
                self.logger.debug(f"Sent {arm_name} pose {pose[:3]} gripper={gripper_close}")
            except Exception as e:
                self.logger.error(f"Error sending command to {arm_name}: {e}")

        # 唯一的数据路径：按键名组装每个手臂的 8 维向量
        suffixes = ["x", "y", "z", "qx", "qy", "qz", "qw", "gripper"]

        for arm_name in ["left_arm", "right_arm"]:
            raw_vals: list[float] = []
            for suf in suffixes:
                # 优先使用短名，如 "left_arm_x"；否则退回 "action.left_arm_x"
                short_key = f"{arm_name}_{suf}"
                long_key = f"action.{arm_name}_{suf}"
                if isinstance(action, dict) and short_key in action:
                    v = action[short_key]
                elif isinstance(action, dict) and long_key in action:
                    v = action[long_key]
                else:
                    v = 0.0
                raw_vals.append(float(v))

            raw_action = np.asarray(raw_vals, dtype=np.float32)

            # 安全检查：全 0 视为 no-op
            if np.allclose(raw_action, 0.0):
                continue

            pose = raw_action[:7]
            gripper_close = bool(raw_action[7] > 0.5)
            _maybe_send(arm_name, pose, gripper_close)

        return action