from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np
import cv2
import torch

from lerobot.robots.robot import Robot
from .realman_config import RealmanRobotConfig, SimpleCameraConfig

try:
    # 尽量复用你已有的控制器
    from Realman.robot_controller import RobotController, ArmControlMode  # type: ignore
    _REALMAN_AVAILABLE = True
except Exception:
    RobotController = None  # type: ignore
    ArmControlMode = None  # type: ignore
    _REALMAN_AVAILABLE = False


class _CvCam:
    def __init__(self, cfg: SimpleCameraConfig):
        self.cfg = cfg
        self.cap = None

    @property
    def is_connected(self) -> bool:
        return self.cap is not None and self.cap.isOpened()

    def connect(self):
        self.cap = cv2.VideoCapture(self.cfg.index_or_path)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FPS, self.cfg.fps)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.height)

    def disconnect(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def read(self):
        if not self.is_connected:
            return None
        ok, frame = self.cap.read()
        return frame if ok else None


class RealmanRobot(Robot):
    config_class = RealmanRobotConfig
    name = "realman_robot"

    def __init__(self, config: RealmanRobotConfig):
        super().__init__(config)
        self._config = config
        self._calibrated = False
        self._cams: Dict[str, _CvCam] = {
            k: _CvCam(v) for k, v in self._config.cameras.items()
        }
        # 控制器实例（运行时注入）
        self._controller = None

    @property
    def config(self) -> RealmanRobotConfig:
        """向上层暴露统一的 config 属性"""
        return self._config

    # ============ 约定 ============
    @property
    def observation_features(self) -> dict:
        feats: Dict[str, Any] = {}
        # 关节（示例：6 维）+ 夹爪
        for i in range(6):
            feats[f"joint_{i+1}.pos"] = float
        feats["gripper"] = float
        # 图像
        for cam_key, cam_cfg in self.config.cameras.items():
            feats[cam_key] = (cam_cfg.height, cam_cfg.width, 3)
        return feats

    @property
    def action_features(self) -> list[str]:
        # 与策略的 7 维输出对齐：6 维位姿/关节增量 + 1 维夹爪
        return [f"a{i}" for i in range(6)] + ["grip"]

    # ============ 连接 ============
    @property
    def is_connected(self) -> bool:
        cams_ok = all(cam.is_connected for cam in self._cams.values())
        ctrl_ok = True if self._controller is not None else False
        return cams_ok and ctrl_ok

    def connect(self, calibrate: bool = False) -> None:
        # 摄像头
        for cam in self._cams.values():
            cam.connect()
        # 控制器
        if not _REALMAN_AVAILABLE:
            raise RuntimeError("Realman RobotController not available")
        robot_cfgs = {
            "left_arm": {
                "ip": self.config.left_ip,
                "port": self.config.port,
                "dof": 7,
                "has_gripper": True,
                "udp": {"cycle_time": 2, "port": 8008, "target_ip": "192.168.0.10"},
                "tool_frame_id": "gripper",
                "gripper_force": 350,
                "movej_velocity": 15.0,
                "init_pose": {"joint_positions": list(self.config.left_init_joint_positions)},
            },
            "right_arm": {
                "ip": self.config.right_ip,
                "port": self.config.port,
                "dof": 7,
                "has_gripper": True,
                "udp": {"cycle_time": 2, "port": 8009, "target_ip": "192.168.0.10"},
                "tool_frame_id": "gripper",
                "gripper_force": 350,
                "movej_velocity": 15.0,
                "init_pose": {"joint_positions": list(self.config.right_init_joint_positions)},
            },
        }
        self._controller = RobotController(robot_cfgs)

    def disconnect(self) -> None:
        if self._controller is not None:
            try:
                self._controller.disconnect_all()
            except Exception:
                pass
            self._controller = None
        for cam in self._cams.values():
            cam.disconnect()

    def configure(self) -> None:
        """
        设备配置钩子：可在此完成相机/控制器等初始化配置。
        当前无额外配置需求，保持 no-op。
        """
        return

    def calibrate(self) -> None:
        """
        标定钩子：如无显式标定流程，标记为已标定即可。
        若后续加入外参/内参标定，可在此加载或执行。
        """
        self._calibrated = True

    def is_calibrated(self) -> bool:
        """
        返回设备是否已完成标定。
        """
        return bool(getattr(self, "_calibrated", False))

    # ============ I/O ============
    def _read_robot_state(self) -> Tuple[np.ndarray, float]:
        if self._controller is None:
            return np.zeros(6, dtype=np.float32), 0.0
        arm = self.config.arm
        try:
            # 直接底层读取，避免依赖回调
            res = self._controller.robot_arms[arm].rm_get_current_arm_state()
            q = None
            if isinstance(res, (list, tuple)) and len(res) >= 2 and isinstance(res[1], dict):
                if "joints" in res[1]:
                    q = np.array(res[1]["joints"], dtype=np.float32)
                elif "joint" in res[1]:
                    q = np.array(res[1]["joint"], dtype=np.float32)
            if q is None:
                q = np.zeros(6, dtype=np.float32)
        except Exception:
            q = np.zeros(6, dtype=np.float32)
        # 夹爪状态（简化为 -1/1），可读取 controller 的夹爪信息
        grip = 0.0
        return q[:6], grip

    def get_observation(self) -> dict:
        if not self.is_connected:
            raise ConnectionError("realman_robot not connected")
        obs: Dict[str, Any] = {}
        q, grip = self._read_robot_state()
        for i in range(6):
            obs[f"joint_{i+1}.pos"] = float(q[i])
        obs["gripper"] = float(grip)
        for cam_key, cam in self._cams.items():
            frame = cam.read()
            if frame is None:
                h, w, _ = self.observation_features[cam_key]
                obs[cam_key] = np.zeros((h, w, 3), dtype=np.uint8)
            else:
                obs[cam_key] = frame
        return obs

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        if self._controller is None:
            return action
        arm = self.config.arm
        # 从 action dict 组装 7 维
        a = np.array([action.get(f"a{i}", 0.0) for i in range(6)] + [action.get("grip", 0.0)], dtype=np.float32)
        mode = self.config.action_mode
        if mode == "joint_delta":
            # 关节增量
            dq = a[:6] * float(self.config.scale_joint)
            grip = float(a[6]) * float(self.config.scale_gripper)
            # 读取当前关节再叠加
            try:
                res = self._controller.robot_arms[arm].rm_get_current_arm_state()
                cur_q = None
                if isinstance(res, (list, tuple)) and len(res) >= 2 and isinstance(res[1], dict):
                    if "joints" in res[1]:
                        cur_q = np.array(res[1]["joints"], dtype=np.float32)
                    elif "joint" in res[1]:
                        cur_q = np.array(res[1]["joint"], dtype=np.float32)
                if cur_q is None:
                    return action
                target_q = cur_q.copy()
                target_q[:6] += dq[:6]
                self._controller.send_command(arm, ArmControlMode.JOINT_POSITION, target_q, gripper_close=(grip > 0))
            except Exception:
                pass
        else:
            # 笛卡尔增量
            dtrans = a[:3] * float(self.config.scale_trans)
            drot = a[3:6] * float(self.config.scale_rot)
            dpose = np.concatenate([dtrans, drot])
            grip = float(a[6]) * float(self.config.scale_gripper)
            try:
                self._controller.send_command(arm, ArmControlMode.OSC_CARTESIAN_POSE, dpose, gripper_close=(grip > 0))
            except Exception:
                pass
        return action
