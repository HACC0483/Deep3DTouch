"""MyRobot implementation skeleton.

Fill in SDK integration in connect/get_observation/send_action.
Ensure action/obs schema matches your datasets and policies.
"""
from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np

from ..robot import Robot
from .config import ConfigMyRobot

# 简单特征规格占位；可替换为通用 Feature 或直接使用标准 dict 描述
class FeatureSpec:
    def __init__(self, shape, dtype):
        self.shape = shape
        self.dtype = dtype

Observation = Dict[str, Any]
Action = Dict[str, Any]


class MyRobot(Robot):
    """Skeleton robot with joint-velocity control and optional gripper.

    Contract:
    - observation():
      - proprio: {"q": (dof,), "dq": (dof,), "gripper": (1,)}
      - cameras (optional): keys from config.observation_camera_keys, RGB uint8 HxWx3
    - action():
      - if joint_velocity: first dof elements are joint delta/velocity; last dim is gripper command in [-1,1]
        convention: +1=open, -1=close, 0=hold
    """

    # 必填静态属性：与框架工厂/注册器对齐
    config_class = ConfigMyRobot
    name = "my_robot"

    def __init__(self, config: ConfigMyRobot):
        super().__init__(config)
        self.config = config
        self._connected: bool = False
        self._calibrated: bool = bool(self.calibration)
        self._last_obs: Optional[Observation] = None
        self._sdk = None  # replace with actual SDK client
        # calibration_dir 已在基类中创建

    # ---- Feature specs ----
    @property
    def observation_features(self) -> Dict[str, Any]:
        # 返回 dict: key -> 类型 或 shape tuple；与其它机器人类保持一致
        ft: Dict[str, Any] = {
            "proprio.q": (self.config.dof,),
            "proprio.dq": (self.config.dof,),
        }
        if self.config.has_gripper:
            ft["proprio.gripper"] = (1,)
        for cam, cam_cfg in self.config.cameras.items():
            ft[cam] = (cam_cfg.height, cam_cfg.width, 3)
        return ft

    @property
    def action_features(self) -> Dict[str, Any]:
        dim = self.config.dof + (1 if self.config.has_gripper else 0)
        return {"action": (dim,)}

    # ---- Lifecycle ----
    def connect(self, calibrate: bool = True) -> None:
        # TODO: initialize and connect to real SDK using self.config.ip/port
        # self._sdk = SDKClient(self.config.ip, self.config.port)
        # self._sdk.connect()
        self._connected = True
        # 若无标定文件且需要标定，执行标定
        if not self.is_calibrated and calibrate:
            self.calibrate()

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def is_calibrated(self) -> bool:
        return self._calibrated

    def calibrate(self) -> None:
        # TODO: implement homing/calibration sequence via SDK
        # Example: move to known home, read offsets
        # self._sdk.home()
        self._calibrated = True
        self._save_calibration({"timestamp": time.time()})

    def configure(self) -> None:
        # Optional: set control gains, limits via SDK
        pass

    # ---- IO ----
    def get_observation(self) -> Observation:
        # TODO: Replace with real reads from SDK and camera drivers
        q = np.zeros((self.config.dof,), dtype=np.float32)
        dq = np.zeros((self.config.dof,), dtype=np.float32)
        obs: Dict[str, Any] = {"proprio.q": q, "proprio.dq": dq}
        if self.config.has_gripper:
            obs["proprio.gripper"] = np.array([0.0], dtype=np.float32)

        # Cameras: plug your frames here as RGB uint8 arrays
        for cam in self.config.cameras.keys():
            # Placeholder empty image (None means not provided). You can provide real frames.
            # obs[cam] = np.zeros((480, 640, 3), dtype=np.uint8)
            pass

        self._last_obs = obs
        return obs

    def send_action(self, action: Action) -> Action:
        # Expect a flat vector under key "action"
        vec = action["action"].astype(np.float32)
        assert vec.shape[0] == self.action_features["action"][0]

        # Split joints and gripper
        dq = vec[: self.config.dof] * float(self.config.action_scale_joint)
        grip = None
        if self.config.has_gripper:
            grip = float(vec[-1]) * float(self.config.action_scale_gripper)
        # Safety clamp
        vmax = float(self.config.max_joint_velocity)
        dq = np.clip(dq, -vmax, vmax)
        # Optional: convert gripper [-1,1] to SDK units/positions
        # Convention: +1=open, -1=close

        # TODO: call SDK to send commands
        # if self.config.control_mode == "joint_velocity":
        #     self._sdk.send_joint_velocity(dq)
        # elif self.config.control_mode == "joint_position":
        #     q_curr = self._sdk.get_joint_positions()
        #     q_target = q_curr + dq  # interpret as delta
        #     self._sdk.send_joint_positions(q_target)
        # if grip is not None:
        #     self._sdk.set_gripper(grip)
        return action

    def disconnect(self) -> None:
        # if self._sdk:
        #     self._sdk.disconnect()
        self._connected = False

    # ---- Calibration helpers ----
    # Base Robot already implements _load_calibration/_save_calibration with MotorCalibration dict;
    # For custom non-motor data you can add additional files or extend calibration dict structure.
