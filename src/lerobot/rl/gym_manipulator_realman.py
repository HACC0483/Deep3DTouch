#!/usr/bin/env python

# Realman-specific variant of the HIL-SERL gym manipulator entrypoint.
# It reuses the generic control loop from `gym_manipulator.py` but
# provides a custom Gym environment and processor pipeline that operate
# directly on the RealmanRobot interface and ros_vr_teleop teleoperator.

import logging
import time
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
import torch

from lerobot.configs import parser
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.envs.configs import HILSerlRobotEnvConfig
from lerobot.processor import (
    AddBatchDimensionProcessorStep,
    AddTeleopActionAsComplimentaryDataStep,
    AddTeleopEventsAsInfoStep,
    DataProcessorPipeline,
    DeviceProcessorStep,
    EnvTransition,
    ImageCropResizeProcessorStep,
    RewardClassifierProcessorStep,
    TimeLimitProcessorStep,
    TransitionKey,
    VanillaObservationProcessorStep,
    create_transition,
)
from lerobot.processor.converters import identity_transition
from lerobot.rl.gym_manipulator import (
    DatasetConfig,
    GymManipulatorConfig,
    control_loop,
    step_env_and_process_transition,
)
from lerobot.robots import RobotConfig, make_robot_from_config
from lerobot.robots.robot import Robot
from lerobot.teleoperators import make_teleoperator_from_config
from lerobot.teleoperators.teleoperator import Teleoperator
from lerobot.teleoperators.utils import TeleopEvents
from lerobot.utils.constants import ACTION, DONE, OBS_IMAGES, OBS_STATE, REWARD
from lerobot.utils.robot_utils import busy_wait

logging.basicConfig(level=logging.INFO)


class RealmanRobotEnv(gym.Env):
    """Gym wrapper around RealmanRobot.

    This environment exposes:
    - observation: {"agent_pos": np.ndarray, "pixels": {cam_name: image}, **raw_obs}
      which is then normalized by `VanillaObservationProcessorStep`.
    - action: 8D vector [x, y, z, qx, qy, qz, qw, gripper] for the left arm.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        robot: Robot,
        use_gripper: bool = True,
        display_cameras: bool = False,
        reset_time_s: float = 0.0,
    ) -> None:
        super().__init__()
        self.robot = robot
        self.display_cameras = display_cameras
        self.use_gripper = use_gripper
        self.reset_time_s = reset_time_s

        if not self.robot.is_connected:
            self.robot.connect()

        # Cache camera names if available
        self._cam_names = list(getattr(self.robot, "cameras", {}).keys())
        self._raw_state: dict[str, float] | None = None

        self._setup_spaces()

    # ------------------------------------------------------------------
    # Observation helpers
    # ------------------------------------------------------------------
    def _get_observation(self) -> dict[str, Any]:
        raw = self.robot.get_observation()

        # Build agent_pos from left arm joints + pose if present
        joint_keys = [f"left_arm_joint_{i}" for i in range(7)]
        pose_keys = [
            "left_arm_x",
            "left_arm_y",
            "left_arm_z",
            "left_arm_qx",
            "left_arm_qy",
            "left_arm_qz",
            "left_arm_qw",
        ]
        agent_vals: list[float] = []
        for k in joint_keys + pose_keys:
            if k in raw:
                agent_vals.append(float(raw[k]))
        if not agent_vals:
            agent = np.zeros(1, dtype=np.float32)
        else:
            agent = np.asarray(agent_vals, dtype=np.float32)

        # Pack images under `pixels` so VanillaObservationProcessor can see them
        pixels: dict[str, np.ndarray] = {}
        for cam in self._cam_names:
            img = raw.get(cam)
            if isinstance(img, np.ndarray):
                pixels[cam] = img

        obs = {"agent_pos": agent, "pixels": pixels, **raw}
        # Cache raw scalar state if needed
        self._raw_state = {k: float(v) for k, v in raw.items() if isinstance(v, (int, float))}
        return obs

    def _setup_spaces(self) -> None:
        current = self._get_observation()

        obs_spaces: dict[str, gym.Space] = {}
        # Image spaces
        if "pixels" in current and isinstance(current["pixels"], dict):
            for cam_name, img in current["pixels"].items():
                if not isinstance(img, np.ndarray):
                    continue
                obs_spaces[f"{OBS_IMAGES}.{cam_name}"] = gym.spaces.Box(
                    low=0,
                    high=255,
                    shape=img.shape,
                    dtype=np.uint8,
                )

        # State vector space
        agent = current.get("agent_pos")
        if isinstance(agent, np.ndarray):
            obs_spaces[OBS_STATE] = gym.spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=agent.shape,
                dtype=np.float32,
            )

        self.observation_space = gym.spaces.Dict(obs_spaces)

        # Action space: 7D pose + 1D gripper for left arm
        act_dim = 8 if self.use_gripper else 7
        low = -np.ones(act_dim, dtype=np.float32)
        high = np.ones(act_dim, dtype=np.float32)
        if self.use_gripper:
            # Restrict gripper to [0, 1]
            low[-1] = 0.0
            high[-1] = 1.0
        self.action_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)

    # ------------------------------------------------------------------
    # Gym API
    # ------------------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        if self.reset_time_s > 0:
            busy_wait(self.reset_time_s)
        obs = self._get_observation()
        return obs, {TeleopEvents.IS_INTERVENTION: False}

    def step(self, action) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        # Convert torch tensor / list to numpy
        if isinstance(action, torch.Tensor):
            act = action.detach().cpu().numpy().astype(np.float32)
        else:
            act = np.asarray(action, dtype=np.float32)

        # Expect [x, y, z, qx, qy, qz, qw, gripper]
        if act.ndim > 1:
            act = act.squeeze(0)
        if act.shape[0] < 7:
            raise ValueError(f"Expected at least 7 dims for Realman action, got shape {act.shape}")

        pose = act[:7]
        grip = float(act[7]) if act.shape[0] >= 8 else 1.0

        # Map to RealmanRobot expected dict keys
        cmd = {
            "action.left_arm_x": float(pose[0]),
            "action.left_arm_y": float(pose[1]),
            "action.left_arm_z": float(pose[2]),
            "action.left_arm_qx": float(pose[3]),
            "action.left_arm_qy": float(pose[4]),
            "action.left_arm_qz": float(pose[5]),
            "action.left_arm_qw": float(pose[6]),
            "action.left_arm_gripper": grip,
        }
        self.robot.send_action(cmd)

        obs = self._get_observation()
        reward = 0.0
        terminated = False
        truncated = False
        info = {TeleopEvents.IS_INTERVENTION: False}

        if self.display_cameras:
            # Rendering left as a future extension; no-op for now.
            pass

        return obs, reward, terminated, truncated, info

    def close(self) -> None:
        if self.robot.is_connected:
            self.robot.disconnect()

    def get_raw_joint_positions(self) -> dict[str, float]:
        # For compatibility with step_env_and_process_transition. Realman does
        # not expose low-level joints here, so return an empty dict.
        return self._raw_state or {}


# ----------------------------------------------------------------------
# Realman-specific processor pipeline
# ----------------------------------------------------------------------


@dataclass
class RealmanInterventionActionProcessorStep:
    """Simplified intervention handler for Realman.

    - When IS_INTERVENTION is True, overrides the action with the
      left-arm pose + gripper coming from the teleop's `get_action()`
      dict (keys: `left_arm_arm_x`, ..., `left_arm_arm_gripper`).
    - Rewards and done flags still follow the standard HIL-SERL
      conventions: success -> reward 1 and optional early termination.
    """

    use_gripper: bool = True
    terminate_on_success: bool = True

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        from lerobot.processor.hil_processor import (
            GRIPPER_KEY,
            TELEOP_ACTION_KEY,
        )

        action = transition.get(TransitionKey.ACTION)
        if not isinstance(action, torch.Tensor):
            raise ValueError(f"Action should be a torch.Tensor, got {type(action)}")

        info = transition.get(TransitionKey.INFO, {})
        complementary_data = transition.get(TransitionKey.COMPLEMENTARY_DATA, {})
        teleop_action = complementary_data.get(TELEOP_ACTION_KEY, {})

        is_intervention = info.get(TeleopEvents.IS_INTERVENTION, False)
        terminate_episode = info.get(TeleopEvents.TERMINATE_EPISODE, False)
        success = info.get(TeleopEvents.SUCCESS, False)
        rerecord_episode = info.get(TeleopEvents.RERECORD_EPISODE, False)

        new_transition = transition.copy()

        # Override with teleop pose if intervening
        if is_intervention and isinstance(teleop_action, dict):
            suffixes = ["x", "y", "z", "qx", "qy", "qz", "qw"]
            vals: list[float] = []
            for s in suffixes:
                key = f"left_arm_arm_{s}"
                vals.append(float(teleop_action.get(key, 0.0)))

            if self.use_gripper:
                grip_key = "left_arm_arm_gripper"
                vals.append(float(teleop_action.get(grip_key, teleop_action.get(GRIPPER_KEY, 1.0))))

            act_tensor = torch.tensor(vals, dtype=action.dtype, device=action.device)
            logging.info("Realman intervention override action=%s", act_tensor.cpu().numpy().tolist())
            new_transition[TransitionKey.ACTION] = act_tensor

        # Termination & reward
        new_transition[TransitionKey.DONE] = bool(terminate_episode) or (
            self.terminate_on_success and success
        )
        new_transition[TransitionKey.REWARD] = float(success)

        # Update info/complementary
        info = dict(new_transition.get(TransitionKey.INFO, {}))
        info[TeleopEvents.IS_INTERVENTION] = is_intervention
        info[TeleopEvents.RERECORD_EPISODE] = rerecord_episode
        info[TeleopEvents.SUCCESS] = success
        new_transition[TransitionKey.INFO] = info

        comp = dict(new_transition.get(TransitionKey.COMPLEMENTARY_DATA, {}))
        comp["teleop_action"] = teleop_action
        new_transition[TransitionKey.COMPLEMENTARY_DATA] = comp

        return new_transition


def make_robot_env_realman(cfg: HILSerlRobotEnvConfig) -> tuple[gym.Env, Teleoperator]:
    """Instantiate RealmanRobot and ros_vr_teleop as a Gym environment."""
    assert cfg.robot is not None, "Robot config must be provided for realman environment"
    assert cfg.teleop is not None, "Teleop config must be provided for realman environment"

    robot = make_robot_from_config(cfg.robot)
    teleop = make_teleoperator_from_config(cfg.teleop)
    teleop.connect()

    use_gripper = cfg.processor.gripper.use_gripper if cfg.processor.gripper is not None else True
    display_cameras = (
        cfg.processor.observation.display_cameras if cfg.processor.observation is not None else False
    )
    reset_time_s = cfg.processor.reset.reset_time_s if cfg.processor.reset is not None else 0.0

    env = RealmanRobotEnv(
        robot=robot,
        use_gripper=use_gripper,
        display_cameras=display_cameras,
        reset_time_s=reset_time_s,
    )

    return env, teleop


def make_processors_realman(
    env: gym.Env,
    teleop_device: Teleoperator,
    cfg: HILSerlRobotEnvConfig,
    device: str = "cpu",
) -> tuple[DataProcessorPipeline[EnvTransition, EnvTransition], DataProcessorPipeline[EnvTransition, EnvTransition]]:
    """Create env/action processor pipelines for Realman.

    - Env pipeline: Vanilla obs -> optional image crop/resize, time limit,
      reward classifier, batch+device.
    - Action pipeline: add teleop action/events + Realman-specific
      intervention override.
    """

    terminate_on_success = (
        cfg.processor.reset.terminate_on_success if cfg.processor.reset is not None else True
    )

    # Environment pipeline
    env_steps: list[Any] = [VanillaObservationProcessorStep()]

    if cfg.processor.image_preprocessing is not None:
        env_steps.append(
            ImageCropResizeProcessorStep(
                crop_params_dict=cfg.processor.image_preprocessing.crop_params_dict,
                resize_size=cfg.processor.image_preprocessing.resize_size,
            )
        )

    if cfg.processor.reset is not None:
        env_steps.append(
            TimeLimitProcessorStep(max_episode_steps=int(cfg.processor.reset.control_time_s * cfg.fps))
        )

    if (
        cfg.processor.reward_classifier is not None
        and cfg.processor.reward_classifier.pretrained_path is not None
    ):
        env_steps.append(
            RewardClassifierProcessorStep(
                pretrained_path=cfg.processor.reward_classifier.pretrained_path,
                device=device,
                success_threshold=cfg.processor.reward_classifier.success_threshold,
                success_reward=cfg.processor.reward_classifier.success_reward,
                terminate_on_success=terminate_on_success,
            )
        )

    env_steps.append(AddBatchDimensionProcessorStep())
    env_steps.append(DeviceProcessorStep(device=device))

    env_pipeline = DataProcessorPipeline(
        steps=env_steps,
        to_transition=identity_transition,
        to_output=identity_transition,
    )

    # Action pipeline
    action_steps: list[Any] = [
        AddTeleopActionAsComplimentaryDataStep(teleop_device=teleop_device),
        AddTeleopEventsAsInfoStep(teleop_device=teleop_device),
        RealmanInterventionActionProcessorStep(
            use_gripper=cfg.processor.gripper.use_gripper if cfg.processor.gripper is not None else True,
            terminate_on_success=terminate_on_success,
        ),
    ]

    action_pipeline = DataProcessorPipeline(
        steps=action_steps,
        to_transition=identity_transition,
        to_output=identity_transition,
    )

    return env_pipeline, action_pipeline


@parser.wrap()
def main(cfg: GymManipulatorConfig) -> None:
    env, teleop = make_robot_env_realman(cfg.env)
    env_proc, act_proc = make_processors_realman(env, teleop, cfg.env, cfg.device)

    print("Environment observation space:", env.observation_space)
    print("Environment action space:", env.action_space)
    print("Environment processor:", env_proc)
    print("Action processor:", act_proc)

    if cfg.mode == "replay":
        # Reuse the generic replay helper
        from lerobot.rl.gym_manipulator import replay_trajectory

        replay_trajectory(env, act_proc, cfg)
        return

    control_loop(env, env_proc, act_proc, teleop, cfg)


if __name__ == "__main__":
    main()
