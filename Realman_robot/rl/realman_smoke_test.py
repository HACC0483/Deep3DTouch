#!/usr/bin/env python3
"""
Local smoke-test for HIL-SERL processors with Realman config.

Runs EEReferenceAndDelta -> EEBoundsAndSafety -> GripperVelocityToJoint -> InverseKinematicsEEToJoints
using the example config `realman_env_example.json`. This does NOT connect to hardware.
"""
import json
import os
from pprint import pprint

import numpy as np

from lerobot.model.kinematics import RobotKinematics
from lerobot.robots.so100_follower.robot_kinematic_processor import (
    EEReferenceAndDelta,
    EEBoundsAndSafety,
    GripperVelocityToJoint,
    InverseKinematicsEEToJoints,
)
from lerobot.processor.core import TransitionKey


def load_config(path):
    with open(path, "r") as f:
        return json.load(f)


def build_observation(joint_names, joint_positions):
    obs = {}
    for name, val in zip(joint_names, joint_positions):
        obs[f"{name}.pos"] = float(val)
    # add a gripper pos
    obs["gripper.pos"] = float(0.0)
    return obs


def main():
    root = os.path.abspath(os.path.dirname(__file__))
    cfg_path = os.path.join(root, "realman_env_example.json")
    cfg = load_config(cfg_path)

    ik_cfg = cfg["inverse_kinematics"]
    urdf = ik_cfg["urdf_path"]
    urdf = os.path.abspath(os.path.join(root, "..", urdf)) if not os.path.isabs(urdf) else urdf

    print("Using URDF:", urdf)
    kin = RobotKinematics(urdf_path=urdf, target_frame_name=ik_cfg.get("target_frame_name", "gripper"))

    joint_names = ik_cfg.get("joint_names", [f"joint{i+1}" for i in range(7)])

    # build processors
    step_sizes = cfg.get("processor", {}).get("inverse_kinematics", {}).get(
        "end_effector_step_sizes", {"x": 0.02, "y": 0.02, "z": 0.02}
    )

    ee_ref = EEReferenceAndDelta(kinematics=kin, end_effector_step_sizes=step_sizes, motor_names=joint_names)
    bounds = cfg.get("end_effector_bounds", {"min": [-0.5, -0.5, 0.0], "max": [0.5, 0.5, 1.0]})
    ee_bounds = EEBoundsAndSafety(end_effector_bounds=bounds, max_ee_step_m=cfg.get("safety", {}).get("max_trans_step", 0.05))
    gripper_conv = GripperVelocityToJoint()
    ik_step = InverseKinematicsEEToJoints(kinematics=kin, motor_names=joint_names)

    # create a fake observation based on left_init_joint_positions
    robot_cfg = cfg.get("robot", {})
    left_init = robot_cfg.get("left_init_joint_positions", [0] * len(joint_names))
    obs = build_observation(joint_names, left_init)

    # initial action: enable with a small delta in x
    action = {
        "enabled": True,
        "target_x": 1.0,  # will be scaled by step size
        "target_y": 0.0,
        "target_z": 0.0,
        "target_wx": 0.0,
        "target_wy": 0.0,
        "target_wz": 0.0,
        "gripper_vel": 1.0,
    }

    transition = {
        TransitionKey.OBSERVATION.value: obs,
        TransitionKey.ACTION.value: action,
        TransitionKey.COMPLEMENTARY_DATA.value: {},
    }

    print("=== initial observation ===")
    pprint(obs)
    print("=== initial action ===")
    pprint(action)

    # run EE reference -> bounds -> gripper velocity -> ik
    t1 = ee_ref(transition)
    print('\n=== after EEReferenceAndDelta ===')
    pprint(t1[TransitionKey.ACTION.value])

    t2 = ee_bounds(t1)
    print('\n=== after EEBoundsAndSafety ===')
    pprint(t2[TransitionKey.ACTION.value])

    t3 = gripper_conv(t2)
    print('\n=== after GripperVelocityToJoint ===')
    pprint(t3[TransitionKey.ACTION.value])

    t4 = ik_step(t3)
    print('\n=== after InverseKinematicsEEToJoints (final robot action) ===')
    pprint(t4[TransitionKey.ACTION.value])

    print('\nSmoke test completed — final action ready to be sent to robot (not sent).')


if __name__ == "__main__":
    main()
