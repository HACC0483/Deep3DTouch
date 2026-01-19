#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简单测试脚本：给定模型推理的 7 维动作向量，驱动指定机械臂运动。

动作格式：
  a[0:6] = Δ[x, y, z, rx, ry, rz]  (位置增量 + 欧拉角增量，或轴角增量请根据你控制模式调整)
  a[6]   = gripper 开闭标志 ( >0 表示闭合, <=0 表示张开 )

当前使用 RobotController.send_command 的 OSC_CARTESIAN_POSE 分支。
注意：你现有的 OSC_CARTESIAN_POSE 实现里假设输入为 6 维 (Δx,Δy,Δz, 轴角向量的3分量)。
这里我们将 a[3:6] 理解为轴角增量，如果你的模型是欧拉角增量需要自行转换。

运行示例：
  python test_send_action.py --arm right_arm --action 0.01 0 0 0 0 0 1
  (将末端向 +x 方向微移 1cm，并夹爪闭合)

流式交互：
  python test_send_action.py --arm right_arm --loop
  然后在终端输入例如： 0.005 0 0 0 0 0 -1 回车

安全限制：
  - 增量在默认情况下做简单裁剪：平移绝对值不超过 0.05 m，旋转轴角每分量不超过 0.2 rad。
  - 可通过 --max-trans 和 --max-rot 调整。
"""

import argparse
import sys
import time
import logging
import numpy as np

# 确保能导入 RobotController
import os
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.append(ROOT)
from Realman.robot_controller import RobotController, ArmControlMode

# 默认双臂配置（与主文件保持一致，仅保留必要项）
DEFAULT_CONFIGS = {
    'left_arm': {
        'ip': '192.168.0.18', 'port': 8080, 'dof': 7, 'has_gripper': True,
        'udp': {'cycle_time': 2, 'port': 8008, 'target_ip': '192.168.0.10'},
        'tool_frame_id': 'gripper', 'gripper_force': 350,
        'movej_velocity': 15,
        'init_pose': {'joint_positions': [15.0, 50.0, 30.0, 90.0, 20.0, 90.0, 90.0]},
    },
    'right_arm': {
        'ip': '192.168.0.19', 'port': 8080, 'dof': 7, 'has_gripper': True,
        'udp': {'cycle_time': 2, 'port': 8009, 'target_ip': '192.168.0.10'},
        'tool_frame_id': 'gripper', 'gripper_force': 350,
        'movej_velocity': 15,
        'init_pose': {'joint_positions': [4.47, -66.00, 96.600, 96.051, 2.66, 90.589, 48.145]},
    }
}

logger = logging.getLogger("TestSendAction")
logging.basicConfig(level=logging.INFO)


def clip_action(delta_pose_axis_angle: np.ndarray, max_trans: float, max_rot: float) -> np.ndarray:
    clipped = delta_pose_axis_angle.copy()
    # 平移裁剪
    clipped[0:3] = np.clip(clipped[0:3], -max_trans, max_trans)
    # 旋转轴角裁剪
    clipped[3:6] = np.clip(clipped[3:6], -max_rot, max_rot)
    return clipped


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', type=str, default='right_arm', choices=['left_arm','right_arm'], help='选择要控制的机械臂')
    ap.add_argument('--action', nargs='*', type=float, help='一次性发送的7维动作')
    ap.add_argument('--loop', action='store_true', help='进入交互式循环读取动作')
    ap.add_argument('--max-trans', type=float, default=0.05, help='单步平移增量绝对值裁剪阈值(米)')
    ap.add_argument('--max-rot', type=float, default=0.2, help='单步旋转轴角分量绝对值裁剪阈值(弧度)')
    ap.add_argument('--sleep', type=float, default=0.2, help='发送后等待时间(秒)')
    ap.add_argument('--init', dest='do_init', action='store_true', help='连接后执行初始化位姿')
    ap.add_argument('--no-init', dest='do_init', action='store_false', help='跳过初始化位姿')
    ap.set_defaults(do_init=True)
    ap.add_argument('--init-timeout', type=float, default=25.0, help='初始化等待超时时间(秒)')
    ap.add_argument('--init-threshold', type=float, default=2.0, help='判断到位的最大关节误差(度)')
    return ap.parse_args()


def ensure_state_ready(controller: RobotController, arm_name: str, timeout: float = 5.0) -> bool:
    start = time.time()
    while time.time() - start < timeout:
        st = controller.get_state(arm_name)
        if st and isinstance(st, dict) and 'joint_positions' in st:
            return True
        time.sleep(0.05)
    return False


def _read_current_joints(controller: RobotController, arm: str) -> np.ndarray | None:
    """优先走底层rm_get_current_arm_state，失败则用回调状态。"""
    try:
        if arm in controller.robot_arms:
            res = controller.robot_arms[arm].rm_get_current_arm_state()
            if isinstance(res, (list, tuple)) and len(res) >= 2 and isinstance(res[1], dict):
                if 'joints' in res[1]:
                    q = np.array(res[1]['joints'], dtype=np.float32)
                elif 'joint' in res[1]:
                    q = np.array(res[1]['joint'], dtype=np.float32)
                else:
                    q = None
                if q is not None and q.size >= 7:
                    return q[:7]
    except Exception:
        pass
    try:
        st = controller.get_state(arm)
        if st and 'joint_positions' in st:
            q = np.asarray(st['joint_positions'], dtype=np.float32)
            if q.size >= 7:
                return q[:7]
    except Exception:
        pass
    return None


def _wait_init_reached(controller: RobotController, arm: str, target_q: np.ndarray, timeout: float, threshold: float) -> tuple[bool, float]:
    start = time.time()
    last_err = float('inf')
    while time.time() - start < timeout:
        cur = _read_current_joints(controller, arm)
        if cur is not None:
            err = float(np.max(np.abs(cur - target_q)))
            last_err = err
            if err <= threshold:
                return True, err
        time.sleep(0.2)
    return False, last_err


def send_single_action(controller: RobotController, arm: str, action: np.ndarray, max_trans: float, max_rot: float):
    if action.shape != (7,):
        raise ValueError(f"动作必须是 7 维，当前 shape={action.shape}")

    delta_pose = action[:6]
    gripper_flag = action[6]

    # 动作裁剪
    delta_pose = clip_action(delta_pose, max_trans, max_rot)

    # gripper_close: >0 认为闭合, <=0 认为张开
    gripper_close = gripper_flag > 0

    # 调用 OSC_CARTESIAN_POSE
    ok = controller.send_command(arm, ArmControlMode.OSC_CARTESIAN_POSE, delta_pose, gripper_close=gripper_close)
    logger.info(f"Send OSC delta={delta_pose.tolist()} gripper_close={gripper_close} result={ok}")


def interactive_loop(controller: RobotController, arm: str, max_trans: float, max_rot: float, sleep_interval: float):
    print("进入交互模式: 每行输入 7 个浮点数 (Δx Δy Δz Δrx Δry Δrz gripper)，Ctrl+C 退出")
    while True:
        try:
            line = input('action> ').strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 7:
                print("需输入 7 个数")
                continue
            arr = np.array([float(p) for p in parts], dtype=np.float32)
            send_single_action(controller, arm, arr, max_trans, max_rot)
            time.sleep(sleep_interval)
        except KeyboardInterrupt:
            print("退出交互模式")
            break
        except Exception as e:
            print(f"输入或发送失败: {e}")


def main():
    args = parse_args()
    controller = RobotController(DEFAULT_CONFIGS)

    if not ensure_state_ready(controller, args.arm, timeout=2.0):
        logger.warning(f"{args.arm} 状态未在超时内就绪，仍继续尝试发送动作 (可能不起作用)。")

    # 初始化到预设位姿（默认启用，可 --no-init 关闭）
    if args.do_init:
        try:
            init_q = DEFAULT_CONFIGS[args.arm].get('init_pose', {}).get('joint_positions')
            init_q = np.asarray(init_q, dtype=np.float32) if init_q is not None else None
            ok = controller.initialize_arm_pose(args.arm)
            logger.info(f"initialize_arm_pose({args.arm}) => {ok}")
            if init_q is not None:
                reached, err = _wait_init_reached(controller, args.arm, init_q, timeout=args.init_timeout, threshold=args.init_threshold)
                logger.info(f"init verify reached={reached} max_err={err:.3f} (threshold={args.init_threshold})")
        except Exception as e:
            logger.warning(f"初始化失败: {e}")

    if args.action:
        # 支持 "--action 0.01 0 0 0 0 0 1"
        arr = np.array(args.action, dtype=np.float32)
        send_single_action(controller, args.arm, arr, args.max_trans, args.max_rot)
        time.sleep(args.sleep)
    elif args.loop:
        interactive_loop(controller, args.arm, args.max_trans, args.max_rot, args.sleep)
    else:
        print("未提供 --action 或 --loop，显示用法示例:")
        print("  python test_send_action.py --arm right_arm --action 0.01 0 0 0 0 0 1")
        print("  python test_send_action.py --arm right_arm --loop")

    controller.disconnect_all()

if __name__ == '__main__':
    main()
