#!/usr/bin/env python3
"""
Keyboard teleop for Realman with stdin fallback for headless environments.

Mappings (stdin mode):
  w/s : forward/back (y)
  a/d : left/right (x)
  r/f : up/down (z)
  o : gripper open
  p : gripper close
  x : exit

Run:
  python keyboard_teleop_realman_fallback.py --arm left_arm --left-ip 192.168.0.18 --port 8080
"""
import argparse
import logging
import numpy as np
import sys
import select
import termios
import tty
import time

import os
# Ensure repository Realman_robot directory is on sys.path so `import Realman.*` works
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
    
from Realman.robot_controller import RobotController, ArmControlMode

logger = logging.getLogger("keyboard_teleop_realman_fallback")
logging.basicConfig(level=logging.INFO)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--arm', choices=['left_arm','right_arm'], default='left_arm')
    p.add_argument('--left-ip', default='192.168.0.18')
    p.add_argument('--right-ip', default='192.168.0.19')
    p.add_argument('--port', type=int, default=8080)
    p.add_argument('--step', type=float, default=0.02)
    p.add_argument('--max-trans', type=float, default=0.05)
    p.add_argument('--max-rot', type=float, default=0.2)
    p.add_argument('--sleep', type=float, default=0.05)
    return p.parse_args()


class StdinReader:
    def __enter__(self):
        self.fd = sys.stdin.fileno()
        self.old_settings = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        return self

    def __exit__(self, exc_type, exc, tb):
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old_settings)

    def get_char_nonblocking(self):
        dr, _, _ = select.select([sys.stdin], [], [], 0)
        if dr:
            return sys.stdin.read(1)
        return None


def clip(delta_pose, max_trans, max_rot):
    d = delta_pose.copy()
    d[0:3] = np.clip(d[0:3], -max_trans, max_trans)
    d[3:6] = np.clip(d[3:6], -max_rot, max_rot)
    return d


def main():
    args = parse_args()
    cfgs = {
        'left_arm': {'ip': args.left_ip, 'port': args.port, 'dof': 7, 'has_gripper': True,
                     'udp': {'cycle_time': 2, 'port': 8008, 'target_ip': '192.168.0.10'},
                     'tool_frame_id': 'gripper', 'gripper_force': 350, 'movej_velocity': 15,
                     'init_pose': {'joint_positions': [0,0,0,0,0,0,0]}},
        'right_arm': {'ip': args.right_ip, 'port': args.port, 'dof': 7, 'has_gripper': True,
                      'udp': {'cycle_time': 2, 'port': 8009, 'target_ip': '192.168.0.10'},
                      'tool_frame_id': 'gripper', 'gripper_force': 350, 'movej_velocity': 15,
                      'init_pose': {'joint_positions': [0,0,0,0,0,0,0]}},
    }
    controller = RobotController(cfgs)
    logger.info('Controller created')
    arm = args.arm

    print('Starting stdin keyboard teleop. Press x to exit.')
    print('w/s forward/back, a/d left/right, r/f up/down, o=open gripper, p=close gripper')

    gripper_state = 1  # 1 = stay
    try:
        with StdinReader() as reader:
            while True:
                ch = reader.get_char_nonblocking()
                dx = dy = dz = 0.0
                if ch is not None:
                    if ch == 'w':
                        dy = -1
                    elif ch == 's':
                        dy = 1
                    elif ch == 'a':
                        dx = 1
                    elif ch == 'd':
                        dx = -1
                    elif ch == 'r':
                        dz = 1
                    elif ch == 'f':
                        dz = -1
                    elif ch == 'o':
                        gripper_state = 2
                    elif ch == 'p':
                        gripper_state = 0
                    elif ch == 'x':
                        logger.info('Exit requested')
                        break
                    # ignore other keys

                # Build delta pose and send if any motion
                if dx or dy or dz or gripper_state != 1:
                    delta = np.zeros(6, dtype=np.float32)
                    delta[0:3] = np.array([dx, dy, dz], dtype=np.float32) * args.step
                    delta = clip(delta, args.max_trans, args.max_rot)
                    # Map gripper_state to gripper_close param:
                    #  - 0 => close (True)
                    #  - 2 => open  (False)
                    #  - 1 => stay  (None -> do not change gripper)
                    if gripper_state == 0:
                        gripper_close = True
                    elif gripper_state == 2:
                        gripper_close = False
                    else:
                        gripper_close = None
                    ok = controller.send_command(arm, ArmControlMode.OSC_CARTESIAN_POSE, delta, gripper_close=gripper_close)
                    logger.info(f"Sent {delta.tolist()} gripper_close={gripper_close} -> {ok}")
                    # reset gripper_state to stay
                    gripper_state = 1

                time.sleep(args.sleep)
    except KeyboardInterrupt:
        logger.info('Interrupted')
    finally:
        try:
            controller.disconnect_all()
        except Exception:
            pass


if __name__ == '__main__':
    main()
