#!/usr/bin/env python3
"""Smoke test for VRTeleop: publish a TeleOptCmd and check get_action()."""
import time
import threading

try:
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import Pose
    from deeptouch_interface.msg import TeleOptCmd
    use_rclpy = True
except Exception:
    use_rclpy = False

from lerobot.teleoperators.vr.configuration_vr import VRTeleopConfig
from lerobot.teleoperators.vr.teleop_vr import VRTeleop
import os
import numpy as np
from time import time as _time
from scipy.spatial.transform import Rotation as R


def _make_rosbridge_msg():
    # Build a dict matching TeleOptCmd fields as rosbridge expects
    return {
        "is_follow": True,
        "is_calibrate_start_pose": False,
        "is_absolute_pose": False,
        "is_initial_pose": False,
        "hand_pose": {
            "position": {"x": 0.123, "y": -0.456, "z": 0.789},
            "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
        },
        "gripper_cmd": False,
        "record_state": "idle",
        "scale": 1.0,
    }


def main():
    # Use the actual deeptouch topic by default so we see live VR messages
    topic = "/teleoperation/right_cmd"

    # base cfg (holds websocket_url default)
    base_cfg = VRTeleopConfig(topic=topic, qos_reliable=False, node_name="test_vr_teleop_node")
    # create left/right teleop instances
    cfg_left = VRTeleopConfig(topic="/teleoperation/left_cmd", qos_reliable=False, node_name="test_vr_teleop_left", websocket_url=base_cfg.websocket_url)
    cfg_right = VRTeleopConfig(topic="/teleoperation/right_cmd", qos_reliable=False, node_name="test_vr_teleop_right", websocket_url=base_cfg.websocket_url)
    teleop_left = VRTeleop(cfg_left)
    teleop_right = VRTeleop(cfg_right)
    teleop_left.connect()
    teleop_right.connect()

    # thread-safe in-memory log buffer to avoid printing to stdout (which breaks curses)
    from collections import deque
    log_lines = deque(maxlen=200)

    def add_log(s: str):
        try:
            ts = time.strftime("%H:%M:%S", time.localtime())
        except Exception:
            ts = "--:--:--"
        line = f"{ts} {s}"
        log_lines.append(line)
        # optionally mirror logs to a file for external monitoring (useful for dry-runs)
        try:
            log_file = os.environ.get('LEROBOT_VR_LOGFILE', '/tmp/test_vr_teleop.log')
            with open(log_file, 'a', encoding='utf-8') as f:
                f.write(line + '\n')
        except Exception:
            pass

    add_log("Started test_vr_teleop — publishing demo messages and showing realtime table.")

    # We'll both publish demo messages (so local teleop can receive) and show a live table
    stop = False

    def publisher_loop():
        # publish periodically to help demo; if rclpy not available, use websocket publish
        if use_rclpy:
            try:
                if not rclpy.ok():
                    rclpy.init()
            except Exception:
                pass
            pub_node = Node("vr_test_pub")
            pub = pub_node.create_publisher(TeleOptCmd, topic, 10)
            msg = TeleOptCmd()
            msg.is_follow = True
            msg.is_calibrate_start_pose = False
            msg.is_absolute_pose = False
            msg.is_initial_pose = False
            msg.hand_pose = Pose()
            msg.hand_pose.position.x = 0.123
            msg.hand_pose.position.y = -0.456
            msg.hand_pose.position.z = 0.789
            # demo publisher default: do not close gripper unless enabled via env
            msg.gripper_cmd = os.environ.get('LEROBOT_DEMO_GRIPPER', '0') == '1'
            msg.record_state = "idle"
            msg.scale = 1.0
            while not stop:
                pub.publish(msg)
                try:
                    rclpy.spin_once(pub_node, timeout_sec=0.01)
                except Exception:
                    pass
                time.sleep(0.1)
            try:
                pub_node.destroy_node()
            except Exception:
                pass
        else:
            try:
                import websocket, json
            except Exception:
                return
            ws_url = base_cfg.websocket_url
            try:
                sock = websocket.WebSocket()
                sock.connect(ws_url)
            except Exception:
                return
            ros_msg = _make_rosbridge_msg()
            publish = {"op": "publish", "topic": topic, "msg": ros_msg}
            while not stop:
                try:
                    sock.send(json.dumps(publish))
                except Exception:
                    pass
                time.sleep(0.1)
            try:
                sock.close()
            except Exception:
                pass

    pub_thread = threading.Thread(target=publisher_loop, daemon=True)
    pub_thread.start()

    # --- optional real-robot bridge ---------------------------------
    use_realman = os.environ.get("LEROBOT_REALMAN", "0") == "1"
    controller = None
    if use_realman:
        try:
            from lerobot.robots.realman.robot_controller import RobotController, ArmControlMode
            # basic config: arm names can be overridden by env vars
            left_ip = os.environ.get("LEROBOT_LEFT_IP", "192.168.0.18")
            right_ip = os.environ.get("LEROBOT_RIGHT_IP", "192.168.0.19")
            robot_configs = {
                'left_arm': {'ip': left_ip, 'port': 8080, 'has_gripper': True},
                'right_arm': {'ip': right_ip, 'port': 8080, 'has_gripper': True},
            }
            # RobotController and underlying RM API print to stdout during init; suppress those
            try:
                import contextlib
                with open(os.devnull, 'w') as _devnull:
                    with contextlib.redirect_stdout(_devnull), contextlib.redirect_stderr(_devnull):
                        controller = RobotController(robot_configs)
            except Exception:
                # fallback if redirect not available
                controller = RobotController(robot_configs)
            add_log("[test_vr_teleop] Realman controller created (LEROBOT_DRY_RUN controls actual sends)")
        except Exception as e:
            controller = None
            add_log(f"[test_vr_teleop] Could not create RobotController: {e}")

    # shared state for UI (populated by realman_control_loop)
    last_send = {'left': None, 'right': None}
    last_send_status = {'left': False, 'right': False}
    last_send_time = {'left': 0.0, 'right': 0.0}
    # store previous hand pose per side to compute incremental deltas
    prev_hand = {'left': None, 'right': None}

    def realman_control_loop():
        # runs in background, maps VR teleop -> RobotController.send_command
        if controller is None:
            return
        # gripper debounce state per arm
        gr_count = {'left': 0, 'right': 0}
        gr_state = {'left': False, 'right': False}
        gr_on_thresh = int(os.environ.get('LEROBOT_GRIPPER_DEBOUNCE_ON', '2'))
        gr_off_thresh = int(os.environ.get('LEROBOT_GRIPPER_DEBOUNCE_OFF', '2'))
        left_name = os.environ.get('LEROBOT_LEFT_NAME', 'left_arm')
        right_name = os.environ.get('LEROBOT_RIGHT_NAME', 'right_arm')
        rate = 50.0
        period = 1.0 / rate
        publish_demo = os.environ.get('LEROBOT_PUBLISH_DEMO', '0') == '1'
        while True:
            try:
                # right teleop -> right arm
                for teleop, arm_name in ((teleop_right, right_name), (teleop_left, left_name)):
                    last = getattr(teleop, '_last_cmd', None)
                    arm_key = 'right' if teleop is teleop_right else 'left'
                    if last is None:
                        continue
                    # determine follow/absolute
                    try:
                        is_follow = bool(last.is_follow)
                    except Exception:
                        is_follow = bool(last.get('is_follow', False)) if isinstance(last, dict) else False
                    if not is_follow:
                        # reset previous when not following to avoid large jump next time
                        prev_hand[arm_key] = None
                        continue

                    # try to extract scale, position and quaternion
                    try:
                        scale = float(last.scale)
                    except Exception:
                        scale = float(last.get('scale', 1.0)) if isinstance(last, dict) else 1.0

                    # extract pose
                    try:
                        p = last.hand_pose.position
                        o = last.hand_pose.orientation
                        cx, cy, cz = float(p.x), float(p.y), float(p.z)
                        qx, qy, qz, qw = float(o.x), float(o.y), float(o.z), float(o.w)
                    except Exception:
                        try:
                            hp = last.get('hand_pose', {}) if isinstance(last, dict) else {}
                            pos = hp.get('position', {}) if isinstance(hp, dict) else {}
                            ori = hp.get('orientation', {}) if isinstance(hp, dict) else {}
                            cx = float(pos.get('x', 0.0)); cy = float(pos.get('y', 0.0)); cz = float(pos.get('z', 0.0))
                            qx = float(ori.get('x', 0.0)); qy = float(ori.get('y', 0.0)); qz = float(ori.get('z', 0.0)); qw = float(ori.get('w', 1.0))
                        except Exception:
                            continue

                    # raw gripper reading
                    try:
                        gr_raw = bool(last.gripper_cmd)
                    except Exception:
                        gr_raw = bool(last.get('gripper_cmd', False)) if isinstance(last, dict) else False

                    # debounce gripper: require consecutive readings to change state
                    if gr_raw:
                        gr_count[arm_key] = min(gr_count[arm_key] + 1, max(gr_on_thresh, gr_off_thresh) * 2)
                    else:
                        gr_count[arm_key] = max(gr_count[arm_key] - 1, -max(gr_on_thresh, gr_off_thresh) * 2)

                    prev_gr = gr_state[arm_key]
                    if gr_count[arm_key] >= gr_on_thresh:
                        gr_state[arm_key] = True
                    elif gr_count[arm_key] <= -gr_off_thresh:
                        gr_state[arm_key] = False
                    if gr_state[arm_key] != prev_gr:
                        add_log(f"[realman_control_loop] gripper state change for {arm_name}: {prev_gr} -> {gr_state[arm_key]} (raw={gr_raw})")

                    gr = gr_state[arm_key]

                    # absolute or delta decision
                    try:
                        is_abs = bool(last.is_absolute_pose)
                    except Exception:
                        is_abs = bool(last.get('is_absolute_pose', False)) if isinstance(last, dict) else False

                    if is_abs:
                        # send absolute pose [x,y,z,qx,qy,qz,qw] with safety check (do not send cumulative sums)
                        # invert VR Z to robot Z if user prefers opposite vertical direction
                        target_pos = np.array([cx * scale, cy * scale, -cz * scale], dtype=np.float32)
                        state = controller.get_state(arm_name)
                        ok = False
                        if state is None or state.get('pose_quaternion') is None:
                            add_log(f"[realman_control_loop] no robot state for {arm_name}, skipping absolute send")
                        else:
                            current_pos = np.asarray(state['pose_quaternion'][:3], dtype=np.float32)
                            dist = float(np.linalg.norm(target_pos - current_pos))
                            max_abs = float(os.environ.get('LEROBOT_MAX_ABS_MOVE', '0.2'))
                            if dist > max_abs:
                                add_log(f"[realman_control_loop] ABS target too far ({dist:.3f}m) > {max_abs}m, skipping send")
                            else:
                                pose = np.array([target_pos[0], target_pos[1], target_pos[2], qx, qy, qz, qw], dtype=np.float32)
                                try:
                                    add_log(f"[realman_control_loop] sending ABS to {arm_name}: {pose.tolist()}, gripper={gr}")
                                    ok = controller.send_command(arm_name, ArmControlMode.OSC_CARTESIAN_POSE, pose, gripper_close=gr)
                                    add_log(f"[realman_control_loop] send_command returned: {ok}")
                                except Exception as e:
                                    add_log(f"[realman_control_loop] send_command exception for {arm_name}: {e}")
                                    ok = False
                        last_send[arm_key] = (pose.tolist() if 'pose' in locals() else None)
                        last_send_status[arm_key] = bool(ok)
                        last_send_time[arm_key] = _time()
                    else:
                        # delta mode: compute incremental delta between successive TeleOptCmd.hand_pose values
                        # invert VR Z to match robot coordinate convention (user-observed inverted Z)
                        cur_pos = np.array([cx, cy, -cz], dtype=np.float32) * scale
                        cur_quat = np.array([qx, qy, qz, qw], dtype=np.float64)
                        prev = prev_hand.get(arm_key)
                        if prev is None:
                            trans_delta = np.zeros(3, dtype=np.float32)
                            rot_delta = np.zeros(3, dtype=np.float32)
                        else:
                            trans_delta = (cur_pos - prev['pos']).astype(np.float32)
                            # compute relative rotation: q_rel = q_prev^{-1} * q_cur
                            try:
                                prev_rot = R.from_quat(prev['quat'])
                                cur_rot = R.from_quat(cur_quat)
                                qrel = prev_rot.inv() * cur_rot
                                rot_delta = qrel.as_rotvec().astype(np.float32)
                            except Exception:
                                rot_delta = np.zeros(3, dtype=np.float32)

                        # save current as previous for next loop
                        prev_hand[arm_key] = {'pos': cur_pos.copy(), 'quat': cur_quat.copy()}

                        # clamp translation and rotation deltas
                        max_delta = float(os.environ.get('LEROBOT_MAX_DELTA', '0.05'))
                        max_rot = float(os.environ.get('LEROBOT_MAX_ROT', '0.2'))
                        # detect and ignore large spikes (tracking jumps) before clipping
                        spike_factor = float(os.environ.get('LEROBOT_SPIKE_FACTOR', '5.0'))
                        trans_norm = float(np.linalg.norm(trans_delta))
                        rot_norm = float(np.linalg.norm(rot_delta))
                        if trans_norm > (max_delta * spike_factor) or rot_norm > (max_rot * spike_factor):
                            add_log(f"[realman_control_loop] spike detected for {arm_name}: trans_norm={trans_norm:.4f}, rot_norm={rot_norm:.4f} -> ignoring and resetting prev")
                            # reset previous to avoid cumulative jump
                            prev_hand[arm_key] = {'pos': cur_pos.copy(), 'quat': cur_quat.copy()}
                            trans_delta = np.zeros(3, dtype=np.float32)
                            rot_delta = np.zeros(3, dtype=np.float32)
                        else:
                            trans_delta = np.clip(trans_delta, -max_delta, max_delta)
                            rot_delta = np.clip(rot_delta, -max_rot, max_rot)

                        delta = np.concatenate([trans_delta, rot_delta], axis=0).astype(np.float32)
                        try:
                            add_log(f"[realman_control_loop] sending DELTA to {arm_name}: {delta.tolist()}, gripper={gr}")
                            ok = controller.send_command(arm_name, ArmControlMode.OSC_CARTESIAN_POSE, delta, gripper_close=gr)
                            add_log(f"[realman_control_loop] send_command returned: {ok}")
                        except Exception as e:
                            add_log(f"[realman_control_loop] send_command exception for {arm_name}: {e}")
                            ok = False
                        last_send[arm_key] = delta.tolist()
                        last_send_status[arm_key] = bool(ok)
                        last_send_time[arm_key] = _time()

                    # optional demo publisher to override teleop messages (for debugging)
                    if publish_demo and teleop is teleop_right:
                        # publish a tiny delta periodically to check chain
                        try:
                            demo_delta = np.array([0.005, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
                            controller.send_command(arm_name, ArmControlMode.OSC_CARTESIAN_POSE, demo_delta, gripper_close=False)
                        except Exception:
                            pass

                time.sleep(period)
            except Exception:
                time.sleep(period)

    if controller is not None:
        t = threading.Thread(target=realman_control_loop, daemon=True)
        t.start()
    # --- end real-robot bridge -------------------------------------

    # Terminal UI using curses
    import curses

    def cmd_to_dict(cmd):
        if cmd is None:
            return {}
        # rclpy message
        try:
            d = {}
            d["is_follow"] = bool(cmd.is_follow)
            d["is_calibrate_start_pose"] = bool(cmd.is_calibrate_start_pose)
            d["is_absolute_pose"] = bool(cmd.is_absolute_pose)
            d["is_initial_pose"] = bool(cmd.is_initial_pose)
            hp = cmd.hand_pose
            d["hand_pose.position.x"] = float(hp.position.x)
            d["hand_pose.position.y"] = float(hp.position.y)
            d["hand_pose.position.z"] = float(hp.position.z)
            d["gripper_cmd"] = bool(cmd.gripper_cmd)
            d["record_state"] = str(getattr(cmd, "record_state", ""))
            d["scale"] = float(getattr(cmd, "scale", 1.0))
            return d
        except Exception:
            # assume dict from rosbridge
            try:
                out = {}
                out["is_follow"] = bool(cmd.get("is_follow", False))
                out["is_calibrate_start_pose"] = bool(cmd.get("is_calibrate_start_pose", False))
                out["is_absolute_pose"] = bool(cmd.get("is_absolute_pose", False))
                out["is_initial_pose"] = bool(cmd.get("is_initial_pose", False))
                hp = cmd.get("hand_pose", {})
                pos = hp.get("position", {}) if isinstance(hp, dict) else {}
                out["hand_pose.position.x"] = float(pos.get("x", 0.0))
                out["hand_pose.position.y"] = float(pos.get("y", 0.0))
                out["hand_pose.position.z"] = float(pos.get("z", 0.0))
                out["gripper_cmd"] = bool(cmd.get("gripper_cmd", False))
                out["record_state"] = str(cmd.get("record_state", ""))
                out["scale"] = float(cmd.get("scale", 1.0))
                return out
            except Exception:
                return {}

    def raw_to_lines(cmd):
        """Convert raw cmd (rclpy msg or dict) to a list of (key, value) strings for display."""
        if cmd is None:
            return ["<no message>"]
        lines = []
        # rclpy message
        try:
            # top-level booleans
            lines.append(f"is_follow: {bool(cmd.is_follow)}")
            lines.append(f"is_calibrate_start_pose: {bool(cmd.is_calibrate_start_pose)}")
            lines.append(f"is_absolute_pose: {bool(cmd.is_absolute_pose)}")
            lines.append(f"is_initial_pose: {bool(cmd.is_initial_pose)}")
            # hand_pose
            hp = cmd.hand_pose
            lines.append("hand_pose.position:")
            lines.append(f"  x: {float(hp.position.x):.6f}")
            lines.append(f"  y: {float(hp.position.y):.6f}")
            lines.append(f"  z: {float(hp.position.z):.6f}")
            lines.append("hand_pose.orientation:")
            lines.append(f"  x: {float(hp.orientation.x):.6f}")
            lines.append(f"  y: {float(hp.orientation.y):.6f}")
            lines.append(f"  z: {float(hp.orientation.z):.6f}")
            lines.append(f"  w: {float(hp.orientation.w):.6f}")
            # other fields
            try:
                lines.append(f"gripper_cmd: {bool(cmd.gripper_cmd)}")
            except Exception:
                pass
            try:
                lines.append(f"record_state: {getattr(cmd, 'record_state', '')}")
            except Exception:
                pass
            try:
                lines.append(f"scale: {float(getattr(cmd, 'scale', 1.0))}")
            except Exception:
                pass
            return lines
        except Exception:
            # dict (rosbridge)
            try:
                c = cmd
                def g(k, default=None):
                    return c.get(k, default)

                lines.append(f"is_follow: {bool(g('is_follow', False))}")
                lines.append(f"is_calibrate_start_pose: {bool(g('is_calibrate_start_pose', False))}")
                lines.append(f"is_absolute_pose: {bool(g('is_absolute_pose', False))}")
                lines.append(f"is_initial_pose: {bool(g('is_initial_pose', False))}")
                hp = g('hand_pose', {})
                pos = hp.get('position', {}) if isinstance(hp, dict) else {}
                ori = hp.get('orientation', {}) if isinstance(hp, dict) else {}
                lines.append("hand_pose.position:")
                lines.append(f"  x: {float(pos.get('x', 0.0)):.6f}")
                lines.append(f"  y: {float(pos.get('y', 0.0)):.6f}")
                lines.append(f"  z: {float(pos.get('z', 0.0)):.6f}")
                lines.append("hand_pose.orientation:")
                lines.append(f"  x: {float(ori.get('x', 0.0)):.6f}")
                lines.append(f"  y: {float(ori.get('y', 0.0)):.6f}")
                lines.append(f"  z: {float(ori.get('z', 0.0)):.6f}")
                lines.append(f"  w: {float(ori.get('w', 1.0)):.6f}")
                lines.append(f"gripper_cmd: {bool(g('gripper_cmd', False))}")
                lines.append(f"record_state: {g('record_state', '')}")
                lines.append(f"scale: {float(g('scale', 1.0))}")
                # hand_touch if present
                ht = g('hand_touch', None)
                if isinstance(ht, dict):
                    lines.append('hand_touch:')
                    for k, v in ht.items():
                        lines.append(f"  {k}: {v}")
                return lines
            except Exception:
                return [str(cmd)]

    def draw_loop(stdscr):
        curses.curs_set(0)
        stdscr.nodelay(True)
        # safe addnstr wrapper to avoid curses ERR when writing off-screen
        def safe_addnstr(row, col, text, n):
            try:
                height, width = stdscr.getmaxyx()
                if row < 0 or row >= height or col < 0 or col >= width:
                    return
                maxn = min(int(n), width - col)
                if maxn <= 0:
                    return
                stdscr.addnstr(row, col, str(text)[:maxn], maxn)
            except Exception:
                try:
                    stdscr.addnstr(row, col, str(text), 0)
                except Exception:
                    pass
        while True:
            stdscr.erase()
            height, width = stdscr.getmaxyx()

            # If terminal is narrow, stack sections vertically to avoid overlap
            vertical = width < 100 or height < 24

            mode_l = "ws" if getattr(teleop_left, "_use_ws", False) else "rclpy"
            mode_r = "ws" if getattr(teleop_right, "_use_ws", False) else "rclpy"
            header = f"VRTeleop Realtime Viewer — left | right | actions  [left_mode={mode_l} right_mode={mode_r}]"
            safe_addnstr(0, 0, header, width - 1)

            # connection status
            connected_l = getattr(teleop_left, "_connected", False)
            connected_r = getattr(teleop_right, "_connected", False)
            wsurl = getattr(base_cfg, "websocket_url", "")
            status = f"left_connected: {connected_l}    right_connected: {connected_r}    websocket_url: {wsurl}"
            safe_addnstr(1, 0, status, width - 1)

            left_lines = raw_to_lines(teleop_left._last_cmd)
            right_lines = raw_to_lines(teleop_right._last_cmd)
            action_l = teleop_left.get_action() or {}
            action_r = teleop_right.get_action() or {}

            if vertical:
                # left block
                y = 3
                safe_addnstr(y, 0, "Left raw:", width - 1); y += 1
                for ln in left_lines[: max(1, height // 6)]:
                    if y < height - 2:
                        safe_addnstr(y, 0, ln, width - 1)
                    y += 1

                # right block
                safe_addnstr(y, 0, "Right raw:", width - 1); y += 1
                for ln in right_lines[: max(1, height // 6)]:
                    if y < height - 2:
                        safe_addnstr(y, 0, ln, width - 1)
                    y += 1

                # actions
                safe_addnstr(y, 0, "Actions:", width - 1); y += 1
                if not action_l and not action_r:
                    stdscr.addnstr(y, 0, "<no actions>", width - 1); y += 1
                else:
                    safe_addnstr(y, 0, "L:", width - 1); y += 1
                    for k in sorted(action_l.keys()):
                        if y < height - 2:
                            safe_addnstr(y, 0, f"{k:10}: {action_l[k]}", width - 1)
                        y += 1
                    safe_addnstr(y, 0, "R:", width - 1); y += 1
                    for k in sorted(action_r.keys()):
                        if y < height - 2:
                            safe_addnstr(y, 0, f"{k:10}: {action_r[k]}", width - 1)
                        y += 1

                # real send info
                if y < height - 2:
                    safe_addnstr(y, 0, f"Real send L: {('OK' if last_send_status.get('left') else 'ERR') if last_send.get('left') is not None else '---'} @{last_send_time.get('left', 0.0):.1f}", width - 1)
                y += 1
                if last_send.get('left') is not None:
                    pose = last_send['left']
                    if y < height - 2:
                        safe_addnstr(y, 0, f"L last: {str(pose)[:width-1]}", width - 1)
                    y += 1
                if y < height - 2:
                    safe_addnstr(y, 0, f"Real send R: {('OK' if last_send_status.get('right') else 'ERR') if last_send.get('right') is not None else '---'} @{last_send_time.get('right', 0.0):.1f}", width - 1)
                y += 1
                if last_send.get('right') is not None:
                    pose = last_send['right']
                    if y < height - 2:
                        safe_addnstr(y, 0, f"R last: {str(pose)[:width-1]}", width - 1)
                    y += 1

            else:
                # three columns layout
                col_w = max(width // 3, 20)
                c1 = 0
                c2 = col_w
                c3 = col_w * 2

                safe_addnstr(2, c1, "Left raw:", col_w - 1)
                safe_addnstr(2, c2, "Right raw:", col_w - 1)
                safe_addnstr(2, c3, "Actions:", col_w - 1)

                # left column
                rline = 3
                for ln in left_lines[: height - 6]:
                    if rline < height - 2:
                        safe_addnstr(rline, c1, ln, col_w - 1)
                    rline += 1

                # right column
                rline = 3
                for ln in right_lines[: height - 6]:
                    if rline < height - 2:
                        safe_addnstr(rline, c2, ln, col_w - 1)
                    rline += 1

                # actions in c3
                aline = 3
                safe_addnstr(aline, c3, "L:", col_w - 1); aline += 1
                for k in sorted(action_l.keys()):
                    if aline < height - 2:
                        safe_addnstr(aline, c3, f"{k:10}: {action_l[k]}", col_w - 1)
                    aline += 1
                aline += 1
                safe_addnstr(aline, c3, "R:", col_w - 1); aline += 1
                for k in sorted(action_r.keys()):
                    if aline < height - 2:
                        safe_addnstr(aline, c3, f"{k:10}: {action_r[k]}", col_w - 1)
                    aline += 1

                # real send below actions
                rs_row = min(height - 4, aline + 1)
                if rs_row < height - 2:
                    safe_addnstr(rs_row, c3, f"Real send L: {('OK' if last_send_status.get('left') else 'ERR') if last_send.get('left') is not None else '---'} @{last_send_time.get('left', 0.0):.1f}", col_w - 1)
                if last_send.get('left') is not None and rs_row + 1 < height - 2:
                    safe_addnstr(rs_row + 1, c3, f"L last: {str(last_send['left'])[:col_w - 1]}", col_w - 1)
                if rs_row + 2 < height - 2:
                    safe_addnstr(rs_row + 2, c3, f"Real send R: {('OK' if last_send_status.get('right') else 'ERR') if last_send.get('right') is not None else '---'} @{last_send_time.get('right', 0.0):.1f}", col_w - 1)
                if last_send.get('right') is not None and rs_row + 3 < height - 2:
                    safe_addnstr(rs_row + 3, c3, f"R last: {str(last_send['right'])[:col_w - 1]}", col_w - 1)

            safe_addnstr(height - 1, 0, "Press 'q' to quit.", width - 1)
            # render recent logs in a fixed area above the footer to avoid stdout prints
            try:
                log_h = min(8, max(1, height - 6))
                logs_to_show = list(log_lines)[-log_h:]
                log_start_row = max(1, height - 1 - log_h - 1)
                for i, ln in enumerate(logs_to_show):
                    row = log_start_row + i
                    if row < height - 1:
                        # truncate to width
                        stdscr.addnstr(row, 0, ln[: width - 1], width - 1)
            except Exception:
                pass
            stdscr.refresh()

            try:
                ch = stdscr.getch()
                if ch == ord('q'):
                    break
            except Exception:
                pass

            time.sleep(0.05)

    try:
        curses.wrapper(draw_loop)
    except KeyboardInterrupt:
        pass

    stop = True
    time.sleep(0.1)
    try:
        teleop_left.disconnect()
    except Exception:
        pass
    try:
        teleop_right.disconnect()
    except Exception:
        pass


if __name__ == "__main__":
    main()
