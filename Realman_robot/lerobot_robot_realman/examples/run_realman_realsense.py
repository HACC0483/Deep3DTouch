#!/usr/bin/env python3
"""
run_realman_realsense.py

部署脚本：使用 RealSense 摄像头读取并保持与数据采集时一致的读取/预处理流程，加载 SmolVLA 模型并进行在线推理。

关键点：
- 使用 pyrealsense2，启用 color 为 `bgr8`（与 `Realman_video/camera_manager.py` 保持一致），并在需要时对 color 做 `cv2.resize`。
- 深度流按 `depth_scale` 转为 float32，单位为米；缩放使用 `INTER_NEAREST`（与采集脚本一致）。
- 将彩色图像以 BGR 格式传入本脚本的转换函数，再转换为模型需要的 CHW、RGB 归一化格式。

用法示例：
  python /workspace/lerobot/lerobot_robot_realman/examples/run_realman_realsense.py \
    --model-dir /path/to/smolvla_model_dir --device cpu

可选参数：
  --model-dir 模型目录（必需）
  --device cpu|cuda
  --cameras 可选，逗号分隔的 RealSense 序列号；默认使用 `Realman_video/recording_config.yaml` 中的所有 realsense camera
  --skip-robot 不连接机器人，仅做推理
  --dump-frames 将每帧保存到 outputs/captured_images
"""

import argparse
import time
from pathlib import Path
import yaml
import numpy as np
import cv2
import torch
from lerobot_robot_realman.lerobot_robot_realman import RealmanRobotConfig
from lerobot.robots import make_robot_from_config

try:
    import pyrealsense2 as rs
except Exception:
    rs = None

from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


def _frame_to_model_chw(img: np.ndarray, in_color: str, target_chw: tuple[int, int, int]) -> np.ndarray:
    C, H, W = target_chw
    if img is None:
        return np.zeros((C, H, W), dtype=np.float32)
    in_h, in_w = int(img.shape[0]), int(img.shape[1])
    if (in_h, in_w) != (H, W):
        interp = cv2.INTER_AREA if (in_h >= H and in_w >= W) else cv2.INTER_LINEAR
        img = cv2.resize(img, (W, H), interpolation=interp)
    # 数据采集保存的是 BGR（camera_manager 使用 bgr8），这里根据 in_color 决定是否需要转RGB
    if in_color == 'BGR':
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        img_rgb = img
    img_chw = np.transpose(img_rgb, (2, 0, 1)).astype(np.float32) / 255.0
    return img_chw


def open_realsense_for_serial(serial: str, cap_width: int, cap_height: int, fps: int = 30):
    if rs is None:
        raise RuntimeError('pyrealsense2 not available')
    cfg = rs.config()
    cfg.enable_device(serial)
    # 与采集脚本保持一致：以 capture 分辨率打开 color/depth
    cfg.enable_stream(rs.stream.color, cap_width, cap_height, rs.format.bgr8, fps)
    cfg.enable_stream(rs.stream.depth, cap_width, cap_height, rs.format.z16, fps)
    pipe = rs.pipeline()
    profile = pipe.start(cfg)
    # align depth to color
    align = rs.align(rs.stream.color)
    # wait a bit to let auto-exposure settle
    for _ in range(30):
        pipe.wait_for_frames()
    return pipe, align


def read_aligned_frames(pipe, align, proc_size: tuple[int, int], depth_scale: float):
    """返回 (color_orig_bgr_uint8, color_proc_bgr_uint8, depth_proc_float32_meters)
    若缺失返回 (None, None, None)
    """
    try:
        frames = pipe.wait_for_frames(timeout_ms=2000)
    except Exception:
        return None, None, None
    aligned = align.process(frames)
    cframe = aligned.get_color_frame()
    dframe = aligned.get_depth_frame()
    color_img = None
    color_proc = None
    depth_img = None
    if cframe:
        arr = np.asanyarray(cframe.get_data())  # BGR because we enabled bgr8
        # keep original capture-size image
        color_img = arr
        # produce processed image according to proc_size
        ph, pw = proc_size
        if (arr.shape[0], arr.shape[1]) != (ph, pw):
            interp = cv2.INTER_AREA if (arr.shape[0] >= ph and arr.shape[1] >= pw) else cv2.INTER_LINEAR
            color_proc = cv2.resize(arr, (pw, ph), interpolation=interp)
        else:
            color_proc = arr
    if dframe:
        darr = np.asanyarray(dframe.get_data())
        # resize depth to processed size using nearest
        ph, pw = proc_size
        if (darr.shape[0], darr.shape[1]) != (ph, pw):
            depth_proc = cv2.resize(darr, (pw, ph), interpolation=cv2.INTER_NEAREST)
        else:
            depth_proc = darr
        depth_img = depth_proc.astype(np.float32) * float(depth_scale)
    return color_img, color_proc, depth_img


def is_valid_frame_with_color(img: np.ndarray, var_thresh: float, in_color: str = 'BGR') -> bool:
    if img is None:
        return False
    try:
        if in_color == 'RGB':
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        else:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return float(gray.var()) >= float(var_thresh)
    except Exception:
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', required=True)
    ap.add_argument('--no-model', action='store_true')
    ap.add_argument('--device', default=('cuda' if torch.cuda.is_available() else 'cpu'))
    ap.add_argument('--arm', choices=['left_arm','right_arm'], default='left_arm', help='目标机械臂')
    ap.add_argument('--action-mode', choices=['osc_delta','joint_delta'], default='osc_delta', help='下发动作模式')
    ap.add_argument('--cameras', default=None, help='逗号分隔的 realSense 序列号，默认使用 recording_config.yaml 中的所有 realsense 相机')
    ap.add_argument('--cam1', default=None, help='等价于 --cameras 中的第1个相机，格式 realsense:<serial> 或直接 <serial>')
    ap.add_argument('--cam2', default=None, help='等价于 --cameras 中的第2个相机')
    ap.add_argument('--cam3', default=None, help='等价于 --cameras 中的第3个相机')
    ap.add_argument('--save-count', type=int, default=0, help='保存指定 step 数量后退出（0 表示无限循环）')
    ap.add_argument('--skip-robot', action='store_true')
    ap.add_argument('--dump-frames', action='store_true')
    ap.add_argument('--dump-batch-images', action='store_true', help='保存构建 batch 时的视觉输入图像到 outputs/captured_images/batch_images')
    ap.add_argument('--batch-dump-every', type=int, default=1, help='当启用 --dump-batch-images 时，每隔 N 次推理保存一次 (默认 1)')
    ap.add_argument('--batch-dump-count', type=int, default=1, help='当启用 --dump-batch-images 时，保存多少次循环后退出（默认 1）')
    ap.add_argument('--warmup', type=int, default=5)
    ap.add_argument('--var-thresh', type=float, default=5.0)
    args = ap.parse_args()

    device = torch.device(args.device)

    # load model or fallback to no-model mode
    if not args.no_model:
        policy = SmolVLAPolicy.from_pretrained(args.model_dir)
        policy.to(device).eval()
        preprocessor, postprocessor = make_pre_post_processors(policy.config, pretrained_path=args.model_dir)
    else:
        policy = None
        preprocessor = lambda x: x
        postprocessor = lambda x: x

    # Robot connect if requested
    robot = None
    if not args.skip_robot:
        try:
            robot_cfg = RealmanRobotConfig(arm=args.arm, cameras={})
            robot = make_robot_from_config(robot_cfg)
            robot.connect()
            print(f"Connected to robot for arm {args.arm}")
        except Exception as e:
            robot = None
            print(f"Warning: failed to connect to robot: {e}")
    vis_specs = {}
    cfg = getattr(policy, 'config', None)
    feats = getattr(cfg, 'input_features', None) if cfg is not None else None
    if isinstance(feats, dict):
        for k, v in feats.items():
            vtype = (v.get('type') if isinstance(v, dict) else getattr(v, 'type', None))
            shape = (v.get('shape') if isinstance(v, dict) else getattr(v, 'shape', None))
            if str(vtype).upper().endswith('VISUAL') and isinstance(shape, (list, tuple)) and len(shape) == 3:
                C, H, W = int(shape[0]), int(shape[1]), int(shape[2])
                vis_specs[k] = (C, H, W)

    # read recording config to obtain camera capture/process sizes and depth scale
    cfg_path = Path.cwd() / 'Realman_video' / 'recording_config.yaml'
    cam_cfgs = {}  # name -> dict with capture and process sizes and depth_scale
    serial_to_name = {}
    if cfg_path.exists():
        rcfg = yaml.safe_load(cfg_path.read_text()) or {}
        for name, c in (rcfg.get('cameras', {}) or {}).items():
            t = str(c.get('type', '')).lower()
            if 'realsense' in t:
                cap_h = int(c.get('height', 480))
                cap_w = int(c.get('width', 640))
                proc_h = int(c.get('process_height', cap_h))
                proc_w = int(c.get('process_width', cap_w))
                depth_scale = float(c.get('depth_scale', 0.001))
                cam_cfgs[name] = {
                    'capture_size': (cap_h, cap_w),
                    'proc_size': (proc_h, proc_w),
                    'depth_scale': depth_scale,
                }
                serial = str(c.get('serial', '')).strip()
                if serial:
                    serial_to_name[serial] = name

        # global target fps (prefer recording.fps, fallback to 30)
        target_fps = 30
        try:
            if 'recording' in rcfg and isinstance(rcfg['recording'], dict):
                target_fps = int(rcfg['recording'].get('fps', target_fps))
        except Exception:
            pass
        frame_interval = 1.0 / float(target_fps) if target_fps > 0 else 1.0 / 30.0

    # build camera list: prefer explicit --cam1/2/3, else --cameras comma list, else from YAML
    serials = []
    def norm_cam_arg(a: str) -> str:
        if a is None:
            return None
        a = a.strip()
        if a.startswith('realsense:'):
            return a.split(':', 1)[1]
        return a

    for ca in (args.cam1, args.cam2, args.cam3):
        s = norm_cam_arg(ca)
        if s:
            serials.append(s)

    if not serials and args.cameras:
        serials = [s.strip() for s in args.cameras.split(',') if s.strip()]

    if not serials:
        serials = list(serial_to_name.keys())

    if not serials:
        raise RuntimeError('No RealSense serials found. 请在 recording_config.yaml 中配置或使用 --cameras 或 --cam1/2/3 指定')

    # open pipelines
    pipes = {}
    aligns = {}
    cam_targets = {}  # serial -> {'capture_size', 'proc_size', 'depth_scale'}
    for s in serials:
        cfg_name = serial_to_name.get(s)
        if cfg_name and cfg_name in cam_cfgs:
            cap_h, cap_w = cam_cfgs[cfg_name]['capture_size']
            proc_h, proc_w = cam_cfgs[cfg_name]['proc_size']
            scale = cam_cfgs[cfg_name]['depth_scale']
        else:
            cap_h, cap_w = (480, 640)
            proc_h, proc_w = (480, 640)
            scale = 0.001
        pipe, align = open_realsense_for_serial(s, cap_width=cap_w, cap_height=cap_h, fps=30)
        pipes[s] = pipe
        aligns[s] = align
        cam_targets[s] = {
            'capture_size': (cap_h, cap_w),
            'proc_size': (proc_h, proc_w),
            'depth_scale': scale,
        }

    # runtime mapping from cam runtime keys to serials (if provided by --cam1/2/3)
    cam_runtime_to_serial = {
        'cam_1': serials[0] if len(serials) >= 1 else None,
        'cam_2': serials[1] if len(serials) >= 2 else None,
        'cam_3': serials[2] if len(serials) >= 3 else None,
    }

    step = 0
    _batch_saved_iters = 0
    # timing stats for fps measurement
    fps_window = []
    fps_log_steps = 30
    # warmup: read some frames to stabilize AE and ensure cameras produce data
    valid = set()
    for i in range(max(1, args.warmup)):
        for s, pipe in pipes.items():
            info = cam_targets[s]
            color_orig, color_proc, depth = read_aligned_frames(pipe, aligns[s], info['proc_size'], info['depth_scale'])
            if color_orig is not None and is_valid_frame_with_color(color_orig, args.var_thresh, in_color='BGR'):
                valid.add(s)
        if valid and len(valid) >= len(pipes):
            break
        time.sleep(0.05)
    print('Warmup done, valid cameras:', sorted(list(valid)))

    try:
        while True:
            # read frames for each camera
            frames = {}
            for s, pipe in pipes.items():
                info = cam_targets[s]
                color_orig, color_proc, depth = read_aligned_frames(pipe, aligns[s], info['proc_size'], info['depth_scale'])
                # color_orig: capture-size BGR uint8; color_proc: processed-size BGR uint8; depth: processed-size float32 meters
                frames[s] = {'color_orig': color_orig, 'color_proc': color_proc, 'depth': depth}

            loop_start = time.time()

            # build model batch
            batch = {'task': 'Place the cylinder into the circle hole in the first row'}
            # assign cams to vis_specs keys using explicit mapping for camera1/2/3
            # and leave empty_camera_* keys as None to match training placeholders
            for i, (key, (C, H, W)) in enumerate(vis_specs.items()):
                cam_serial = None
                if 'camera1' in key:
                    cam_serial = cam_runtime_to_serial.get('cam_1')
                elif 'camera2' in key:
                    cam_serial = cam_runtime_to_serial.get('cam_2')
                elif 'camera3' in key:
                    cam_serial = cam_runtime_to_serial.get('cam_3')
                # if key indicates an empty camera (training included placeholders), keep None
                if 'empty_camera' in key or (cam_serial is None):
                    img_proc = None
                else:
                    img_proc = frames.get(cam_serial, {}).get('color_proc')
                # input in_color is BGR to match data collection
                img_chw = _frame_to_model_chw(img_proc, in_color='RGB', target_chw=(C, H, W))
                batch[key] = torch.from_numpy(img_chw).unsqueeze(0).to(device)
                # optionally save the model input image + the processed raw image for inspection
                try:
                    if getattr(args, 'dump_batch_images', False) and (_batch_saved_iters < int(getattr(args, 'batch_dump_count', 1))) and (step % max(1, int(getattr(args, 'batch_dump_every', 1))) == 0):
                        out_dir = Path.cwd() / 'outputs' / 'captured_images' / 'batch_images'
                        out_dir.mkdir(parents=True, exist_ok=True)
                        ts = int(time.time() * 1000)
                        name_safe = key.replace('.', '_')
                        # save raw processed frame if available (BGR)
                        if img_proc is not None:
                            p_raw = out_dir / f'step{step}_{ts}_{name_safe}_raw.png'
                            try:
                                cv2.imwrite(str(p_raw), img_proc)
                            except Exception:
                                pass
                        # (intentionally do NOT save any additional model-processed visualization)
                except Exception:
                    pass

            # dummy state if skipping robot
            batch['observation.state'] = torch.zeros((1, 8), dtype=torch.float32).to(device)

            # inference
            with torch.inference_mode():
                proc_batch = preprocessor(batch)
                if policy is not None:
                    action = policy.select_action(proc_batch)
                    action = postprocessor(action)
                    a_np = action.detach().float().cpu().numpy().reshape(-1)
                    print(f'[step {step}] action:', a_np.tolist())
                    # send to robot if connected
                    if robot is not None:
                        try:
                            # Ensure length >=7, pad/trim as needed
                            if a_np.shape[0] < 7:
                                pad = np.zeros(7 - a_np.shape[0], dtype=np.float32)
                                a_np = np.concatenate([a_np, pad])
                            a_np = a_np[:7].astype(float)
                            # Send raw action values without clamping (user requested no safety limits)
                            act_dict = {**{f'a{i}': float(a_np[i]) for i in range(6)}, 'grip': float(a_np[6])}
                            robot.send_action(act_dict)
                        except Exception as e:
                            print(f"Warning: failed to send action to robot: {e}")
                else:
                    # no-model mode: print a summary of available inputs
                    keys = [k for k in batch.keys() if k != 'task']
                    print(f'[step {step}] no-model mode, batch keys: {keys}')

            # optional dump: save both original capture-size and processed-size images
            if args.dump_frames:
                od = Path.cwd() / 'outputs' / 'captured_images' / 'realsense'
                od.mkdir(parents=True, exist_ok=True)
                ts = int(time.time() * 1000)
                for s, d in frames.items():
                    if d.get('color_orig') is not None:
                        p_orig = od / f'{s}_orig_step{step}_{ts}.png'
                        cv2.imwrite(str(p_orig), d['color_orig'])
                    if d.get('color_proc') is not None:
                        ph, pw = cam_targets[s]['proc_size']
                        p_proc = od / f'{s}_proc_{ph}x{pw}_step{step}_{ts}.png'
                        cv2.imwrite(str(p_proc), d['color_proc'])

            # measure loop time and enforce target fps
            loop_end = time.time()
            elapsed = loop_end - loop_start
            fps_window.append(elapsed)
            if len(fps_window) > fps_log_steps:
                fps_window.pop(0)

            # print rolling measured fps every fps_log_steps
            if (step + 1) % fps_log_steps == 0:
                avg_elapsed = sum(fps_window) / len(fps_window) if fps_window else 0.0
                measured_fps = 1.0 / avg_elapsed if avg_elapsed > 0 else 0.0
                print(f"[perf] target_fps={target_fps}, measured_fps={measured_fps:.2f} (avg over {len(fps_window)} steps)")

            # sleep to respect target fps
            to_sleep = frame_interval - elapsed
            if to_sleep > 0:
                time.sleep(to_sleep)

            step += 1
            # if save-count provided, exit after saving that many steps
            if args.save_count and step >= args.save_count:
                print(f'save-count {args.save_count} reached, exiting')
                break
            # when dumping batch images, optionally exit after requested number of dumps
            if getattr(args, 'dump_batch_images', False) and (_batch_saved_iters < int(getattr(args, 'batch_dump_count', 1))):
                # increment if we saved images this step
                if (step % max(1, int(getattr(args, 'batch_dump_every', 1)))) == 0:
                    _batch_saved_iters += 1
                    if _batch_saved_iters >= int(getattr(args, 'batch_dump_count', 1)):
                        print(f"[dump-batch-images] reached batch_dump_count ({_batch_saved_iters}), exiting loop")
                        break

    except KeyboardInterrupt:
        print('Interrupted, stopping...')
    finally:
        for pipe in pipes.values():
            try:
                pipe.stop()
            except Exception:
                pass
        if robot is not None:
            try:
                robot.disconnect()
                print('Robot disconnected')
            except Exception:
                pass


if __name__ == '__main__':
    main()
