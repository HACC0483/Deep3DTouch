"""
简化版 run_realman_smolvla：严格按照 `Realman_video/recording_config.yaml` 的配置
从 RealSense 读取帧，按 data-collection 的 `process_width/process_height` 和通道顺序
构建与训练一致的 batch（视觉键与 (C,H,W) 由模型 config 提供），并执行 preprocessor->policy->postprocessor。

目标：确保推理端使用的图像与数采一致（相同 resize、通道顺序与归一化点在 `_frame_to_model_chw`）。

用法示例：
  python -m lerobot_robot_realman.examples.run_realman_smolvla \
    --model-dir /path/to/smolvla_model_dir --cam1 realsense:243722073411 \
    --cam2 realsense:335522070753 --cam3 realsense:913522071103 --skip-robot \
    --dump-batch-images --batch-dump-count 1

注意：默认优先使用 RealSense 封装 `RealSenseCamera`（若存在），否则回退到 pyrealsense2 + pipeline。
"""

import argparse
import time
from pathlib import Path as _Path
import yaml
import numpy as np
import torch
import cv2

try:
    import pyrealsense2 as rs
except Exception:
    rs = None

from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot_robot_realman.lerobot_robot_realman import RealmanRobotConfig
from lerobot.robots import make_robot_from_config
try:
    from lerobot.cameras.realsense.camera_realsense import RealSenseCamera
    from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig
except Exception:
    RealSenseCamera = None
    RealSenseCameraConfig = None


def _extract_visual_specs_from_policy(policy) -> dict:
    specs = {}
    cfg = getattr(policy, "config", None)
    feats = getattr(cfg, "input_features", None) if cfg is not None else None
    if isinstance(feats, dict):
        for k, v in feats.items():
            vtype = (v.get("type") if isinstance(v, dict) else getattr(v, "type", None))
            shape = (v.get("shape") if isinstance(v, dict) else getattr(v, "shape", None))
            if str(vtype).upper().endswith("VISUAL") and isinstance(shape, (list, tuple)) and len(shape) == 3:
                C, H, W = int(shape[0]), int(shape[1]), int(shape[2])
                specs[k] = (C, H, W)
    return specs


def _frame_to_model_chw(img: np.ndarray, in_color: str, target_chw: tuple[int, int, int]) -> np.ndarray:
    C, H, W = target_chw
    if img is None:
        return np.zeros((C, H, W), dtype=np.float32)
    in_h, in_w = int(img.shape[0]), int(img.shape[1])
    if (in_h, in_w) != (H, W):
        interp = cv2.INTER_AREA if (in_h >= H and in_w >= W) else cv2.INTER_LINEAR
        img = cv2.resize(img, (W, H), interpolation=interp)
    if in_color == 'BGR':
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        img_rgb = img
    img_chw = np.transpose(img_rgb, (2, 0, 1)).astype(np.float32) / 255.0
    return img_chw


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


def _build_state_axis_angle(robot, arm: str, obs: dict, state_dim: int = 8) -> np.ndarray:
    # minimal safe implementation: read controller state if possible, else zeros
    s = np.zeros(state_dim, dtype=np.float32)
    try:
        if getattr(robot, "_controller", None) is not None and hasattr(robot._controller, "get_infer_state"):
            sv = robot._controller.get_infer_state(arm)
            if isinstance(sv, np.ndarray) and sv.shape[0] >= state_dim:
                return sv.astype(np.float32)[:state_dim]
    except Exception:
        pass
    return s


def open_realsense_pipeline(serial: str, width: int = 640, height: int = 480, fps: int = 30):
    """Return (type, obj) where type=='rs' and obj is (pipeline, profile)."""
    if rs is None:
        raise RuntimeError('pyrealsense2 not available')
    cfg = rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
    pipe = rs.pipeline()
    profile = pipe.start(cfg)
    return ('rs', pipe)


def read_frame_from_any(cap_obj):
    """Read and return RGB numpy HWC uint8 or None.
    cap_obj can be:
      - ('rs', pipeline)
      - RealSenseCamera wrapper (has read()) -> assume returns RGB HWC
      - cv2.VideoCapture -> returns BGR
    """
    try:
        if isinstance(cap_obj, tuple) and cap_obj[0] == 'rs':
            pipe = cap_obj[1]
            frames = pipe.wait_for_frames(timeout_ms=2000)
            color = frames.get_color_frame()
            if not color:
                return None
            arr = np.asanyarray(color.get_data())
            # pyrealsense2 returns RGB
            return arr
        # RealSenseCamera wrapper
        if RealSenseCamera is not None and isinstance(cap_obj, RealSenseCamera):
            frm = cap_obj.read()
            return frm
        # OpenCV VideoCapture
        if isinstance(cap_obj, cv2.VideoCapture) or hasattr(cap_obj, 'read'):
            res = cap_obj.read()
            if isinstance(res, tuple) and len(res) == 2:
                ok, frm = res
                if not ok or frm is None:
                    return None
                # OpenCV gives BGR
                return cv2.cvtColor(frm, cv2.COLOR_BGR2RGB)
            else:
                # some wrappers may return frame only
                frm = res
                if frm is None:
                    return None
                # assume BGR
                return cv2.cvtColor(frm, cv2.COLOR_BGR2RGB)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', required=True)
    ap.add_argument('--device', default=('cuda' if torch.cuda.is_available() else 'cpu'))
    ap.add_argument('--cam1', required=True, help='realsense:<serial> for left_camera')
    ap.add_argument('--cam2', required=True, help='realsense:<serial> for right_camera')
    ap.add_argument('--cam3', required=False, help='realsense:<serial> for topview_camera')
    ap.add_argument('--no-model', action='store_true')
    ap.add_argument('--skip-robot', action='store_true')
    ap.add_argument('--warmup', type=int, default=10)
    ap.add_argument('--var-thresh', type=float, default=5.0)
    ap.add_argument('--dump-batch-images', action='store_true')
    ap.add_argument('--batch-dump-count', type=int, default=1)
    ap.add_argument('--batch-dump-every', type=int, default=1)
    ap.add_argument('--dump-frames', action='store_true')
    args = ap.parse_args()

    device = torch.device(args.device)

    if not args.no_model:
        policy: SmolVLAPolicy = SmolVLAPolicy.from_pretrained(args.model_dir)
        policy.to(device).eval()
        preprocessor, postprocessor = make_pre_post_processors(policy.config, pretrained_path=args.model_dir)
        vis_specs = _extract_visual_specs_from_policy(policy)
        if not vis_specs:
            raise RuntimeError('模型未声明视觉输入')
    else:
        policy = None
        preprocessor = lambda x: x
        postprocessor = lambda x: x
        vis_specs = {}

    # load recording config
    cfg_path = _Path.cwd() / 'Realman_video' / 'recording_config.yaml'
    cam_proc_sizes = {}
    expected_in_color = {}
    if cfg_path.exists():
        rcfg = yaml.safe_load(cfg_path.read_text()) or {}
        for name, c in (rcfg.get('cameras', {}) or {}).items():
            pw = int(c.get('process_width', c.get('width', c.get('capture_width', 0))))
            ph = int(c.get('process_height', c.get('height', c.get('capture_height', 0))))
            if pw > 0 and ph > 0:
                cam_proc_sizes[name] = (ph, pw)
            expected_in_color[name] = 'RGB' if 'realsense' in str(c.get('type', '')).lower() else 'BGR'

    cam_runtime_to_cfg = {'cam_1': 'left_camera', 'cam_2': 'right_camera', 'cam_3': 'topview_camera'}

    # open devices
    caps = {}
    cap_types = {}
    def open_cap(spec, default_w=640, default_h=480):
        if isinstance(spec, str) and spec.startswith('realsense:'):
            serial = spec.split(':', 1)[1]
            if RealSenseCamera is not None and RealSenseCameraConfig is not None:
                rcfg = RealSenseCameraConfig(serial_number_or_name=serial)
                rcam = RealSenseCamera(rcfg)
                rcam.connect(warmup=False)
                return rcam, 'RGB'
            if rs is not None:
                return open_realsense_pipeline(serial, width=default_w, height=default_h), 'RGB'
        # fallback to OpenCV
        cap = cv2.VideoCapture(spec)
        try:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        except Exception:
            pass
        return cap, 'BGR'

    caps['cam_1'], cap_types['cam_1'] = open_cap(args.cam1)
    caps['cam_2'], cap_types['cam_2'] = open_cap(args.cam2)
    if args.cam3:
        caps['cam_3'], cap_types['cam_3'] = open_cap(args.cam3)

    # warmup
    valid = set()
    for i in range(max(1, args.warmup)):
        for k, c in caps.items():
            frm = read_frame_from_any(c)
            if frm is None:
                continue
            in_color = cap_types.get(k) or expected_in_color.get(cam_runtime_to_cfg.get(k), 'BGR')
            if is_valid_frame_with_color(frm, args.var_thresh, in_color=in_color):
                valid.add(k)
        if valid and len(valid) >= len(caps):
            break
        time.sleep(0.05)
    print('Warmup done, valid cameras:', sorted(list(valid)))

    step = 0
    dumped = 0
    try:
        while True:
            raw = {k: read_frame_from_any(c) for k, c in caps.items()}

            # produce processed frames according to recording config
            proc = {}
            for k, img in raw.items():
                cfg_name = cam_runtime_to_cfg.get(k)
                if img is None:
                    proc[k] = None
                    continue
                if cfg_name and cfg_name in cam_proc_sizes:
                    ph, pw = cam_proc_sizes[cfg_name]
                    if (img.shape[0], img.shape[1]) != (ph, pw):
                        interp = cv2.INTER_AREA if (img.shape[0] >= ph and img.shape[1] >= pw) else cv2.INTER_LINEAR
                        proc[k] = cv2.resize(img, (pw, ph), interpolation=interp)
                    else:
                        proc[k] = img
                else:
                    proc[k] = img

            # build batch
            batch = {'task': 'place'}
            for key, (C, H, W) in vis_specs.items():
                cam_key = 'cam_1' if 'camera1' in key else ('cam_2' if 'camera2' in key else 'cam_3')
                img_frame = proc.get(cam_key)
                in_color = cap_types.get(cam_key) or expected_in_color.get(cam_runtime_to_cfg.get(cam_key), 'BGR')
                img_chw = _frame_to_model_chw(img_frame, in_color=in_color, target_chw=(C, H, W))
                batch[key] = torch.from_numpy(img_chw).unsqueeze(0).to(device)

            # state
            if args.skip_robot:
                state_np = np.zeros(8, dtype=np.float32)
            else:
                robot_cfg = RealmanRobotConfig(arm='left_arm', cameras={})
                robot = make_robot_from_config(robot_cfg)
                robot.connect()
                state_np = _build_state_axis_angle(robot, 'left_arm', {}, state_dim=8)
                robot.disconnect()
            batch['observation.state'] = torch.from_numpy(state_np).unsqueeze(0).to(device)

            # run
            with torch.inference_mode():
                proc_batch = preprocessor(batch)
                if policy is not None:
                    action = policy.select_action(proc_batch)
                    action = postprocessor(action)
                else:
                    action = None

            # dumps
            if args.dump_frames:
                od = _Path.cwd() / 'outputs' / 'captured_images' / 'inference_frames'
                od.mkdir(parents=True, exist_ok=True)
                ts = int(time.time() * 1000)
                for k, img in raw.items():
                    if img is None:
                        continue
                    p = od / f'{k}_step{step}_{ts}.png'
                    save_img = img
                    cv2.imwrite(str(p), cv2.cvtColor(save_img, cv2.COLOR_RGB2BGR))

            if args.dump_batch_images and dumped < args.batch_dump_count and (step % max(1, args.batch_dump_every) == 0):
                od = _Path.cwd() / 'outputs' / 'captured_images' / 'batch_images'
                od.mkdir(parents=True, exist_ok=True)
                ts = int(time.time() * 1000)
                saved = []
                for key in vis_specs.keys():
                    cam_key = 'cam_1' if 'camera1' in key else ('cam_2' if 'camera2' in key else 'cam_3')
                    raw_img = raw.get(cam_key)
                    if raw_img is not None:
                        p_raw = od / f'step{step}_{ts}_{key.replace(".","_")}_raw.png'
                        cv2.imwrite(str(p_raw), cv2.cvtColor(raw_img, cv2.COLOR_RGB2BGR))
                        saved.append(str(p_raw))
                    # model image
                    img_chw = batch[key].cpu().numpy().squeeze(0)
                    try:
                        img_vis = (np.clip(np.transpose(img_chw, (1, 2, 0)), 0.0, 1.0) * 255.0).astype(np.uint8)
                        p_model = od / f'step{step}_{ts}_{key.replace(".","_")}_model.png'
                        cv2.imwrite(str(p_model), cv2.cvtColor(img_vis, cv2.COLOR_RGB2BGR))
                        saved.append(str(p_model))
                    except Exception:
                        pass
                if saved:
                    print(f'[dump-batch-images] saved {len(saved)} images: {saved}')
                    dumped += 1
                    if dumped >= args.batch_dump_count:
                        print('requested batch dumps done, exiting')
                        break

            if action is not None:
                print('[infer] action:', action.detach().cpu().numpy().reshape(-1).tolist())

            step += 1
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        # release resources
        for v in caps.values():
            try:
                if isinstance(v, tuple) and v[0] == 'rs':
                    v[1].stop()
                elif RealSenseCamera is not None and isinstance(v, RealSenseCamera):
                    try:
                        v.disconnect()
                    except Exception:
                        pass
                else:
                    try:
                        v.release()
                    except Exception:
                        pass
            except Exception:
                pass


if __name__ == '__main__':
    main()
"""
示例：使用 RealmanRobot + SmolVLA 策略做在线推理，并下发到真机。

用法：
    python -m lerobot_robot_realman.examples.run_realman_smolvla \
        --model-dir /path/to/smolvla_model_dir \
        --arm left_arm --action-mode osc_delta --device cuda \
        --cam1 /dev/video12 --cam2 /dev/video18 --cam3 /dev/video4
"""

import argparse
import time
import numpy as np
import torch
import cv2
import logging
from scipy.spatial.transform import Rotation as R
import yaml
from pathlib import Path as _Path
# CameraManager not used here; use direct VideoCapture from device paths instead

from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.robots import make_robot_from_config
from lerobot_robot_realman.lerobot_robot_realman import RealmanRobotConfig
from lerobot_robot_realman.lerobot_robot_realman.realman_config import SimpleCameraConfig
try:
    from lerobot.cameras.realsense.camera_realsense import RealSenseCamera
    from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig
    from lerobot.cameras.configs import ColorMode
except Exception:
    RealSenseCamera = None
    RealSenseCameraConfig = None
    ColorMode = None


def _extract_visual_specs_from_policy(policy) -> dict:
    """从 policy.config 读取 VISUAL 输入键与 (C,H,W)。"""
    specs = {}
    cfg = getattr(policy, "config", None)
    feats = getattr(cfg, "input_features", None) if cfg is not None else None
    if isinstance(feats, dict):
        for k, v in feats.items():
            vtype = (v.get("type") if isinstance(v, dict) else getattr(v, "type", None))
            shape = (v.get("shape") if isinstance(v, dict) else getattr(v, "shape", None))
            if str(vtype).upper().endswith("VISUAL") and isinstance(shape, (list, tuple)) and len(shape) == 3:
                C, H, W = int(shape[0]), int(shape[1]), int(shape[2])
                specs[k] = (C, H, W)
    return specs


def _bgr_to_model_chw(img_bgr: np.ndarray, target_chw: tuple[int, int, int]) -> np.ndarray:
    """
    将相机 BGR 帧转换为模型期望的 CHW、float32 且在 [0,1] 范围。
    SmolVLA 内部与 PI05 一样，会将 [0,1] 映射至 [-1,1] 并按配置做等比缩放与填边。
    """
    # Deprecated: use _frame_to_model_chw with explicit input color
    return _frame_to_model_chw(img_bgr, in_color='BGR', target_chw=target_chw)


def _frame_to_model_chw(img: np.ndarray, in_color: str, target_chw: tuple[int, int, int]) -> np.ndarray:
    """
    将相机帧转换为模型期望的 CHW、float32 且在 [0,1] 范围。

    in_color: 'BGR' 或 'RGB'，表示输入图像的通道顺序。
    target_chw: (C,H,W)
    返回: ndarray shape (C,H,W), dtype float32, values in [0,1], 通道顺序为 RGB
    """
    C, H, W = target_chw
    if img is None:
        return np.zeros((C, H, W), dtype=np.float32)
    in_h, in_w = int(img.shape[0]), int(img.shape[1])
    if (in_h, in_w) != (H, W):
        interp = cv2.INTER_AREA if (in_h >= H and in_w >= W) else cv2.INTER_LINEAR
        try:
            img = cv2.resize(img, (W, H), interpolation=interp)
        except Exception:
            pass
    # convert to RGB if needed
    if in_color == 'BGR':
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        img_rgb = img
    img_chw = np.transpose(img_rgb, (2, 0, 1)).astype(np.float32) / 255.0
    return img_chw


def _build_state_axis_angle(robot, arm: str, obs: dict, state_dim: int = 8) -> np.ndarray:
    """构造 8 维 observation.state：
    [x, y, z, rx, ry, rz, g, -g]
    - 位姿 xyz + 轴角 (rotvec) 3，共 6 维，取自当前末端绝对位姿
    - g 为夹爪开合的符号量 {-1, 1}，最后两维互为相反数
    """
    # 优先用控制器提供的便捷接口
    try:
        if getattr(robot, "_controller", None) is not None and hasattr(robot._controller, "get_infer_state"):
            s = robot._controller.get_infer_state(arm)
            if isinstance(s, np.ndarray) and s.shape[0] >= 8:
                return s.astype(np.float32)[:state_dim]
    except Exception:
        pass

    # 兜底：直接读底层欧拉位姿并转 rotvec
    xyz = np.zeros(3, dtype=np.float32)
    rotvec = np.zeros(3, dtype=np.float32)
    g = -1.0
    try:
        if getattr(robot, "_controller", None) is not None and robot._controller is not None:
            state = robot._controller.robot_arms[arm].rm_get_current_arm_state()
            pose_euler = state[1]["pose"]  # [x,y,z, rx,ry,rz]
            xyz = np.asarray(pose_euler[:3], dtype=np.float32)
            Rm = R.from_euler("xyz", pose_euler[3:])
            rotvec = Rm.as_rotvec().astype(np.float32)
            # 夹爪：若可读，按模式映射；否则从 obs 或默认 -1
            try:
                if robot._controller.robot_configs.get(arm, {}).get("has_gripper", False):
                    _, gdict = robot._controller._get_gripper_state(arm)
                    mode = gdict.get("mode", 0)
                    g = 1.0 if mode in [2, 4, 6] else -1.0
            except Exception:
                g = float(obs.get("gripper", -1.0))
    except Exception:
        pass

    s = np.concatenate([xyz, rotvec, np.array([g, -g], dtype=np.float32)])
    if s.shape[0] < state_dim:
        s = np.pad(s, (0, state_dim - s.shape[0]))
    return s.astype(np.float32)[:state_dim]


def is_valid_frame(img: np.ndarray, var_thresh: float) -> bool:
    """使用灰度方差判断帧是否为有效图像（用于过滤启动时的单色占位帧）。

    当方差小于阈值时认为帧无效（例如单色或占位帧）。
    """
    # Deprecated: prefer calling with explicit in_color in new usage sites.
    return is_valid_frame_with_color(img, var_thresh, in_color='BGR')


def is_valid_frame_with_color(img: np.ndarray, var_thresh: float, in_color: str = 'BGR') -> bool:
    """判断帧是否有效，考虑输入通道顺序。
    in_color: 'BGR' or 'RGB'
    """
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


# Initialization helpers removed — the script assumes the robot arms are already initialized
# before running. Any initialization logic is expected to be handled externally.


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--device", default=("cuda" if torch.cuda.is_available() else "cpu"))
    ap.add_argument("--arm", choices=["left_arm", "right_arm"], default="left_arm")
    ap.add_argument("--action-mode", choices=["osc_delta", "joint_delta"], default="osc_delta")
    ap.add_argument("--cam1", default="/dev/video12", help="左手RGB摄像头设备路径 (默认 /dev/video12) -> camera1")
    ap.add_argument("--cam2", default="/dev/video18", help="右手RGB摄像头设备路径 (默认 /dev/video18) -> camera2")
    ap.add_argument("--cam3", default=None, help="第三路RGB摄像头 (top/辅助) -> camera3")
    # NOTE: initialization is performed externally; do not include init CLI options here.
    ap.add_argument("--save-frame", action="store_true", help="Capture one frame from each data camera, save to outputs/captured_images and exit")
    ap.add_argument("--dump-frames", action="store_true", help="持续保存推理循环中使用的每一路相机帧到 outputs/captured_images/inference_frames")
    ap.add_argument("--dump-every", type=int, default=1, help="当启用 --dump-frames 时，每隔 N 次推理保存一次帧 (默认 1)")
    ap.add_argument("--no-model", action="store_true", help="跳过加载模型，仅运行相机读取/保存（用于仅抓帧调试）")
    ap.add_argument("--dump-count", type=int, default=2, help="当使用 --no-model 且启用 --dump-frames 时，保存多少次循环的帧后退出（默认 2）")
    ap.add_argument('--warmup', type=int, default=3, help='暖机尝试次数/丢弃帧数（默认 3）')
    ap.add_argument('--var-thresh', type=float, default=5.0, help='灰度方差阈值判断帧是否有效（默认 5.0）')
    ap.add_argument('--dump-batch-images', action='store_true', help='保存构建 batch 时的视觉输入图像到 outputs/captured_images/batch_images')
    ap.add_argument('--batch-dump-every', type=int, default=1, help='当启用 --dump-batch-images 时，每隔 N 次推理保存一次 (默认 1)')
    ap.add_argument('--batch-dump-count', type=int, default=2, help='当启用 --dump-batch-images 时，保存多少次循环后退出（默认 2）')
    args = ap.parse_args()

    print(f"[cfg] 使用相机: cam1={args.cam1} (camera1), cam2={args.cam2} (camera2), cam3={args.cam3} (camera3)")

    # 1) 加载策略与预处理/后处理（对齐训练目录）
    device = torch.device(args.device)
    if not getattr(args, 'no_model', False):
        policy: SmolVLAPolicy = SmolVLAPolicy.from_pretrained(args.model_dir)
        policy.to(device).eval()
        preprocessor, postprocessor = make_pre_post_processors(policy.config, pretrained_path=args.model_dir)
        try:
            action_norm_mode = policy.config.normalization_mapping.get("ACTION")
            state_norm_mode = policy.config.normalization_mapping.get("STATE")
            print(f"[processor] loaded from {args.model_dir} | ACTION norm={action_norm_mode} STATE norm={state_norm_mode}")
        except Exception as e:
            print(f"[processor] normalization mapping print failed: {e}")
    else:
        # no-model mode: provide simple passthroughs so rest of code can run if needed
        policy = None
        preprocessor = lambda x: x
        postprocessor = lambda x: x

    # 2) 提取视觉输入规范：键与 (C,H,W)
    if policy is None:
        vis_specs = {}
        vis_keys = []
        print("[cfg] no-model mode: skipping visual spec extraction")
    else:
        vis_specs = _extract_visual_specs_from_policy(policy)
        vis_keys = list(vis_specs.keys())
        if not vis_keys:
            raise RuntimeError("策略未声明任何视觉输入键，请检查模型配置 input_features 中的 VISUAL 类型条目。")
        print(f"[cfg] 视觉输入键: {vis_keys} -> {vis_specs}")

    # 3) 实例化机器人（不在此处打开本地摄像头），图像由 Realman_video 的 CameraManager 提供
    cam_cfgs = {}
    robot_cfg = RealmanRobotConfig(
        arm=args.arm,
        cameras=cam_cfgs,
        action_mode=args.action_mode,
    )
    robot = make_robot_from_config(robot_cfg)
    robot.connect()

    # Initialization removed: robot is expected to be pre-initialized before running this script.

    # 使用本机 VideoCapture 代替 CameraManager：
    # 1) 可选地读取 recording_config.yaml 获取 process sizes（用于 resize）
    cam_proc_sizes = {}
    cfg_path = _Path.cwd() / "Realman_video" / "recording_config.yaml"
    if cfg_path.exists():
        try:
            rcfg = yaml.safe_load(cfg_path.read_text()) or {}
            cams_cfg = rcfg.get('cameras', {})
            for cam_name, cam_cfg in cams_cfg.items():
                pw = int(cam_cfg.get('process_width', cam_cfg.get('width', cam_cfg.get('capture_width', 0))))
                ph = int(cam_cfg.get('process_height', cam_cfg.get('height', cam_cfg.get('capture_height', 0))))
                if pw > 0 and ph > 0:
                    cam_proc_sizes[cam_name] = (ph, pw)
            print(f"[cfg] loaded process sizes for cameras: {list(cam_proc_sizes.keys())}")
            # derive expected input color for each camera from recording_config
            expected_in_color: dict[str, str] = {}
            for cam_name, cam_cfg in cams_cfg.items():
                ctype = str(cam_cfg.get('type', '')).lower()
                expected_in_color[cam_name] = 'RGB' if 'realsense' in ctype else 'BGR'
            # mapping from local runtime cam keys to recording_config camera names
            cam_runtime_to_cfg = {
                'cam_1': 'left_camera',
                'cam_2': 'right_camera',
                'cam_3': 'topview_camera',
            }
        except Exception:
            cam_proc_sizes = {}
            expected_in_color = {}
            cam_runtime_to_cfg = {}

    # 打开本机摄像头
    caps = {}
    cap_types: dict[str, str] = {}
    for key, dev in (('cam_1', args.cam1), ('cam_2', args.cam2), ('cam_3', args.cam3)):
        if not dev:
            continue
        # Support RealSense devices via prefix 'realsense:<serial>' or 'rs:<serial>'
        if isinstance(dev, str) and (dev.startswith('realsense:') or dev.startswith('rs:')) and RealSenseCamera is not None:
            serial = dev.split(':', 1)[1]
            try:
                # Respect recording_config.yaml and RealSenseCameraConfig defaults.
                # Do NOT override color_mode here; data-collection controls it.
                rcfg = RealSenseCameraConfig(serial_number_or_name=str(serial))
                rcam = RealSenseCamera(rcfg)
                rcam.connect(warmup=False)
                caps[key] = rcam
                cap_types[key] = 'RGB'
            except Exception as e:
                print(f"Warning: cannot open RealSense {serial} for {key}: {e}")
            continue

        # Fallback: OpenCV VideoCapture device path/index
        cap = cv2.VideoCapture(dev)
        if not cap.isOpened():
            print(f"Warning: cannot open device {dev} for {key}")
            continue
        try:
            # Try to request MJPG to get consistent color format (avoid YUYV / raw formats causing green tint)
            try:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            except Exception:
                pass
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        except Exception:
            pass
        caps[key] = cap
        cap_types[key] = 'BGR'

    # 暖机：尝试多次读取每个设备以等待有效帧（避免首帧为占位色）
    if args.warmup and args.warmup > 0 and len(caps) > 0:
        print(f"Warmup: attempting up to {args.warmup} reads to get valid frames (var_thresh={args.var_thresh})")
        valid_keys = set()
        for attempt in range(args.warmup):
            for key, cap in caps.items():
                try:
                    # unify different cap.read() interfaces: some return (ret, frame), some return frame
                    res = cap.read()
                except Exception:
                    res = None
                frame = None
                ret = False
                if isinstance(res, tuple) and len(res) == 2:
                    ret, frame = res
                elif res is None:
                    ret, frame = False, None
                else:
                    # single-return frame (e.g. some RealSense wrappers)
                    ret, frame = True, res
                if not ret or frame is None:
                    continue
                in_color = cap_types.get(key, 'BGR')
                if is_valid_frame_with_color(frame, args.var_thresh, in_color=in_color):
                    valid_keys.add(key)
            if valid_keys and len(valid_keys) >= len(caps):
                break
            time.sleep(0.05)
        print(f"Warmup done, valid cameras: {sorted(list(valid_keys))}")

    def _read_and_maybe_resize_from_cap(cap, cfg_name=None):
        # Read and return the raw captured frame (no resize here).
        # IMPORTANT: to ensure only one resize is applied, do not resize in this function.
        # All resizing to model-required (H,W) will be performed in `_bgr_to_model_chw`.
        try:
            ret, img = cap.read()
        except Exception:
            return None
        if not ret or img is None:
            return None
        return img

    # helper to produce a 'processed' frame matching data-collection process size
    def _make_proc_frame(raw_img, cfg_name=None):
        if raw_img is None:
            return None
        # if we have a recording_config declared process size for this camera, resize to it
        try:
            if cfg_name and cam_proc_sizes.get(cfg_name):
                ph, pw = cam_proc_sizes[cfg_name]
                in_h, in_w = int(raw_img.shape[0]), int(raw_img.shape[1])
                if (in_h, in_w) != (ph, pw):
                    interp = cv2.INTER_AREA if (in_h >= ph and in_w >= pw) else cv2.INTER_LINEAR
                    return cv2.resize(raw_img, (pw, ph), interpolation=interp)
        except Exception:
            pass
        return raw_img

    # 如果只需要抓帧（不加载模型），执行轻量循环后退出
    if getattr(args, 'no_model', False):
        saved_iters = 0
        step = 0
        try:
            while saved_iters < int(getattr(args, 'dump_count', 2)):
                obs = {}
                # 读取每个打开的 cap
                for k in ('cam_1', 'cam_2', 'cam_3'):
                    cap = caps.get(k)
                    cfg_name = 'left_camera' if k == 'cam_1' else ('right_camera' if k == 'cam_2' else 'topview_camera')
                    if cap:
                        obs[k] = _read_and_maybe_resize_from_cap(cap, cfg_name)
                    else:
                        obs[k] = None

                if getattr(args, 'dump_frames', False) and (step % max(1, int(getattr(args, 'dump_every', 1)))) == 0:
                    out_dir = _Path.cwd() / "outputs" / "captured_images" / "inference_frames"
                    out_dir.mkdir(parents=True, exist_ok=True)
                    ts = int(time.time() * 1000)
                    saved = []
                    key_map = {'cam_1': 'left', 'cam_2': 'right', 'cam_3': 'top'}
                    for k, lab in key_map.items():
                        img = obs.get(k)
                        if img is None:
                            continue
                        p = out_dir / f"{k}_{lab}_step{step}_{ts}.png"
                        try:
                            # If device returns RGB frames (e.g. RealSense), convert to BGR for consistent saving
                            save_img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if cap_types.get(k) == 'RGB' else img
                            cv2.imwrite(str(p), save_img)
                            saved.append(str(p))
                        except Exception as e:
                            print(f"[dump-frames] failed to write {p}: {e}")
                    if saved:
                        print(f"[dump-frames] saved {len(saved)} image(s): {saved}")
                        saved_iters += 1
                step += 1
                time.sleep(0.05)
        except KeyboardInterrupt:
            pass
        finally:
            try:
                for cap in caps.values():
                    cap.release()
            except Exception:
                pass
            robot.disconnect()
            return

    # loop counters for optional batch image dumping
    step = 0
    _batch_saved_iters = 0
    try:
        while True:
            obs = robot.get_observation()
            # 从各个 cap 读取最新帧并 resize（如果配置中声明了 process size）
            # read raw frames and also produce processed frames according to recording_config
            proc_frames = {}
            for k in ('cam_1', 'cam_2', 'cam_3'):
                cap = caps.get(k)
                cfg_name = cam_runtime_to_cfg.get(k, ('left_camera' if k == 'cam_1' else ('right_camera' if k == 'cam_2' else 'topview_camera')))
                if cap:
                    raw = _read_and_maybe_resize_from_cap(cap, cfg_name)
                    obs[k] = raw
                    proc_frames[k] = _make_proc_frame(raw, cfg_name)
                else:
                    obs[k] = None
                    proc_frames[k] = None

            # 如果请求保存首帧，保存后安全退出（只保存一次）
            if args.save_frame:
                out_dir = _Path.cwd() / "outputs" / "captured_images"
                out_dir.mkdir(parents=True, exist_ok=True)
                saved = []
                try:
                    import time as _t
                    ts = int(_t.time())
                    if 'cam_1' in obs and obs['cam_1'] is not None:
                        p = out_dir / f"smolvla_cam1_left_{ts}.png"
                        cv2.imwrite(str(p), obs['cam_1'])
                        saved.append(str(p))
                    if 'cam_2' in obs and obs['cam_2'] is not None:
                        p = out_dir / f"smolvla_cam2_right_{ts}.png"
                        cv2.imwrite(str(p), obs['cam_2'])
                        saved.append(str(p))
                    if 'cam_3' in obs and obs['cam_3'] is not None:
                        p = out_dir / f"smolvla_cam3_top_{ts}.png"
                        cv2.imwrite(str(p), obs['cam_3'])
                        saved.append(str(p))
                except Exception as e:
                    print(f"[save-frame] failed to save images: {e}")
                if saved:
                    print("[save-frame] saved:")
                    for s in saved:
                        print(s)
                else:
                    print("[save-frame] no frames available to save")
                break

            # 5) 构造 batch：视觉与状态
            batch = {"task": "Place the cylinder into the circle hole in the first row."}
            # 显式将 camera1/2/3 绑定到 cam_1/2/3，避免顺序错位
            # build mapping from model visual keys to the processed frames (matching data-collection)
            key_to_frame = {}
            if "observation.images.camera1" in vis_specs and "cam_1" in proc_frames:
                key_to_frame["observation.images.camera1"] = proc_frames["cam_1"]
            if "observation.images.camera2" in vis_specs and "cam_2" in proc_frames:
                key_to_frame["observation.images.camera2"] = proc_frames["cam_2"]
            if "observation.images.camera3" in vis_specs and "cam_3" in proc_frames:
                key_to_frame["observation.images.camera3"] = proc_frames["cam_3"]
            # 其他视觉键（如 empty_camera_*）或缺失用 None 占位
            # 收集用于保存的图像（如果启用 --dump-batch-images）
            imgs_for_save = {}
            for k, (C, H, W) in vis_specs.items():
                img_frame = key_to_frame.get(k)
                # decide which runtime cam this visual key originates from
                cam_key = 'cam_1' if 'camera1' in k else ('cam_2' if 'camera2' in k else ('cam_3' if 'camera3' in k else None))
                cfg_name = cam_runtime_to_cfg.get(cam_key) if 'cam_runtime_to_cfg' in locals() else None
                # prefer actual opened cap type, else fall back to recording_config declared type
                in_color = cap_types.get(cam_key) or (expected_in_color.get(cfg_name) if 'expected_in_color' in locals() else 'BGR')
                img_chw = _frame_to_model_chw(img_frame, in_color=in_color, target_chw=(C, H, W))
                imgs_for_save[k] = (img_frame, img_chw, cam_key)
                batch[k] = torch.from_numpy(img_chw).unsqueeze(0).to(device)

            # 可选：把 batch 中的图像保存为两种形式，便于比对数采时的处理结果
            if getattr(args, 'dump_batch_images', False) and (_batch_saved_iters < int(getattr(args, 'batch_dump_count', 2))) and (step % max(1, int(getattr(args, 'batch_dump_every', 1)))) == 0:
                out_dir = _Path.cwd() / "outputs" / "captured_images" / "batch_images"
                out_dir.mkdir(parents=True, exist_ok=True)
                ts = int(time.time() * 1000)
                saved = []
                for k, (img_bgr, img_chw) in imgs_for_save.items():
                    name_safe = k.replace('.', '_')
                    if img_bgr is not None:
                        p_raw = out_dir / f"step{step}_{ts}_{name_safe}_raw.png"
                        try:
                            # img_bgr may actually be RGB for some devices (RealSense). Convert to BGR for saving.
                            cam_key = None
                            try:
                                # imgs_for_save stores tuple (img_frame, img_chw, cam_key) now
                                cam_key = imgs_for_save[k][2]
                            except Exception:
                                cam_key = None
                            save_img = cv2.cvtColor(img_bgr, cv2.COLOR_RGB2BGR) if cap_types.get(cam_key) == 'RGB' else img_bgr
                            cv2.imwrite(str(p_raw), save_img)
                            saved.append(str(p_raw))
                        except Exception:
                            pass
                    try:
                        # img_chw 是 RGB CHW 浮点 [0,1]，转回 HWC uint8 并保存（使用 BGR 写入）
                        img_vis = (np.clip(np.transpose(img_chw, (1, 2, 0)), 0.0, 1.0) * 255.0).astype(np.uint8)
                        p_model = out_dir / f"step{step}_{ts}_{name_safe}_model.png"
                        cv2.imwrite(str(p_model), cv2.cvtColor(img_vis, cv2.COLOR_RGB2BGR))
                        saved.append(str(p_model))
                    except Exception:
                        pass
                if saved:
                    print(f"[dump-batch-images] saved {len(saved)} image(s): {saved}")
                    _batch_saved_iters += 1
                    # 如果已达到要保存的次数，则退出主循环，安全断开
                    if _batch_saved_iters >= int(getattr(args, 'batch_dump_count', 2)):
                        print(f"[dump-batch-images] reached batch_dump_count ({_batch_saved_iters}), exiting loop")
                        break

            state_np = _build_state_axis_angle(robot, args.arm, obs, state_dim=8)
            batch["observation.state"] = torch.from_numpy(state_np).unsqueeze(0).to(device)

            # 6) 推理
            with torch.inference_mode():
                proc = preprocessor(batch)
                action = policy.select_action(proc)
                action = postprocessor(action)

            # 7) 发送动作
            a_np = action.detach().float().cpu().numpy().reshape(-1)
            if a_np.shape[0] < 7:
                a_np = np.pad(a_np, (0, 7 - a_np.shape[0]))
            a_np = a_np[:7]
            act_dict = {**{f"a{i}": float(a_np[i]) for i in range(6)}, "grip": float(a_np[6])}

            xyzr = state_np[:6]
            gg = state_np[6:]
            print(f"[infer] state(xyz+rotvec,g)={[float(x) for x in xyzr]} + {[float(x) for x in gg]} -> action={a_np.tolist()}")

            robot.send_action(act_dict)
            time.sleep(0.05)
            step += 1
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if 'caps' in locals():
                for cap in caps.values():
                    try:
                        cap.release()
                    except Exception:
                        pass
        except Exception:
            pass
        robot.disconnect()


if __name__ == "__main__":
    main()
