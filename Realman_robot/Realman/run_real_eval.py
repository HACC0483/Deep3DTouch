from __future__ import annotations

"""
run_real_eval.py — 真机闭环评测（实时推理 + 发送动作）

功能概述：
- 读取两路相机（默认 /dev/video2 与 /dev/video4），与 PI05 策略实时推理
- 将策略输出映射为机械臂关节增量（或速度）+ 夹爪开合，并发送到机器人
- 提供 dry-run 模式（仅打印不下发），方便在无机器人或调参阶段使用
- 可选录像与 CSV 日志，便于回放与排错

使用示例：
  python Realman/run_real_eval.py \
    --model-dir model_save/pi05_libero_finetuned \
    --cam1 /dev/video2 --cam2 /dev/video4 \
    --device cuda --fps 15 \
    --robot-ip 192.168.1.10 --robot-port 29999 \
    --action-mode joint_delta --scale-joint 1.0 --scale-gripper 1.0

注意：
- 该脚本包含一个 RobotClient 的占位实现（仅打印）。
  你需要替换为你实际的 Realman SDK 控制接口：
    * 连接/使能/抓取当前关节状态
    * 发送关节位置增量或速度/力矩命令
    * 控制夹爪开合
  替换位置见 RobotClient 类。
"""

import argparse
import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from __future__ import annotations

"""
run_real_eval.py — 真机闭环评测（实时推理 + 发送动作）

功能概述：
- 读取两路相机（默认 /dev/video2 与 /dev/video4），与 PI05 策略实时推理
- 将策略输出映射为机械臂关节增量（或速度）+ 夹爪开合，并发送到机器人
- 提供 dry-run 模式（仅打印不下发），方便在无机器人或调参阶段使用
- 可选录像与 CSV 日志，便于回放与排错

使用示例：
  python Realman/run_real_eval.py \
    --model-dir model_save/pi05_libero_finetuned \
    --cam1 /dev/video2 --cam2 /dev/video4 \
    --device cuda --fps 15 \
    --robot-ip 192.168.1.10 --robot-port 29999 \
    --action-mode joint_delta --scale-joint 1.0 --scale-gripper 1.0

注意：
- 该脚本包含一个 RobotClient 的占位实现（仅打印）。
  你需要替换为你实际的 Realman SDK 控制接口：
    * 连接/使能/抓取当前关节状态
    * 发送关节位置增量或速度/力矩命令
    * 控制夹爪开合
  替换位置见 RobotClient 类。
"""

import argparse
import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05.modeling_pi05 import PI05Policy


# ===============================
# Camera & Image helpers
# ===============================

def _bgr_to_rgb_chw_uint8_resized(img_bgr: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    """BGR(H,W,3) -> RGB(3,H,W) 并按 target_hw=(H,W) 重采样到 uint8。"""
    if img_bgr is None:
        raise ValueError("Empty frame from camera")
    h, w = target_hw
    if (img_bgr.shape[1], img_bgr.shape[0]) != (w, h):
        img_bgr = cv2.resize(img_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_chw = np.transpose(img_rgb, (2, 0, 1))
    return img_chw.astype(np.uint8)


def _configure_camera(cap: cv2.VideoCapture, fps: float) -> None:
    try:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    except Exception:
        pass
    try:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    except Exception:
        pass
    try:
        if fps > 0:
            cap.set(cv2.CAP_PROP_FPS, fps)
    except Exception:
        pass
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass


def _open_camera(dev: str, fps: float) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(dev)
    _configure_camera(cap, fps)
    return cap


# ===============================
# Policy IO helpers
# ===============================

def _get_visual_specs_from_policy(policy) -> Dict[str, Tuple[int, int, int]]:
    """返回 {feature_key: (C,H,W)} 仅包含 VISUAL 类型（或键名里包含 image 的）。"""
    specs: Dict[str, Tuple[int, int, int]] = {}
    cfg = getattr(policy, "config", None)
    feats = None
    if cfg is not None:
        feats = getattr(cfg, "image_features", None)
        if not feats:
            feats = getattr(cfg, "input_features", None)

    def _normalize_shape(shape) -> Tuple[int, int, int]:
        if isinstance(shape, (list, tuple)) and len(shape) == 3:
            a, b, c = int(shape[0]), int(shape[1]), int(shape[2])
            if c == 3 and a != 3:
                return (3, a, b)
            else:
                return (a, b, c)
        return (3, 224, 224)

    if isinstance(feats, dict):
        for k, v in feats.items():
            shape = None
            ftype = None
            if hasattr(v, "shape"):
                shape = getattr(v, "shape")
            if hasattr(v, "type"):
                ftype = getattr(v, "type")
            if shape is None and isinstance(v, dict):
                shape = v.get("shape")
                ftype = v.get("type")
            is_visual = False
            if ftype is not None:
                is_visual = (str(ftype) == "FeatureType.VISUAL") or (str(ftype).upper().endswith("VISUAL"))
            if (not is_visual) and ("image" in k or "visual" in k or "pixels" in k):
                is_visual = True
            if is_visual and shape is not None:
                specs[k] = _normalize_shape(shape)
    return specs


def _choose_camera_targets(visual_specs: Dict[str, Tuple[int, int, int]]) -> Tuple[List[str], List[str]]:
    keys = list(visual_specs.keys())
    lefts = [k for k in keys if "left" in k]
    rights = [k for k in keys if "right" in k]
    if lefts and rights:
        cam_keys = [lefts[0], rights[0]]
    else:
        img1 = next((k for k in keys if k.endswith(".image")), None)
        img2 = next((k for k in keys if k.endswith(".image2")), None)
        if img1 and img2:
            cam_keys = [img1, img2]
        else:
            non_empty = [k for k in keys if "empty" not in k]
            cam_keys = non_empty[:2] if len(non_empty) >= 2 else keys[:2]
    filler_keys = [k for k in keys if k not in cam_keys]
    return cam_keys, filler_keys


def build_batch_dynamic(
    frame1: Optional[np.ndarray],
    frame2: Optional[np.ndarray],
    task: str,
    policy,
    state_dim: int = 8,
) -> Tuple[dict, List[str], List[str]]:
    vis_specs = _get_visual_specs_from_policy(policy)
    if not vis_specs:
        raise RuntimeError("Policy config has no VISUAL input_features; cannot build batch.")
    cam_keys, filler_keys = _choose_camera_targets(vis_specs)

    batch: Dict[str, Any] = {}
    if len(cam_keys) >= 1:
        c1, h1, w1 = vis_specs[cam_keys[0]]
        if frame1 is not None:
            img1 = _bgr_to_rgb_chw_uint8_resized(frame1, (h1, w1))
            batch[cam_keys[0]] = torch.from_numpy(img1)
        else:
            batch[cam_keys[0]] = torch.zeros((c1, h1, w1), dtype=torch.uint8)
    if len(cam_keys) >= 2:
        c2, h2, w2 = vis_specs[cam_keys[1]]
        if frame2 is not None:
            img2 = _bgr_to_rgb_chw_uint8_resized(frame2, (h2, w2))
            batch[cam_keys[1]] = torch.from_numpy(img2)
        else:
            batch[cam_keys[1]] = torch.zeros((c2, h2, w2), dtype=torch.uint8)
    for k in filler_keys:
        c, h, w = vis_specs[k]
        batch[k] = torch.zeros((c, h, w), dtype=torch.uint8)

    batch["observation.state"] = torch.zeros((state_dim,), dtype=torch.float32)
    batch["task"] = task
    return batch, cam_keys, filler_keys


# ===============================
# Robot control (placeholder)
# ===============================

@dataclass
class RobotLimits:
    joint_min: Optional[List[float]] = None
    joint_max: Optional[List[float]] = None
    max_joint_delta: float = 0.05  # rad/step clamp
    max_gripper: float = 1.0       # [-1,1]


class RobotClient:
    """占位的机器人控制客户端。请替换为实际 Realman SDK 接口。"""

    def __init__(self, ip: str, port: int, dry_run: bool = False, limits: RobotLimits | None = None):
        self.ip = ip
        self.port = port
        self.dry_run = dry_run
        self.limits = limits or RobotLimits()
        self._connected = False
        self._enabled = False
        self._q: np.ndarray = np.zeros(6, dtype=np.float32)
        self._grip: float = 0.0

    def connect(self):
        if self.dry_run:
            print(f"[RobotClient] DRY-RUN connect to {self.ip}:{self.port}")
        else:
            # TODO: 这里替换为真实连接代码
            print(f"[RobotClient] connecting to {self.ip}:{self.port} ... (placeholder)")
        self._connected = True

    def enable(self):
        if not self._connected:
            raise RuntimeError("Robot not connected")
        if self.dry_run:
            print("[RobotClient] DRY-RUN enable robot")
        else:
            # TODO: 真实使能
            print("[RobotClient] enable robot (placeholder)")
        self._enabled = True

    def get_state(self) -> Tuple[np.ndarray, float]:
        # 返回 (joint_positions[6], gripper)
        return self._q.copy(), float(self._grip)

    def send_action_joint_delta(self, dq: np.ndarray, grip: float):
        if not self._enabled:
            raise RuntimeError("Robot not enabled")
        dq = np.asarray(dq, dtype=np.float32)
        # 限幅
        dq = np.clip(dq, -self.limits.max_joint_delta, self.limits.max_joint_delta)
        grip = float(np.clip(grip, -self.limits.max_gripper, self.limits.max_gripper))
        if self.dry_run:
            print(f"[RobotClient] DRY send Δq={np.round(dq,4)} grip={grip:.3f}")
        else:
            # TODO: 发送给真实机器人（增量关节）
            pass
        self._q[: min(6, dq.shape[0])] += dq[:6]
        self._grip = grip


def map_policy_action(action_np: np.ndarray, scale_joint: float, scale_gripper: float) -> Tuple[np.ndarray, float]:
    """将策略输出向量映射为 (Δq, grip)。
    假设 action 维度为 7：前 6 维为关节轴角增量（rad），最后 1 维为夹爪开合（-1~1）。
    """
    if action_np.ndim >= 2:
        a = action_np.reshape(-1)
    else:
        a = action_np
    if a.shape[0] < 7:
        raise ValueError(f"policy action dim expected >=7, got {a.shape[0]}")
    dq = a[:6] * float(scale_joint)
    grip = float(a[6]) * float(scale_gripper)
    return dq, grip


# ===============================
# Main
# ===============================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, help="PI05 模型目录（含 config.json/model.safetensors）")
    ap.add_argument("--device", default=("cuda" if torch.cuda.is_available() else "cpu"))
    ap.add_argument("--task", default="Pick and place the cube onto the plate.")
    ap.add_argument("--cam1", default="/dev/video2")
    ap.add_argument("--cam2", default="/dev/video4")
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--single-cam-allow", action="store_true", default=True)
    ap.add_argument("--robot-ip", default="127.0.0.1")
    ap.add_argument("--robot-port", type=int, default=29999)
    ap.add_argument("--dry-run", action="store_true", help="不下发到机器人，仅打印")
    ap.add_argument("--scale-joint", type=float, default=1.0)
    ap.add_argument("--scale-gripper", type=float, default=1.0)
    ap.add_argument("--csv-log", default="")
    ap.add_argument("--record-video", default="", help="保存推理过程视频到此路径（.mp4）")
    ap.add_argument("--offline-tokenizer", action="store_true")
    args = ap.parse_args()

    # 加载策略
    print(f"Loading PI05 policy: {args.model_dir}")
    policy: PI05Policy = PI05Policy.from_pretrained(args.model_dir, strict=False)
    if args.device == "cuda" and not torch.cuda.is_available():
        print("[WARN] cuda not available, fallback to cpu"); args.device = "cpu"
    policy = policy.to(args.device)
    policy.eval()

    # 处理器（tokenizer 离线回退）
    try:
        if args.offline_tokenizer:
            raise RuntimeError("offline tokenizer requested")
        preprocessor, postprocessor = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=args.model_dir)
        tk_backend = "official"
    except Exception as e:
        print("Tokenizer load failed, using dummy:", e)
        class _DummyTokenizer:
            def __call__(self, text, *, max_length=200, **kwargs):
                if isinstance(text, str): texts=[text]
                else: texts=list(text)
                b=len(texts)
                return {"input_ids": torch.zeros((b, max_length), dtype=torch.long),
                        "attention_mask": torch.ones((b, max_length), dtype=torch.long)}
        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=policy.config,
            pretrained_path=args.model_dir,
            preprocessor_overrides={"tokenizer_processor": {"tokenizer": _DummyTokenizer(), "max_length": 200}},
        )
        tk_backend = "dummy"
    print("Tokenizer:", tk_backend)

    # 解析将要使用的视觉键与尺寸
    vis_specs = _get_visual_specs_from_policy(policy)
    cam_keys, filler_keys = _choose_camera_targets(vis_specs)
    def _fmt(k): c,h,w = vis_specs[k]; return f"{k} -> (C,H,W)=({c},{h},{w})"
    print("Visual features:")
    if len(cam_keys) == 0:
        raise RuntimeError("No visual features found in policy.config")
    elif len(cam_keys) == 1:
        print("  Cam-1:", _fmt(cam_keys[0]))
    else:
        print("  Cam-1:", _fmt(cam_keys[0]))
        print("  Cam-2:", _fmt(cam_keys[1]))
    for k in filler_keys:
        print("  FillZero:", _fmt(k))

    # 相机
    cap1 = _open_camera(args.cam1, args.fps)
    cap2 = _open_camera(args.cam2, args.fps)
    if not cap1.isOpened():
        raise RuntimeError(f"Cannot open {args.cam1}")
    if not cap2.isOpened() and not args.single_cam_allow:
        raise RuntimeError(f"Cannot open {args.cam2} and single-cam not allowed")

    # 机器人
    robot = RobotClient(args.robot_ip, args.robot_port, dry_run=args.dry_run)
    robot.connect(); robot.enable()

    # 日志与录像
    csv_writer = None
    csv_f = None
    if args.csv_log:
        log_path = Path(args.csv_log)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        csv_f = open(log_path, "w", newline="")
        csv_writer = csv.writer(csv_f)
        csv_writer.writerow(["t", "a0","a1","a2","a3","a4","a5","grip"])  # 动作记录

    vout = None
    if args.record_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vout = cv2.VideoWriter(args.record_video, fourcc, args.fps, (1280, 480))  # 拼接显示

    print("Start real-time control — Ctrl+C to stop")
    target_interval = 1.0 / max(1e-6, args.fps)
    last_print = 0.0
    try:
        while True:
            t0 = time.time()
            ret1, f1 = cap1.read()
            ret2, f2 = cap2.read()
            if not ret1:
                f1 = None
            if not ret2 and not args.single_cam_allow:
                continue

            batch_in, used_cam_keys, fillers = build_batch_dynamic(f1, f2 if ret2 else None, args.task, policy=policy, state_dim=8)

            with torch.inference_mode():
                proc = preprocessor(batch_in)
                action = policy.select_action(proc)
                action = postprocessor(action)

            act_np = action.detach().cpu().numpy()
            # 取第一步
            if act_np.ndim == 3:
                act_1 = act_np[0, 0]
            elif act_np.ndim == 2:
                act_1 = act_np[0]
            else:
                act_1 = act_np

            dq, grip = map_policy_action(act_1, scale_joint=args.scale_joint, scale_gripper=args.scale_gripper)
            robot.send_action_joint_delta(dq, grip)

            # 打印与日志
            now = time.time()
            if now - last_print > 0.5:
                print("action:", np.round(np.concatenate([dq, [grip]]), 4))
                last_print = now
            if csv_writer is not None:
                csv_writer.writerow([now, *dq.tolist(), grip])

            # 录像：将两路帧横向拼接
            if vout is not None and f1 is not None:
                disp = None
                if f2 is not None:
                    # 统一大小
                    h = min(f1.shape[0], f2.shape[0])
                    w = min(f1.shape[1], f2.shape[1])
                    a1 = cv2.resize(f1, (w, h))
                    a2 = cv2.resize(f2, (w, h))
                    disp = np.hstack([a1, a2])
                else:
                    disp = np.hstack([f1, f1]) if f1 is not None else None
                if disp is not None:
                    vout.write(disp)

            # 控制频率
            spend = time.time() - t0
            sleep = max(0.0, target_interval - spend)
            time.sleep(sleep)

    except KeyboardInterrupt:
        print("Interrupted by user")
    finally:
        cap1.release();
        cap2.release();
        if vout is not None:
            vout.release()
        if csv_f is not None:
            csv_f.close()


if __name__ == "__main__":
    main()
