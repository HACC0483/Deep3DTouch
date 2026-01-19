"""
保存相机帧的轻量脚本（使用本机 V4L 设备通过 OpenCV `VideoCapture`）。

用法示例：
    python -m lerobot_robot_realman.examples.save_realman_frames \
        --out-dir outputs/captured_images --count 3 --interval 0.5 --cam1 /dev/video8 --cam2 /dev/video14

脚本会将每路相机的帧保存到 `--out-dir`，文件名示例：
    save_cam1_left_1700000000000.png
"""
import argparse
import time
from pathlib import Path
import cv2
import numpy as np
# 仅使用本机 V4L / OpenCV 捕获；没有依赖 Realman_video.camera_manager


def save_frame_bgr(out_dir: Path, name: str, img_bgr: np.ndarray):
    if img_bgr is None:
        return None
    ts = int(time.time() * 1000)
    p = out_dir / f"save_{name}_{ts}.png"
    try:
        cv2.imwrite(str(p), img_bgr)
        return str(p)
    except Exception:
        return None


def is_valid_frame(img: np.ndarray, var_thresh: float) -> bool:
    """使用灰度方差判断帧是否为有效图像（用于过滤启动时的单色占位帧）。

    当方差小于阈值时认为帧无效（例如全绿/全黑占位）。
    """
    if img is None:
        return False
    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return float(gray.var()) >= float(var_thresh)
    except Exception:
        # 在任何转换错误时保守地认为帧有效，避免阻塞捕获
        return True
 


def run_with_v4l(out_dir: Path, count: int, interval: float, cam1: str, cam2: str, cam3: str):
    caps = []
    names = []
    for dev, name in ((cam1, 'cam1'), (cam2, 'cam2'), (cam3, 'cam3')):
        if dev:
            cap = cv2.VideoCapture(dev)
            if not cap.isOpened():
                print(f"Warning: cannot open device {dev}")
                continue
            caps.append(cap)
            names.append(name)
    saved = []
    try:
        for i in range(count):
            for cap, name in zip(caps, names):
                ret, frame = cap.read()
                if not ret:
                    continue
                s = save_frame_bgr(out_dir, name, frame)
                if s:
                    saved.append(s)
            time.sleep(interval)
    finally:
        for cap in caps:
            try:
                cap.release()
            except Exception:
                pass
    return saved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default='outputs/captured_images')
    ap.add_argument('--count', type=int, default=1, help='捕获帧数量（每路相机）')
    ap.add_argument('--interval', type=float, default=0.1, help='帧间隔秒')
    ap.add_argument('--cam1', default='/dev/video8', help='设备路径，例如 /dev/video8')
    ap.add_argument('--cam2', default='/dev/video14', help='设备路径，例如 /dev/video14')
    ap.add_argument('--cam3', default=None, help='可选第三路设备')
    ap.add_argument('--orig-size', type=str, default='720,1280',
                    help='原始读取尺寸 H,W，格式示例: 720,1280 (默认 720x1280)')
    ap.add_argument('--proc-size', type=str, default='480,640',
                    help='处理/保存前的目标尺寸 H,W，格式示例: 480,640 (默认 480x640)')
    ap.add_argument('--warmup', type=int, default=3, help='暖机尝试次数/丢弃帧数（默认 3）')
    ap.add_argument('--var-thresh', type=float, default=5.0, help='灰度方差阈值判断帧是否有效（默认 5.0）')
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 解析尺寸参数
    try:
        orig_h, orig_w = [int(x) for x in args.orig_size.split(',')]
        proc_h, proc_w = [int(x) for x in args.proc_size.split(',')]
    except Exception:
        raise RuntimeError('Invalid --orig-size or --proc-size format. Use H,W e.g. 720,1280')

    def resize_frame(img: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
        if img is None:
            return None
        h, w = int(img.shape[0]), int(img.shape[1])
        if (h, w) == (target_h, target_w):
            return img
        # downsample use INTER_AREA, upsample use INTER_LINEAR
        interp = cv2.INTER_AREA if (h >= target_h and w >= target_w) else cv2.INTER_LINEAR
        return cv2.resize(img, (target_w, target_h), interpolation=interp)

    saved = []
    # For direct v4l capture: open devices and save original + resized
    caps = []
    names = []
    for dev, name in ((args.cam1, 'cam1'), (args.cam2, 'cam2'), (args.cam3, 'cam3')):
        if dev:
            cap = cv2.VideoCapture(dev)
            if not cap.isOpened():
                print(f"Warning: cannot open device {dev}")
                continue
            # Try to set capture resolution to desired original size (best effort)
            try:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, orig_w)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, orig_h)
            except Exception:
                pass
            caps.append(cap)
            names.append(name)

    saved = []
    try:
        # 对每个打开的设备做暖机读取，尝试直到每个设备返回有效帧或达到尝试次数
        if args.warmup and args.warmup > 0:
            print(f"Warmup (v4l): attempting up to {args.warmup} reads to get valid frames (var_thresh={args.var_thresh})")
            valid_idx = set()
            for attempt in range(args.warmup):
                for idx, (cap, name) in enumerate(zip(caps, names)):
                    try:
                        ret, frame = cap.read()
                    except Exception:
                        ret, frame = False, None
                    if not ret or frame is None:
                        continue
                    if is_valid_frame(frame, args.var_thresh):
                        valid_idx.add(idx)
                if valid_idx and len(valid_idx) >= len(caps):
                    break
                time.sleep(0.05)
            print(f"Warmup done (v4l), valid devices indexes: {sorted(list(valid_idx))}")

        for i in range(args.count):
            ts = int(time.time() * 1000)
            for cap, name in zip(caps, names):
                ret, frame = cap.read()
                if not ret:
                    continue
                if not is_valid_frame(frame, args.var_thresh):
                    print(f"Skipping invalid/warmup frame for {name} (attempt {i+1})")
                    continue
                p_orig = out_dir / f"save_{name}_orig_{ts}.png"
                try:
                    cv2.imwrite(str(p_orig), frame)
                    saved.append(str(p_orig))
                except Exception:
                    pass
                proc = resize_frame(frame, proc_h, proc_w)
                if proc is not None:
                    p_proc = out_dir / f"save_{name}_proc_{proc_h}x{proc_w}_{ts}.png"
                    try:
                        cv2.imwrite(str(p_proc), proc)
                        saved.append(str(p_proc))
                    except Exception:
                        pass
            time.sleep(args.interval)
    finally:
        for cap in caps:
            try:
                cap.release()
            except Exception:
                pass

    if saved:
        print('Saved files:')
        for p in saved:
            print(p)
    else:
        print('No frames saved')


if __name__ == '__main__':
    main()
