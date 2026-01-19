#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
list_cameras.py

用途：
- 在 Linux 下枚举 /dev/video* 摄像头节点，尽可能多地收集设备信息：
  - 友好名称（/sys/class/video4linux/*/name）
  - USB 厂商/产品/序列号（从 /sys/bus/usb/devices/* 解析）
  - v4l2 能力、支持的像素格式/分辨率/帧率（若系统安装了 v4l2-ctl）
  - OpenCV 回退：尝试打开并读取一帧，报告实际分辨率与 FPS（可选）
- 结果以人类可读的文本打印；也可用 --json 输出结构化 JSON。

依赖：
- 可选：v4l2-ctl（建议安装）
- 可选：OpenCV（当前环境已有）

示例：
  python Realman/list_cameras.py            # 打印人类可读信息
  python Realman/list_cameras.py --json     # 打印 JSON
  python Realman/list_cameras.py --probe    # 额外尝试用 OpenCV 读取一帧
  python Realman/list_cameras.py --device /dev/video2 /dev/video4
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

try:
    import cv2  # type: ignore
except Exception:
    cv2 = None  # OpenCV 可选


@dataclass
class USBInfo:
    path: Optional[str] = None
    idVendor: Optional[str] = None
    idProduct: Optional[str] = None
    manufacturer: Optional[str] = None
    product: Optional[str] = None
    serial: Optional[str] = None


@dataclass
class V4L2Info:
    driver: Optional[str] = None
    card: Optional[str] = None
    bus_info: Optional[str] = None
    capabilities: List[str] = field(default_factory=list)
    formats_ext_raw: Optional[str] = None
    all_raw: Optional[str] = None


@dataclass
class OpenCVProbe:
    backend: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    fps: Optional[float] = None
    fourcc: Optional[str] = None
    read_ok: Optional[bool] = None
    frame_shape: Optional[List[int]] = None


@dataclass
class CameraNode:
    node: str = ""
    name: Optional[str] = None
    usb: USBInfo = field(default_factory=USBInfo)
    v4l2: V4L2Info = field(default_factory=V4L2Info)
    opencv: Optional[OpenCVProbe] = None


def run_cmd(cmd: str, timeout: float = 5.0) -> tuple[int, str, str]:
    try:
        p = subprocess.run(
            shlex.split(cmd),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
            text=True,
        )
        return p.returncode, p.stdout, p.stderr
    except Exception as e:
        return 1, "", str(e)


def read_text(path: str) -> Optional[str]:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read().strip()
    except Exception:
        return None


def find_usb_root(sys_dev_dir: str) -> Optional[str]:
    """沿着 /sys/class/video4linux/videoX/device 向上寻找包含 idVendor 的 USB 设备目录。"""
    d = os.path.realpath(sys_dev_dir)
    for _ in range(8):
        if os.path.exists(os.path.join(d, "idVendor")):
            return d
        parent = os.path.dirname(d.rstrip("/"))
        if parent == d:
            break
        d = parent
    return None


def read_usb_info(sys_dev_dir: str) -> USBInfo:
    usb = USBInfo()
    root = find_usb_root(sys_dev_dir)
    if not root:
        return usb
    usb.path = root
    usb.idVendor = read_text(os.path.join(root, "idVendor"))
    usb.idProduct = read_text(os.path.join(root, "idProduct"))
    usb.manufacturer = read_text(os.path.join(root, "manufacturer"))
    usb.product = read_text(os.path.join(root, "product"))
    usb.serial = read_text(os.path.join(root, "serial"))
    return usb


def parse_v4l2_all(txt: str) -> V4L2Info:
    info = V4L2Info(all_raw=txt)
    if not txt:
        return info
    m = re.search(r"\bDriver name\s*:\s*(.*)", txt)
    if m:
        info.driver = m.group(1).strip()
    m = re.search(r"\bCard type\s*:\s*(.*)", txt)
    if m:
        info.card = m.group(1).strip()
    m = re.search(r"\bBus info\s*:\s*(.*)", txt)
    if m:
        info.bus_info = m.group(1).strip()
    caps = re.findall(r"\*\s*(\S.*?)\n", txt)
    if caps:
        info.capabilities = [c.strip() for c in caps]
    return info


def fourcc_to_str(code: float | int) -> str:
    try:
        i = int(code)
        return "".join([chr((i >> 8 * k) & 0xFF) for k in range(4)])
    except Exception:
        return ""


def opencv_probe(device: str, fps_hint: Optional[float] = None) -> OpenCVProbe:
    pr = OpenCVProbe()
    if cv2 is None:
        return pr
    cap = cv2.VideoCapture(device)
    try:
        # 尝试 MJPG 与常用分辨率，便于多数 UVC 设备成功出帧
        try:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        except Exception:
            pass
        try:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        except Exception:
            pass
        if fps_hint and fps_hint > 0:
            try:
                cap.set(cv2.CAP_PROP_FPS, fps_hint)
            except Exception:
                pass
        if not cap.isOpened():
            pr.read_ok = False
            return pr
        # 读取一次帧
        t0 = time.time()
        ok, frame = cap.read()
        t1 = time.time()
        pr.read_ok = bool(ok)
        pr.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        pr.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        pr.fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        pr.fourcc = fourcc_to_str(cap.get(cv2.CAP_PROP_FOURCC))
        if ok and frame is not None:
            pr.frame_shape = list(frame.shape)
        # OpenCV Python 无统一方法取 backend 名称，这里留空
    finally:
        cap.release()
    return pr


def collect_for_node(node: str, args) -> CameraNode:
    base = os.path.basename(node)
    sys_dir = f"/sys/class/video4linux/{base}"
    cam = CameraNode(node=node)
    cam.name = read_text(os.path.join(sys_dir, "name"))
    cam.usb = read_usb_info(os.path.join(sys_dir, "device"))

    if shutil.which("v4l2-ctl"):
        rc, out_all, err = run_cmd(f"v4l2-ctl -d {shlex.quote(node)} --all")
        if rc == 0:
            cam.v4l2 = parse_v4l2_all(out_all)
        rc, out_fmt, err = run_cmd(f"v4l2-ctl -d {shlex.quote(node)} --list-formats-ext")
        if rc == 0:
            cam.v4l2.formats_ext_raw = out_fmt

    if args.probe:
        cam.opencv = opencv_probe(node, fps_hint=args.fps_hint)

    return cam


def human_print(cam: CameraNode) -> None:
    print(f"\n=== {cam.node} ===")
    print(f"Name       : {cam.name}")
    if cam.usb.path:
        vid = cam.usb.idVendor or "?"
        pid = cam.usb.idProduct or "?"
        print(f"USB       : {cam.usb.product} (VID:PID={vid}:{pid})")
        if cam.usb.manufacturer or cam.usb.serial:
            print(f"           mfg={cam.usb.manufacturer} serial={cam.usb.serial}")
    if cam.v4l2.driver or cam.v4l2.card:
        print(f"V4L2      : driver={cam.v4l2.driver} card={cam.v4l2.card}")
    if cam.v4l2.bus_info:
        print(f"Bus       : {cam.v4l2.bus_info}")
    if cam.v4l2.capabilities:
        print("Caps      : " + ", ".join(cam.v4l2.capabilities))
    if cam.v4l2.formats_ext_raw:
        # 简要提取像素格式四字符码，例如：[0]: 'GREY' (8-bit Greyscale)
        fmts = re.findall(r"'([A-Z0-9]{4})'", cam.v4l2.formats_ext_raw)
        uniq = sorted(set(fmts))
        print("Formats   : " + ", ".join(uniq))
    if cam.opencv:
        print("OpenCV    : " + ("ok" if cam.opencv.read_ok else "fail"))
        print(f"           size={cam.opencv.width}x{cam.opencv.height} fourcc={cam.opencv.fourcc} fps={cam.opencv.fps}")
        if cam.opencv.frame_shape:
            print(f"           frame_shape={cam.opencv.frame_shape}")


def main():
    ap = argparse.ArgumentParser(description="枚举并展示 Linux 摄像头信息（/dev/video*）")
    ap.add_argument("--device", nargs="*", help="仅探测指定设备，如 /dev/video2 /dev/video4")
    ap.add_argument("--json", action="store_true", help="以 JSON 打印结果")
    ap.add_argument("--probe", action="store_true", help="使用 OpenCV 试读一帧，报告实际分辨率/FPS")
    ap.add_argument("--fps-hint", type=float, default=0.0, help="给 OpenCV 的期望 FPS（可能被驱动忽略）")
    args = ap.parse_args()

    devices = args.device if args.device else sorted(glob.glob("/dev/video[0-9]*"))
    cams: List[CameraNode] = []
    for dev in devices:
        try:
            cams.append(collect_for_node(dev, args))
        except Exception as e:
            print(f"[WARN] Failed to inspect {dev}: {e}", file=sys.stderr)

    if args.json:
        out = []
        for cam in cams:
            d = asdict(cam)
            out.append(d)
        print(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        if not cams:
            print("未发现任何 /dev/video* 设备。")
        for cam in cams:
            human_print(cam)
        if not shutil.which("v4l2-ctl"):
            print("\n提示：未找到 v4l2-ctl，可通过 apt 安装以获取更完整的能力/格式信息： sudo apt-get update && sudo apt-get install v4l-utils")


if __name__ == "__main__":
    main()
