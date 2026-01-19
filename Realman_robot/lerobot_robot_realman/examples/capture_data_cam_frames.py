#!/usr/bin/env python3
"""Capture one frame from three video devices and save PNGs for visual inspection.

Usage:
  python capture_data_cam_frames.py --cam1 /dev/video8 --cam2 /dev/video14 --cam3 /dev/video20
"""
import argparse
import os
import cv2
import sys
import time

OUT_DIR = os.path.join(os.getcwd(), "outputs", "captured_images")


def capture_one(path, timeout=5.0):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None, f"unable to open {path}"
    t0 = time.time()
    while True:
        ret, frame = cap.read()
        if ret and frame is not None:
            cap.release()
            return frame, None
        if time.time() - t0 > timeout:
            cap.release()
            return None, f"timeout reading from {path}"
        time.sleep(0.05)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cam1", default="/dev/video8")
    parser.add_argument("--cam2", default="/dev/video14")
    parser.add_argument("--cam3", default="/dev/video20")
    parser.add_argument("--out-dir", default=OUT_DIR)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    cams = [("left", args.cam1), ("right", args.cam2), ("top", args.cam3)]
    saved = []
    for name, dev in cams:
        print(f"Capturing {name} from {dev} ...", flush=True)
        frame, err = capture_one(dev)
        if err:
            print(f"ERROR: {err}", flush=True)
            continue
        # frame is BGR uint8, save as-is
        out_path = os.path.join(args.out_dir, f"{name}.png")
        ok = cv2.imwrite(out_path, frame)
        if not ok:
            print(f"ERROR: failed to write {out_path}", flush=True)
            continue
        saved.append(out_path)
        h, w = frame.shape[:2]
        print(f"Saved {out_path} ({w}x{h})", flush=True)

    if not saved:
        print("No images saved, exit 2", flush=True)
        sys.exit(2)
    print("Done. Files:")
    for p in saved:
        print(p)


if __name__ == '__main__':
    main()
