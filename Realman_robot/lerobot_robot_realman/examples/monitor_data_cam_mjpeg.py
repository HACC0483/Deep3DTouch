"""
轻量 MJPEG 监控服务（用于查看推理时实际使用的相机帧）

优先使用 `Realman_video.recording_config.yaml` 中的 CameraManager（与数据采集一致），
若不可用则回退到 `RealmanRobot` 的本地 `_cams`（需传入 --cam1/2/3 并连接机器人）。

用法示例：
  PYTHONPATH=$(pwd) python -m lerobot_robot_realman.examples.monitor_data_cam_mjpeg --port 8080 --use-data-cam

"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer
import threading
import io
import cv2
import numpy as np

try:
    import Realman_video.camera_manager as rv_cam_manager
except Exception:
    rv_cam_manager = None

from lerobot_robot_realman.lerobot_robot_realman.realman_config import SimpleCameraConfig
from lerobot_robot_realman.lerobot_robot_realman import RealmanRobotConfig
from lerobot.robots import make_robot_from_config


def _start_data_cam_manager(cfg_path: Path):
    if rv_cam_manager is None:
        return None
    if not cfg_path.exists():
        return None
    try:
        import yaml
        rcfg = yaml.safe_load(cfg_path.read_text()) or {}
        cams = rcfg.get('cameras', {})
        mgr = rv_cam_manager.CameraManager(cams)
        return mgr
    except Exception:
        return None


def _start_video_captures_from_cfg(cfg_path: Path):
    """Fallback: parse recording_config.yaml and open cv2.VideoCapture for video devices."""
    caps = {}
    try:
        import yaml
        rcfg = yaml.safe_load(cfg_path.read_text()) or {}
        cams = rcfg.get('cameras', {})
        for name, c in cams.items():
            path = None
            if isinstance(c, str):
                path = c
            elif isinstance(c, dict):
                for key in ('index_or_path', 'path', 'device', 'dev'):
                    if key in c:
                        path = c[key]
                        break
            if path is None:
                continue
            try:
                cap = cv2.VideoCapture(str(path))
                if cap is not None and cap.isOpened():
                    caps[name] = cap
            except Exception:
                continue
    except Exception:
        return {}
    return caps


class MJPEGHandler(BaseHTTPRequestHandler):
    server_version = "MonitorMJPEG/0.1"

    def do_GET(self):
        if self.path == "/":
            self.send_response(200)
            self.send_header('Content-type', 'text/html')
            self.end_headers()
            html = (
                "<html><head><title>Camera Monitor</title></head><body>"
                "<h3>Camera Monitor</h3>"
                "<div><img src='/cam/left' /></div>"
                "<div><img src='/cam/right' /></div>"
                "<div><img src='/cam/top' /></div>"
                "</body></html>"
            )
            self.wfile.write(html.encode('utf-8'))
            return
        if self.path.startswith('/cam/'):
            camname = self.path.split('/cam/')[-1]
            self.send_response(200)
            self.send_header('Content-type', 'multipart/x-mixed-replace; boundary=--frame')
            self.end_headers()
            try:
                while True:
                    frame = self.server.get_frame_for(camname)
                    if frame is None:
                        time.sleep(0.02)
                        continue
                    # encode JPEG
                    ret, jpeg = cv2.imencode('.jpg', frame)
                    if not ret:
                        time.sleep(0.02)
                        continue
                    # write multipart frame manually (avoid send_header after end_headers)
                    self.wfile.write(b"--frame\r\n")
                    hdr = f"Content-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n\r\n".encode('utf-8')
                    self.wfile.write(hdr)
                    self.wfile.write(jpeg.tobytes())
                    self.wfile.write(b"\r\n")
                    time.sleep(0.05)
            except Exception:
                return
        else:
            self.send_response(404)
            self.end_headers()


class MonitorServer(HTTPServer):
    def __init__(self, server_address, RequestHandlerClass, frame_provider):
        super().__init__(server_address, RequestHandlerClass)
        self._frame_provider = frame_provider

    def get_frame_for(self, camname: str):
        return self._frame_provider(camname)


def make_robot_cam_provider(robot, data_mgr, caps=None):
    # data_mgr preferred: returns dict with 'left_camera','right_camera','topview_camera'
    def provider(camname: str):
        try:
            # 1) data manager
            if data_mgr is not None:
                latest = data_mgr.get_latest_frames()
                if camname == 'left' and 'left_camera' in latest:
                    return latest['left_camera'].get('color')
                if camname == 'right' and 'right_camera' in latest:
                    return latest['right_camera'].get('color')
                if camname == 'top' and 'topview_camera' in latest:
                    return latest['topview_camera'].get('color')
            # 2) hardware VideoCapture fallback from recording_config
            if caps and camname in caps:
                try:
                    cap = caps[camname]
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        return frame
                except Exception:
                    pass
            # 3) fallback to robot cams names cam_1/2/3
            if robot is not None:
                obs = robot.get_observation()
                if camname == 'left' and 'cam_1' in obs:
                    return obs['cam_1']
                if camname == 'right' and 'cam_2' in obs:
                    return obs['cam_2']
                if camname == 'top' and 'cam_3' in obs:
                    return obs['cam_3']
        except Exception:
            return None
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8080)
    ap.add_argument('--use-data-cam', action='store_true')
    ap.add_argument('--cam1', default=None)
    ap.add_argument('--cam2', default=None)
    ap.add_argument('--cam3', default=None)
    args = ap.parse_args()

    robot = None
    data_mgr = None
    caps = {}
    cfg_path = Path.cwd() / 'Realman_video' / 'recording_config.yaml'
    if args.use_data_cam:
        data_mgr = _start_data_cam_manager(cfg_path)
        if data_mgr is None:
            print('[warn] failed to start data CameraManager; attempting VideoCapture fallback from recording_config.yaml')
            caps = _start_video_captures_from_cfg(cfg_path)
            if caps:
                print(f"[info] opened {len(caps)} VideoCapture(s) from recording_config.yaml: {list(caps.keys())}")
            else:
                print('[warn] no VideoCapture fallback available; will try robot cams if provided')
        else:
            print('[info] data CameraManager started')

    if data_mgr is None and not caps:
        # try to use robot local cams if cam paths supplied
        cam_cfgs = {}
        if args.cam1:
            cam_cfgs['cam_1'] = SimpleCameraConfig(index_or_path=args.cam1, width=640, height=480, fps=30)
        if args.cam2:
            cam_cfgs['cam_2'] = SimpleCameraConfig(index_or_path=args.cam2, width=640, height=480, fps=30)
        if args.cam3:
            cam_cfgs['cam_3'] = SimpleCameraConfig(index_or_path=args.cam3, width=640, height=480, fps=30)
        if cam_cfgs:
            robot_cfg = RealmanRobotConfig(arm='left_arm', cameras=cam_cfgs)
            try:
                robot = make_robot_from_config(robot_cfg)
                robot.connect()
                print('[info] connected robot cameras')
            except Exception as e:
                print('[warn] failed to connect robot cameras:', e)

    provider = make_robot_cam_provider(robot, data_mgr, caps=caps)

    server = MonitorServer(('0.0.0.0', args.port), MJPEGHandler, provider)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    print(f'[info] MJPEG server running on http://0.0.0.0:{args.port}/')
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print('[info] stopping')
    finally:
        try:
            server.shutdown()
        except Exception:
            pass
        try:
            if data_mgr is not None:
                data_mgr.stop_streaming()
        except Exception:
            pass
        try:
            if robot is not None:
                robot.disconnect()
        except Exception:
            pass


if __name__ == '__main__':
    main()
