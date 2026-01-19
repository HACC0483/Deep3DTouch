#!/usr/bin/env python3
"""
Lightweight MJPEG streaming server for Realman cameras.

Uses Realman `CameraManager` to start video cameras and serves three
MJPEG endpoints so you can view them in a browser.

Endpoints:
 - /           : simple index page with three streams
 - /cam/left   : left camera MJPEG
 - /cam/right  : right camera MJPEG
 - /cam/top    : topview camera MJPEG

This script does not modify the camera SDK. It runs the camera manager
and reads frames via `get_latest_frames()`.
"""
import argparse
import io
import threading
import time
from http import server
import socketserver
import logging

import cv2

from Realman.camera_manager import CameraManager, VideoCamera
import Realman.camera_manager as camera_manager_module


DEFAULT_PORT = 8080


class StreamingHandler(server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            self._send_index()
        elif self.path.startswith("/cam/"):
            cam_name = self.path.split("/cam/")[-1]
            self._send_mjpeg(cam_name)
        else:
            self.send_error(404)

    def _send_index(self):
        html = """
        <html>
        <head><title>Realman Cameras</title></head>
        <body>
        <h1>Realman Camera Streams</h1>
        <div>
          <h3>Left</h3>
          <img src="/cam/left" width="480" />
        </div>
        <div>
          <h3>Right</h3>
          <img src="/cam/right" width="480" />
        </div>
        <div>
          <h3>Topview</h3>
          <img src="/cam/top" width="480" />
        </div>
        </body>
        </html>
        """

        body = html.encode('utf-8')
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_mjpeg(self, cam_key: str):
        manager: CameraManager = self.server.manager

        if cam_key not in manager.cameras:
            self.send_error(404, f"Camera {cam_key} not found")
            return

        self.send_response(200)
        self.send_header('Age', '0')
        self.send_header('Cache-Control', 'no-cache, private')
        self.send_header('Pragma', 'no-cache')
        self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=--frame')
        self.end_headers()

        cam = manager.cameras[cam_key]

        try:
            while True:
                frame_data = cam.get_latest_frames()
                if frame_data and frame_data.get('color') is not None:
                    img = frame_data['color']
                    # Ensure we have BGR numpy array
                    try:
                        ok, buf = cv2.imencode('.jpg', img)
                        if not ok:
                            time.sleep(0.05)
                            continue
                        jpg = buf.tobytes()

                        self.wfile.write(b"--frame\r\n")
                        self.wfile.write(b"Content-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode('utf-8'))
                        self.wfile.write(jpg)
                        self.wfile.write(b"\r\n")
                    except Exception:
                        # client disconnected or write error
                        break
                else:
                    # No frame yet
                    time.sleep(0.05)

        except BrokenPipeError:
            pass
        except ConnectionResetError:
            pass
        finally:
            try:
                self.wfile.flush()
            except Exception:
                pass


class ThreadedHTTPServer(socketserver.ThreadingMixIn, server.HTTPServer):
    daemon_threads = True


def build_camera_configs(left_path, right_path, top_path):
    # Using `video` type so VideoCamera will be used for /dev/video* devices
    return {
        'left': {
            'type': 'video',
            'device_path': left_path,
            'rgb_stream': True,
            'depth_stream': False,
            'width': 1280,
            'height': 720,
            'fps': 30,
            'image_show': False
        },
        'right': {
            'type': 'video',
            'device_path': right_path,
            'rgb_stream': True,
            'depth_stream': False,
            'width': 1280,
            'height': 720,
            'fps': 30,
            'image_show': False
        },
        'top': {
            'type': 'video',
            'device_path': top_path,
            'rgb_stream': True,
            'depth_stream': False,
            'width': 1280,
            'height': 720,
            'fps': 30,
            'image_show': False
        }
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--left', default='/dev/video8', help='Left camera device path')
    parser.add_argument('--right', default='/dev/video14', help='Right camera device path')
    parser.add_argument('--top', default='/dev/video20', help='Topview camera device path')
    parser.add_argument('--port', '-p', type=int, default=DEFAULT_PORT, help='HTTP port')
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger('stream_realman_cameras')

    camera_configs = build_camera_configs(args.left, args.right, args.top)

    # Some minimal containers/images don't have `udevadm` available which
    # `CameraManager._list_xense_devices` and `_list_tip_devices` call via
    # subprocess. Monkeypatch those methods to safely return empty lists when
    # running in such environments so camera manager won't fail on device listing.
    def _safe_list_xense(self):
        return []

    def _safe_list_tip(self):
        return []

    camera_manager_module.CameraManager._list_xense_devices = _safe_list_xense
    camera_manager_module.CameraManager._list_tip_devices = _safe_list_tip

    # Create a CameraManager without passing camera_configs to avoid the
    # internal `_initialize_cameras` logic which expects specific camera types
    # and udev-based device lookup. We'll manually instantiate `VideoCamera`
    # objects for each requested device and inject them into the manager.
    manager = CameraManager({})

    # Manually create and start VideoCamera instances for each configured device
    for name, cfg in camera_configs.items():
        try:
            cam = VideoCamera(name, cfg)
            cam.start()
            manager.cameras[name] = cam
            logger.info(f"Manually started video camera: {name} -> {cfg.get('device_path')}")
        except Exception as e:
            logger.error(f"Failed to start camera {name}: {e}")

    try:
        addr = ('', args.port)
        httpd = ThreadedHTTPServer(addr, StreamingHandler)
        # Attach manager so handler can access
        httpd.manager = manager

        logger.info(f"Starting MJPEG server on http://0.0.0.0:{args.port}")
        logger.info("Open / in a browser to view streams: /cam/left /cam/right /cam/top")

        server_thread = threading.Thread(target=httpd.serve_forever, name='MJPEGServer')
        server_thread.daemon = True
        server_thread.start()

        # Keep main thread alive until Ctrl-C
        while True:
            time.sleep(1.0)

    except KeyboardInterrupt:
        logger.info("Interrupted by user, shutting down...")
    finally:
        try:
            httpd.shutdown()
        except Exception:
            pass
        manager.stop_streaming()
        logger.info("Server stopped and cameras cleaned up")


if __name__ == '__main__':
    main()
