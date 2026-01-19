#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

Copyright (c) 2025 DeepTouch - 瞬恒智能科技（北京）有限公司
Author: max
Time: 2025-09-25
All rights reserved.

This software is proprietary and confidential. Unauthorized copying,
distribution, or use of this software, via any medium, is strictly prohibited.
"""

import time
import threading
from typing import Dict, Optional, List
import logging

import socket

import numpy as np
from scipy.spatial.transform import Rotation as R
from concurrent.futures import ThreadPoolExecutor
import os
import sys
# Import the provided robot interface
sys.path.append('/workspace/deeptouch/src/RM_API2/Python') 
from Robotic_Arm.rm_robot_interface import *

class ArmControlMode:
    """Robot arm control modes"""
    NoMotion = 0
    JOINT_POSITION = 1
    ABSOLUTE_CART_POSE = 2
    OSC_CARTESIAN_POSE = 3


class RobotController:
    """Controller for multiple robotic arms"""
    
    def __init__(self, robot_configs: dict):
        self.robot_configs = robot_configs
        self.logger = logging.getLogger("RobotController")
        
        # Multiple robot connections
        self.robot_arms = {}
        self.robot_handles = {}
        self.connected_arms = set()
        
        # Robot states for each arm
        self.state_locks = {arm_name: threading.Lock() for arm_name in robot_configs.keys()}
        self.latest_states = {arm_name: {} for arm_name in robot_configs.keys()}
        
        # State callbacks for each arm
        self.state_callbacks = {}
        
        # 创建一个夹爪控制的线程池
        self.executor = ThreadPoolExecutor(max_workers=10)

        # Initialize each arm
        for arm_name, config in robot_configs.items():
            self.state_locks[arm_name] = threading.Lock()
            self.latest_states[arm_name] = None

        # Ensure UDP target_ip defaults to local host IP if not provided
        try:
            # determine a routable local IP
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            local_ip = s.getsockname()[0]
            s.close()
        except Exception:
            local_ip = "127.0.0.1"

        for arm_name, cfg in self.robot_configs.items():
            udp_cfg = cfg.setdefault('udp', {})
            udp_cfg.setdefault('target_ip', local_ip)

        connection_results = self.connect_all()
        connected_arms = [arm for arm, success in connection_results.items() if success]
        self.connected_arms.update(connected_arms)

        self.ip_to_arm_map = self.create_ip_to_arm_map()

        self.setup_callbacks()
        time.sleep(0.1)  # Wait for callbacks to initialize

        if not connected_arms:
            self.logger.error("No robot arms connected, cannot start recording")
            return
        self.logger.info(f"Connected arms: {connected_arms}")

        # 新增：用于存储每个手臂的“虚拟目标位姿”，避免读取操作
        # 结构：{'arm_name': np.array([x, y, z, rx, ry, rz])} (使用轴角/RotVec)
        self.virtual_targets = {}
        self._last_gripper_command = {"left_arm": None, "right_arm": None}
    
    def create_ip_to_arm_map(self) -> dict:
        """ 创建一个 IP 地址到机械臂名称的映射 """
        return {config['ip']: arm_name for arm_name, config in self.robot_configs.items()}
    
    def find_arm_name_by_ip(self, target_ip: str) -> str:
        """ 根据 IP 地址查找对应机械臂的名称 """
        return self.ip_to_arm_map.get(target_ip, "未找到对应的机械臂")

    def connect_all(self) -> Dict[str, bool]:
        """Connect to all configured robots"""
        results = {}
        
        for arm_name, config in self.robot_configs.items():
            results[arm_name] = self.connect_arm(arm_name, config)
            
        return results
    
    def connect_arm(self, arm_name: str, config: dict) -> bool:
        """Connect to a specific robot arm"""
        try:
            # Initialize robot in triple thread mode
            self._init_config(arm_name, config)
            
            self.connected_arms.add(arm_name)
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to connect to {arm_name}: {e}")
            return False
    
    def setup_callbacks(self):
        """Set up individual callbacks for each arm in separate threads."""
        for arm_name in self.connected_arms:
            # self._setup_udp_streaming(arm_name, self.robot_configs[arm_name])
            self._setup_udp_streaming(arm_name, self.robot_configs[arm_name])
            self.executor.submit(self._initialize_arm_callback, arm_name)

    def _initialize_arm_callback(self, arm_name: str):
        """Initialize the state callback for the specified arm in a separate thread."""
        def state_callback_func(data):
            """Callback function to handle state updates for a specific arm."""
            self._on_robot_state_update(arm_name, data, self.robot_configs[arm_name].get('has_gripper', False))
        
        state_callback = rm_realtime_arm_state_callback_ptr(state_callback_func)
        self.state_callbacks[arm_name] = state_callback
        self.robot_arms[arm_name].rm_realtime_arm_state_call_back(state_callback)


    def shutdown_executor(self):
        """关闭夹爪控制线程池，如果存在的话"""
        if self.executor is not None:
            self.executor.shutdown(wait=True)
            self.executor = None
            
    def _init_config(self, arm_name, config):
        robot_ip = config.get('ip', '192.168.0.10')
        robot_port = config.get('port', 8080)
        robot_arm = RoboticArm(rm_thread_mode_e.RM_TRIPLE_MODE_E)

        robot_handle = robot_arm.rm_create_robot_arm(robot_ip, robot_port)
        self.logger.info(f"Connected to {arm_name} at {robot_ip}:{robot_port}, handle: {robot_handle.id}")
        
        # Store connections
        self.robot_arms[arm_name] = robot_arm
        self.robot_handles[arm_name] = robot_handle

        robot_arm.rm_change_work_frame("World")
        time.sleep(0.2)
        robot_arm.rm_set_tool_voltage(3)
        time.sleep(0.2)
        robot_arm.rm_change_tool_frame(config.get('tool_frame_id', 'gripper'))
        time.sleep(0.2)
        
        robot_arm.rm_algo_set_angle(0, -60, 0)

        rm_algo_init_sys_data(rm_robot_arm_model_e.RM_MODEL_RM_75_E, rm_force_type_e.RM_MODEL_RM_ISF_E)
        coord_work = rm_frame_t()
        coord_work.pose.position.x = 0.0
        coord_work.pose.position.y = 0.0
        coord_work.pose.position.z = 0.0
        coord_work.pose.euler.rx   = 0.0
        coord_work.pose.euler.ry   = 0.0
        coord_work.pose.euler.rz   = 0.0
        robot_arm.rm_algo_set_workframe(coord_work)

    def disconnect_all(self):
        """Disconnect from all robots"""
        for arm_name in list(self.connected_arms):
            self.disconnect_arm(arm_name)
    
    def disconnect_arm(self, arm_name: str):
        """Disconnect from a specific robot"""
        if arm_name in self.robot_arms:
            try:
                self.robot_arms[arm_name].rm_delete_robot_arm()
                del self.robot_arms[arm_name]
                del self.robot_handles[arm_name]
                self.connected_arms.discard(arm_name)
                self.logger.info(f"Disconnected from {arm_name}")
            except Exception as e:
                self.logger.error(f"Error disconnecting from {arm_name}: {e}")
    
    def _setup_udp_streaming(self, arm_name: str, config: dict):
        """Setup UDP streaming for real-time robot state"""
        # Configure UDP settings
        udp_config = config.get('udp', {})
        has_gripper = config.get('has_gripper', True)
        
        custom = rm_udp_custom_config_t()
        custom.joint_speed = 1  # Enable joint speed reporting
        custom.lift_state = 0
        custom.expand_state = 1
        custom.arm_current_status = 1

        udp_push_config = rm_realtime_push_config_t(
            udp_config.get('cycle_time', 10),  # 10ms cycle
            True,  # Enable
            udp_config.get('port', 8089),
            0,  # Force coordinate system
            udp_config.get('target_ip', '192.168.0.10'),
            custom
        )
        
        # Set UDP configuration
        result = self.robot_arms[arm_name].rm_set_realtime_push(udp_push_config)
        self.logger.info(f"UDP streaming setup for {arm_name}: {result}")
        
        # # Register callback for state updates
        # def state_callback_func(data):
        #     # if arm_name == 'left_arm':
        #     #     self._on_robot_state_update(arm_name, data, success=True)
        #     # elif arm_name == 'right_arm':
        #     #     self._on_robot_state_update(arm_name, data, success=True)
        #     self._on_robot_state_update(arm_name, data, has_gripper)
        
        # state_callback = rm_realtime_arm_state_callback_ptr(state_callback_func)
        # self.state_callbacks[arm_name] = state_callback
        # self.robot_arms[arm_name].rm_realtime_arm_state_call_back(state_callback)
    
    def _on_robot_state_update(self, arm_name: str, data, has_gripper: bool):
        """Handle robot state updates from UDP stream"""
        try:
            received_arm_ip = data.arm_ip.decode('utf-8') if isinstance(data.arm_ip, bytes) else data.arm_ip
            arm_name = self.find_arm_name_by_ip(received_arm_ip)
            # print("received_arm_ip", arm_name, received_arm_ip)

            with self.state_locks[arm_name]:
                # 1. 基本信息
                # 2. 获取该 arm_name 对应的预期 IP 地址
                expected_arm_ip = self.robot_configs[arm_name]['ip']

                # if received_arm_ip != expected_arm_ip:
                #     return

                arm_status = data.arm_current_status
                error_code = data.errCode

                # 2. 关节状态 - numpy数组输出
                joint_status = data.joint_status.to_dict()
                joint_positions = np.array(joint_status['joint_position'], dtype=np.float32)
                joint_speeds = np.array(joint_status['joint_speed'], dtype=np.float32)
                joint_currents = np.array(joint_status['joint_current'], dtype=np.float32)
                joint_temperatures = np.array(joint_status['joint_temperature'], dtype=np.float32)
                
                # 3. 末端执行器位姿 - numpy数组输出
                waypoint = data.waypoint.to_dict()
                
                # 位置信息
                position_dict = waypoint['position']
                position = np.array([
                    position_dict['x'],
                    position_dict['y'], 
                    position_dict['z']
                ], dtype=np.float32)
                
                # 四元数信息
                quaternion_dict = waypoint['quaternion']
                quaternion = np.array([
                    quaternion_dict['x'],
                    quaternion_dict['y'],
                    quaternion_dict['z'],
                    quaternion_dict['w']
                ], dtype=np.float32)
                
                # 完整位姿 [x, y, z, qx, qy, qz, qw]
                pose_quaternion = np.concatenate([position, quaternion])
                
                # 欧拉角信息
                euler_dict = waypoint['euler']
                euler = np.array([
                    euler_dict['rx'],
                    euler_dict['ry'],
                    euler_dict['rz']
                ], dtype=np.float32)

                pose_euler = np.concatenate([position, euler])
    
                # 4. 力传感器信息 - numpy数组输出
                force_sensor = data.force_sensor.to_dict()
                force_current = np.array(force_sensor['force'], dtype=np.float32)
                zero_force = np.array(force_sensor['zero_force'], dtype=np.float32)

                # 5. 夹爪状态
                gripper_info = {}
                if has_gripper:
                    gripper_status_code, gripper_dict = self._get_gripper_state(arm_name)

                    mode = gripper_dict.get('mode', 0)
                    gripper_close = -1
                    # 根据模式判断夹爪状态
                    if mode in [2, 4, 6]:  # 闭合状态
                        gripper_close = 1
                
                    gripper_info = {
                        'status_code': gripper_status_code,
                        'enable_state': gripper_dict.get('enable_state', 0),
                        'status': gripper_dict.get('status', 0),
                        'error': gripper_dict.get('error', 0),
                        'mode': gripper_dict.get('mode', 0),
                        'current_force': gripper_dict.get('current_force', 0),
                        'temperature': gripper_dict.get('temperature', 0),
                        'actpos': gripper_dict.get('actpos', 0),
                        'gripper_close': gripper_close
                    }
                
                state = {
                    'timestamp': time.time(),
                    'arm_name': arm_name,
                    'arm_ip': received_arm_ip,
                    'arm_status': arm_status,
                    'error_code': error_code,
                    'joint_positions': joint_positions,
                    'joint_speeds': joint_speeds,
                    'joint_currents': joint_currents,
                    'joint_temperatures': joint_temperatures,
                    'pose_quaternion': pose_quaternion,
                    'pose_euler': pose_euler,
                    'force_current': force_current,
                    'zero_force': zero_force,
                    'gripper_info': gripper_info
                }
                    
                # Update latest state
                self.latest_states[arm_name] = state
                
        except Exception as e:
            self.logger.error(f"Error processing robot state for {arm_name}: {e}")
    
    def get_state(self, arm_name: str) -> Optional[Dict]:
        """Get current robot state for specific arm"""
        with self.state_locks[arm_name]:
            return self.latest_states[arm_name]
    
    def get_all_states(self) -> Dict[str, Optional[Dict]]:
        """Get states for all arms"""
        states = {}
        for arm_name in self.connected_arms:
            states[arm_name] = self.get_state(arm_name)
        return states
    
    def _get_gripper_state(self, arm_name: str):
        """安全获取夹爪状态"""
        try:
            if arm_name not in self.robot_arms:
                return -1, {}
                
            result = self.robot_arms[arm_name].rm_get_gripper_state()
            
            if isinstance(result, tuple):
                if len(result) >= 2:
                    status_code, data = result
                    if isinstance(data, dict):
                        return status_code, data
                    else:
                        return status_code, {}
                else:
                    return result[0] if len(result) > 0 else -1, {}
                    
            elif hasattr(result, 'to_dict'):
                # 如果有 to_dict 方法
                return 0, result.to_dict()
                
            elif isinstance(result, dict):
                # 如果直接是字典
                return 0, result
                
            else:
                # 其他情况
                return -1, {}
                
        except Exception as e:
            self.logger.warning(f"Failed to get gripper state for {arm_name}: {e}")
            return -1, {}
    
    def initialize_arm_pose(self, arm_name: str) -> bool:
        """Initialize robot arm to predefined pose"""
        if arm_name not in self.connected_arms:
            return False
        
        success = False # 修复：先定义 success
        try:
            init_joint = self.robot_configs[arm_name].get('init_pose', {}).get('joint_positions', None)
            if init_joint is not None:
                # 发送指令
                success = self.send_command(arm_name, ArmControlMode.JOINT_POSITION, np.array(init_joint))
            else:
                self.logger.warning(f"No initial joint positions defined for {arm_name}")
                return False
        except Exception as e:
            self.logger.error(f"Error initializing pose for {arm_name}: {e}")
            return False

        if success:
            # 初始化成功后，同步更新虚拟目标
            # 使用阻塞调用确保获取到的是刚移动完的准确位置
            time.sleep(0.5) # 等待运动稳定
            state = self.robot_arms[arm_name].rm_get_current_arm_state()
            if state[0] == 0:
                pose = state[1]["pose"]
                # 内联转换逻辑，防止缺少 helper 函数
                t = np.array(pose[0:3])
                r = R.from_euler("xyz", pose[3:], degrees=False)
                self.virtual_targets[arm_name] = np.concatenate([t, r.as_rotvec()])
        
        return success

    def stop_arm(self, arm_name: str):
        try:
            robot_arm = self.robot_arms[arm_name]
            robot_arm.rm_set_arm_stop()
        except Exception as e:
            self.logger.error(f"Error stopping arm {arm_name}: {e}")
    
    def get_infer_state(self, arm_name: str) -> Optional[np.ndarray]:
        """
        获取 8 维观测：绝对位姿 (xyz + 轴角 3) 共 6 维 + 夹爪 2 维。
        [优化]: 直接读取 latest_states 缓存，避免 TCP 阻塞。
        """
        if arm_name not in self.latest_states:
            return None
        
        # 尽量从缓存读，非阻塞
        state_dict = self.get_state(arm_name)
        if state_dict is None or 'pose_euler' not in state_dict:
            return None

        try:
            # 1. 位姿
            current_pose_euler = state_dict['pose_euler'] # [x,y,z, rx,ry,rz]
            
            current_t = np.array(current_pose_euler[0:3], dtype=np.float32)
            
            # Euler (rx,ry,rz) -> RotVec (ax, ay, az)
            # 注意：需确认 UDP 返回的 Euler 单位。通常 SDK 为弧度，若为角度需 degrees=True
            # 假设 SDK UDP 返回的是弧度
            r = R.from_euler("xyz", current_pose_euler[3:], degrees=False)
            current_axis_angle = r.as_rotvec().astype(np.float32)

            # 2. 夹爪 (从缓存读，或者如果缓存没有则设为默认)
            # 这里的 gripper_info 依赖于 update 的频率
            g_info = state_dict.get('gripper_info', {})
            gripper_close = g_info.get('gripper_close', -1)
            
            g = float(gripper_close)
            infer_state = np.concatenate([
                current_t, 
                current_axis_angle, 
                np.array([g, -g], dtype=np.float32)
            ]).astype(np.float32)
            
            return infer_state

        except Exception as e:
            self.logger.error(f"Error getting infer state for {arm_name}: {e}")
            return None



    def send_command(self, arm_name: str, command: ArmControlMode, data: np.ndarray, gripper_close=False) -> bool:
        """Send command to specific robot with Virtual Target integration and Safety Lag Check"""
        
        # 0. 基础检查
        if arm_name not in self.connected_arms or arm_name not in self.robot_arms:
            return False

        try:
            robot_arm = self.robot_arms[arm_name]
            
            # 初始化存储结构
            if not hasattr(self, 'virtual_targets'):
                self.virtual_targets = {}
            if not hasattr(self, 'latest_states'):
                # 假设这是一个由后台接收线程(UDP/SDK callback)实时更新的字典
                self.latest_states = {} 
            # 初始化夹爪指令缓存 (用于状态去重)
            if not hasattr(self, '_last_sent_gripper'):
                self._last_sent_gripper = {}

            # 1. 锁机制
            if arm_name not in self.state_locks:
                self.state_locks[arm_name] = threading.Lock()
            lock = self.state_locks[arm_name]

            # 2. Dry Run
            if os.environ.get('LEROBOT_DRY_RUN', '') in ('1', 'true', 'True'):
                self.logger.info("[RobotController] DRY_RUN: arm=%s cmd=%s data=%s", arm_name, command, data)
                return True

            ret = -1 

            with lock:
                # ==========================
                # Mode A: JOINT POSITION
                # ==========================
                if command == ArmControlMode.JOINT_POSITION:
                    joint_pos = data
                    v = int(self.robot_configs[arm_name].get("movej_velocity", 15))
                    ret = robot_arm.rm_movej(joint_pos.tolist(), v, 0, 0, True)
                    # 切换模式，重置虚拟目标
                    self.virtual_targets[arm_name] = None

                # ==========================
                # Mode B: ABSOLUTE CARTESIAN
                # ==========================
                elif command == ArmControlMode.ABSOLUTE_CART_POSE:
                    ret = robot_arm.rm_movep_follow(data.tolist())
                    # 切换模式，重置虚拟目标
                    self.virtual_targets[arm_name] = None

                # ==========================
                # Mode C: OSC / DELTA CONTROL
                # ==========================
                elif command == ArmControlMode.OSC_CARTESIAN_POSE:
                    # 判断是绝对位姿还是增量
                    arr = None
                    try:
                        arr = np.asarray(data)
                    except Exception:
                        pass

                    if arr is not None and arr.size == 7:
                        # C-1: 绝对位姿 (Pos + Quat)
                        # data 格式为 [x, y, z, qx, qy, qz, qw]
                        try:
                            pos = arr[:3].astype(np.float32)
                            quat = arr[3:7].astype(np.float32)

                            # SciPy 四元数格式为 [x, y, z, w]
                            r_obj = R.from_quat([quat[0], quat[1], quat[2], quat[3]])
                            euler = r_obj.as_euler("xyz", degrees=False).astype(np.float32)

                            final_cmd = np.concatenate([pos, euler])
                            ret = robot_arm.rm_movep_follow(final_cmd.tolist())
                            self.virtual_targets[arm_name] = None
                        except Exception as e:
                            self.logger.error(f"Failed to send absolute OSC pose for {arm_name}: {e}")
                            return False
                    else:
                        # C-2: 增量控制 (Delta Control)
                        # data: [dx, dy, dz, drx, dry, drz]
                        
                        # --- 步骤 1: 获取/初始化虚拟目标 ---
                        last_target_rotvec_pose = self.virtual_targets.get(arm_name)

                        # 如果没有虚拟目标，必须初始化
                        if last_target_rotvec_pose is None:
                            # 优先从缓存取，取不到则调用阻塞API
                            cached_state = self.latest_states.get(arm_name)
                            if cached_state and 'pose_euler' in cached_state:
                                current_pose_euler = cached_state['pose_euler']
                            else:
                                state = robot_arm.rm_get_current_arm_state()
                                if state[0] == 0:
                                    current_pose_euler = state[1]["pose"]
                                else:
                                    self.logger.error(f"Failed to init state for {arm_name}")
                                    return False
                            
                            # 转换为内部使用的 [Pos, RotVec] 格式
                            current_t = np.array(current_pose_euler[0:3])
                            current_r = R.from_euler("xyz", current_pose_euler[3:], degrees=False)
                            last_target_rotvec_pose = np.concatenate([current_t, current_r.as_rotvec()])
                        
                        else:
                            # --- 步骤 2: 安全检查 (Lag Check) ---
                            # 仅在非首次运行时检查，避免刚启动就报错
                            real_state = self.latest_states.get(arm_name)
                            
                            if real_state and 'pose_euler' in real_state:
                                real_pos = np.array(real_state['pose_euler'][:3])
                                virtual_pos = last_target_rotvec_pose[:3]
                                
                                # 计算欧氏距离误差
                                error_dist = np.linalg.norm(real_pos - virtual_pos)
                                
                                # 阈值设定：0.05m (5cm)。可根据通信延迟和机器人最大速度调整
                                LAG_THRESHOLD = 0.05 
                                
                                if error_dist > LAG_THRESHOLD:
                                    self.logger.warning(
                                        f"[Safety] Arm {arm_name} lag too high ({error_dist:.4f}m > {LAG_THRESHOLD}m). "
                                        "Resetting virtual target to actual robot pose."
                                    )
                                    
                                    # 强制重置：将虚拟目标拉回当前的实际物理位置
                                    # 这会丢弃累积的输入增量，防止机器人猛冲
                                    current_euler = real_state['pose_euler']
                                    curr_t = np.array(current_euler[:3])
                                    curr_r = R.from_euler("xyz", current_euler[3:], degrees=False)
                                    last_target_rotvec_pose = np.concatenate([curr_t, curr_r.as_rotvec()])

                        # --- 步骤 3: 积分计算 (Integration) ---
                        delta_t = data[0:3]
                        delta_rotvec = data[3:]

                        # 位置积分
                        target_t = last_target_rotvec_pose[0:3] + delta_t

                        # 旋转积分
                        r_last = R.from_rotvec(last_target_rotvec_pose[3:])
                        r_delta = R.from_rotvec(delta_rotvec)
                        # 假设 data 是 Local Frame 增量，右乘
                        r_new = r_last * r_delta 

                        # --- 步骤 4: 更新状态 ---
                        new_rotvec = r_new.as_rotvec()
                        # 更新类成员变量，供下一帧使用
                        self.virtual_targets[arm_name] = np.concatenate([target_t, new_rotvec])

                        # --- 步骤 5: 下发指令 ---
                        target_euler = r_new.as_euler('xyz', degrees=False)
                        final_cmd = np.concatenate([target_t, target_euler])
                        
                        ret = robot_arm.rm_movep_follow(final_cmd.tolist())

            # 3. 夹爪控制
            if gripper_close is not None and self.robot_configs[arm_name].get('has_gripper', True):
                target_state = bool(float(gripper_close) > 0.5)
                last_sent_cmd = self._last_sent_gripper.get(arm_name)
                if last_sent_cmd is None or last_sent_cmd != target_state:
                    self._last_sent_gripper[arm_name] = target_state
                    self.executor.submit(self._update_gripper_state, arm_name, target_state)
                

            return ret == 0

        except Exception as e:
            self.logger.error(f"Error sending command to {arm_name}: {e}", exc_info=True)
            return False


    def _update_gripper_state(self, arm_name, gripper_close):
        """更新夹爪状态的线程执行方法"""
        try:
            robot_arm = self.robot_arms[arm_name]

            if gripper_close:
                robot_arm.rm_set_gripper_pick_on(1000, self.robot_configs[arm_name].get('gripper_force', 350), False, 0)
            else:
                robot_arm.rm_set_gripper_release(1000, False, 0)
        except Exception as e:
            self.logger.error(f"Error updating gripper state: {e}")


# 测试代码
if __name__ == "__main__":
    import signal
    import sys
    from datetime import datetime
    
    # 双臂配置
    robot_configs = {
        'left_arm': {
            'ip': '192.168.0.18',
            'port': 8080,
            'dof': 7,
            'has_gripper': True,
            'udp': {
                'cycle_time': 2,
                'port': 8008,
                'target_ip': '192.168.0.10'
            },
            'tool_frame_id': "gripper",
            'gripper_force': 350,
            'init_pose': {
                'joint_positions': [16.737,52.108,29.185,83.404,18.195,90.774,87.215]
            },
            'movej_velocity': 15
        },
        'right_arm': {
            'ip': '192.168.0.19',
            'port': 8080,
            'dof': 7,
            'has_gripper': True,
            'udp': {
                'cycle_time': 2,
                'port': 8009,
                'target_ip': '192.168.0.10'
            },
            'tool_frame_id': "gripper",
            'gripper_force': 350,
            'init_pose': {
                'joint_positions': [5.875,-72.779,93.664,84.180,11.549,94.480,47.923]
            },
            'movej_velocity': 15
        }
    }
    
    def signal_handler(sig, frame):
        """处理中断信号"""
        if 'controller' in globals():
            controller.disconnect_all()
        sys.exit(0)
    
    def print_multi_arm_state(states):
        """打印多臂状态"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(f"[{timestamp}]")
        
        for arm_name, state in states.items():
            if state:
                joints = state.get('joint_positions', [])[:6]
                pos = state.get('pose_euler', [])[:3]
                gripper = state.get('gripper_info', {}).get('gripper_close', 0)
                
                j_str = ",".join([f"{j:.1f}" for j in joints])
                p_str = ",".join([f"{p:.3f}" for p in pos])
                
                print(f"  {arm_name:>10}: J:[{j_str}] P:[{p_str}] G:{gripper}")
            else:
                print(f"  {arm_name:>10}: ⚠️  等待数据...")
        print("-" * 60)
    
    # 注册信号处理器
    signal.signal(signal.SIGINT, signal_handler)
    
    # 创建多臂控制器
    print("🚀 启动多臂机器人控制器...")
    controller = RobotController(robot_configs)
    
    states = controller.get_all_states()
    
    time.sleep(0.1)
    
    right_pose_quat = states['right_arm']['pose_quaternion']
    left_pose_quat = states['left_arm']['pose_quaternion']
    print("Initial dual arm poses:left_pose:{}, right_pose:{}".format(left_pose_quat, right_pose_quat)) 
    
    success = controller.initialize_arm_pose('right_arm')
    print(f"Initialized right arm pose: {success}")
    
    states = controller.get_all_states()
    print("states after init:", states['right_arm']['joint_positions'])
    
    test_joint_positions = states['right_arm']['joint_positions']
    test_joint_positions[6] = test_joint_positions[6] + 5.0 
    controller.send_command('right_arm', ArmControlMode.JOINT_POSITION, np.array(test_joint_positions), gripper_close=False)

    states = controller.get_all_states()
    print("states after joint move:", states['right_arm']['joint_positions'])

    test_pose_eular = states['right_arm']['pose_euler']
    test_pose_eular[0] = test_pose_eular[0] + 0.03
    controller.send_command('right_arm', ArmControlMode.ABSOLUTE_CART_POSE, np.array(test_pose_eular), gripper_close=False)

    time.sleep(1)

    states = controller.get_all_states()

    test_osc_cart_pose = [0.01, 0.0, 0.0, 0.0, 0.0, 0.0]
    controller.send_command('right_arm', ArmControlMode.OSC_CARTESIAN_POSE, np.array(test_osc_cart_pose), gripper_close=False)
    print("sent osc delta command to right arm successfully.")
    
    # 直接使用数据集中左臂的末端 pose (x, y, z, qx, qy, qz, qw)
    # 示例值来自 observation.state[7:14]
    print("Sending absolute pose command to left arm...")
    dataset_left_pose_quat = np.array([
        0.245527,
        0.035596,
        0.19225,
        0.324962,
        0.619246,
        -0.284513,
        0.655732,
    ], dtype=np.float32)

    # 发送到左臂，使用 OSC_CARTESIAN_POSE 的“绝对位姿 (Pos+Quat)”分支
    controller.send_command('left_arm', ArmControlMode.OSC_CARTESIAN_POSE, dataset_left_pose_quat, gripper_close=False)

    last_print_time = 0
    
    try:
        while True:
            current_time = time.time()
            
            # 每秒打印一次
            if current_time - last_print_time >= 1.0:
                states = controller.get_all_states()
                print_multi_arm_state(states)
                last_print_time = current_time
            
            time.sleep(0.1)
            
    except KeyboardInterrupt:
        signal_handler(None, None)