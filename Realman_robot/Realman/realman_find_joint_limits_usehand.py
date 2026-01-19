#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Realman 机器人关节/末端位置极限探测脚本

此脚本继承自 lerobot 的 lerobot_find_joint_limits.py 设计思路，
适配你们的 Realman 双臂机器人接口 (RobotController)。

主要功能:
1. 连接 Realman 机械臂（支持单臂或双臂）
2. 实时读取关节角度、末端位姿
3. 在指定时间内跟踪并记录关节/末端的最大最小值
4. 适合在手动拖动示教或遥操作模式下使用

使用方法:
---------
# 单臂（默认左臂）
python Realman/realman_find_joint_limits.py --arm left_arm --duration 30

# 右臂
python realman_find_joint_limits.py --arm right_arm --duration 30

# 双臂
python realman_find_joint_limits.py --arm both --duration 30

依赖:
-----
- Realman/robot_controller.py (RobotController)
- numpy, scipy
"""

import argparse
import signal
import sys
import time
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
from scipy.spatial.transform import Rotation as R

# 导入你们的机器人控制器
from robot_controller import RobotController


# ============== 配置 ==============
DEFAULT_ROBOT_CONFIGS = {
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
            'joint_positions': [15.0, 50.0, 30.0, 90.0, 20.0, 90.0, 90.0]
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
            'joint_positions': [165.0, -50.0, 150.0, 90.0, -20.0, 90.0, 90.0]
        },
        'movej_velocity': 15
    }
}


class RealmanJointLimitsFinder:
    """
    Realman 机器人关节/末端极限探测器
    
    在指定时间内，实时跟踪机械臂的关节角度和末端位姿的最大最小值。
    适合在手动示教或遥操作时使用，用于确定工作空间边界。
    """
    
    def __init__(
        self,
        robot_configs: Dict,
        arms_to_track: List[str],
        duration_s: float = 30.0,
        warmup_s: float = 3.0,
        sample_interval_s: float = 0.02,
    ):
        """
        初始化探测器
        
        Args:
            robot_configs: 机器人配置字典
            arms_to_track: 要跟踪的机械臂名称列表，如 ['left_arm'] 或 ['left_arm', 'right_arm']
            duration_s: 探测持续时间（秒）
            warmup_s: 热身时间（秒），跳过开始的不稳定数据
            sample_interval_s: 采样间隔（秒）
        """
        self.robot_configs = robot_configs
        self.arms_to_track = arms_to_track
        self.duration_s = duration_s
        self.warmup_s = warmup_s
        self.sample_interval_s = sample_interval_s
        
        self.controller: Optional[RobotController] = None
        self._running = False
        
        # 每个臂的统计数据
        self.stats: Dict[str, Dict] = {}
        for arm in arms_to_track:
            self.stats[arm] = {
                'joint_max': None,
                'joint_min': None,
                'ee_pos_max': None,
                'ee_pos_min': None,
                'ee_euler_max': None,
                'ee_euler_min': None,
                'sample_count': 0,
            }
    
    def connect(self) -> bool:
        """连接机器人"""
        try:
            # 只创建要跟踪的臂的配置
            configs_to_use = {
                arm: self.robot_configs[arm] 
                for arm in self.arms_to_track 
                if arm in self.robot_configs
            }
            
            print(f"🔌 正在连接机械臂: {list(configs_to_use.keys())}")
            self.controller = RobotController(configs_to_use)
            
            if not self.controller.connected_arms:
                print("❌ 没有机械臂连接成功")
                return False
            
            print(f"✅ 已连接: {list(self.controller.connected_arms)}")
            return True
            
        except Exception as e:
            print(f"❌ 连接失败: {e}")
            return False
    
    def disconnect(self):
        """断开连接"""
        if self.controller is not None:
            try:
                self.controller.disconnect_all()
                self.controller.shutdown_executor()
            except Exception as e:
                print(f"⚠️ 断开连接时出错: {e}")
            self.controller = None
        print("🔌 已断开连接")
    
    def _get_arm_state(self, arm_name: str) -> Optional[Dict]:
        """
        获取指定臂的状态
        
        Returns:
            包含 joint_positions, ee_position, ee_euler 的字典，或 None
        """
        if self.controller is None:
            return None
        
        try:
            # 方式1: 通过 UDP 回调获取状态
            state = self.controller.get_state(arm_name)
            
            if state is not None and 'joint_positions' in state:
                return {
                    'joint_positions': state['joint_positions'],  # shape: (7,)
                    'ee_position': state['pose_euler'][:3] if 'pose_euler' in state else None,
                    'ee_euler': state['pose_euler'][3:] if 'pose_euler' in state else None,
                }
            
            # 方式2: 直接调用 SDK 获取状态（备用）
            if arm_name in self.controller.robot_arms:
                robot_arm = self.controller.robot_arms[arm_name]
                result = robot_arm.rm_get_current_arm_state()
                
                if isinstance(result, (list, tuple)) and len(result) >= 2:
                    status_code, data = result[0], result[1]
                    if isinstance(data, dict):
                        joint_pos = np.array(data.get('joint', data.get('joints', [])), dtype=np.float32)
                        pose = data.get('pose', [0]*6)
                        return {
                            'joint_positions': joint_pos,
                            'ee_position': np.array(pose[:3], dtype=np.float32),
                            'ee_euler': np.array(pose[3:], dtype=np.float32),
                        }
            
            return None
            
        except Exception as e:
            print(f"⚠️ 获取 {arm_name} 状态失败: {e}")
            return None
    
    def _update_stats(self, arm_name: str, state: Dict):
        """更新统计数据"""
        stats = self.stats[arm_name]
        
        # 更新关节极值
        joint_pos = state['joint_positions']
        if joint_pos is not None and len(joint_pos) > 0:
            joint_pos = np.array(joint_pos, dtype=np.float32)
            if stats['joint_max'] is None:
                stats['joint_max'] = joint_pos.copy()
                stats['joint_min'] = joint_pos.copy()
            else:
                stats['joint_max'] = np.maximum(stats['joint_max'], joint_pos)
                stats['joint_min'] = np.minimum(stats['joint_min'], joint_pos)
        
        # 更新末端位置极值
        ee_pos = state.get('ee_position')
        if ee_pos is not None and len(ee_pos) >= 3:
            ee_pos = np.array(ee_pos[:3], dtype=np.float32)
            if stats['ee_pos_max'] is None:
                stats['ee_pos_max'] = ee_pos.copy()
                stats['ee_pos_min'] = ee_pos.copy()
            else:
                stats['ee_pos_max'] = np.maximum(stats['ee_pos_max'], ee_pos)
                stats['ee_pos_min'] = np.minimum(stats['ee_pos_min'], ee_pos)
        
        # 更新末端欧拉角极值
        ee_euler = state.get('ee_euler')
        if ee_euler is not None and len(ee_euler) >= 3:
            ee_euler = np.array(ee_euler[:3], dtype=np.float32)
            if stats['ee_euler_max'] is None:
                stats['ee_euler_max'] = ee_euler.copy()
                stats['ee_euler_min'] = ee_euler.copy()
            else:
                stats['ee_euler_max'] = np.maximum(stats['ee_euler_max'], ee_euler)
                stats['ee_euler_min'] = np.minimum(stats['ee_euler_min'], ee_euler)
        
        stats['sample_count'] += 1
    
    def run(self) -> Dict[str, Dict]:
        """
        执行探测主循环
        
        Returns:
            各臂的统计结果字典
        """
        if self.controller is None:
            raise RuntimeError("请先调用 connect() 连接机器人")
        
        self._running = True
        start_time = time.perf_counter()
        last_print_time = start_time
        
        print(f"\n🚀 开始探测，持续 {self.duration_s} 秒（前 {self.warmup_s} 秒为热身期）")
        print("📌 请手动移动机械臂以探索工作空间边界...")
        print("-" * 60)
        
        try:
            while self._running:
                current_time = time.perf_counter()
                elapsed = current_time - start_time
                
                # 检查是否超时
                if elapsed > self.duration_s:
                    print("\n⏰ 探测时间结束")
                    break
                
                # 跳过热身期
                in_warmup = elapsed < self.warmup_s
                
                # 采集各臂状态
                for arm_name in self.arms_to_track:
                    if arm_name not in self.controller.connected_arms:
                        continue
                    
                    state = self._get_arm_state(arm_name)
                    if state is not None and not in_warmup:
                        self._update_stats(arm_name, state)
                
                # 每秒打印进度
                if current_time - last_print_time >= 1.0:
                    remaining = self.duration_s - elapsed
                    status = "🔥 热身中..." if in_warmup else "📊 采集中..."
                    print(f"  {status} 剩余 {remaining:.1f}s | 已采样: " + 
                          ", ".join([f"{arm}={self.stats[arm]['sample_count']}" 
                                    for arm in self.arms_to_track]))
                    last_print_time = current_time
                
                # 控制采样频率
                time.sleep(self.sample_interval_s)
                
        except KeyboardInterrupt:
            print("\n⚠️ 用户中断")
        
        self._running = False
        return self.stats
    
    def stop(self):
        """停止探测"""
        self._running = False
    
    def print_results(self):
        """打印探测结果"""
        print("\n" + "=" * 60)
        print("📊 关节/末端极限探测结果")
        print("=" * 60)
        
        for arm_name in self.arms_to_track:
            stats = self.stats[arm_name]
            print(f"\n🦾 机械臂: {arm_name}")
            print(f"   采样数: {stats['sample_count']}")
            
            if stats['joint_max'] is not None:
                print(f"\n   关节角度 (度):")
                print(f"     最大: {np.round(stats['joint_max'], 2).tolist()}")
                print(f"     最小: {np.round(stats['joint_min'], 2).tolist()}")
                print(f"     范围: {np.round(stats['joint_max'] - stats['joint_min'], 2).tolist()}")
            
            if stats['ee_pos_max'] is not None:
                print(f"\n   末端位置 (m):")
                print(f"     最大 [x,y,z]: {np.round(stats['ee_pos_max'], 4).tolist()}")
                print(f"     最小 [x,y,z]: {np.round(stats['ee_pos_min'], 4).tolist()}")
                print(f"     范围: {np.round(stats['ee_pos_max'] - stats['ee_pos_min'], 4).tolist()}")
            
            if stats['ee_euler_max'] is not None:
                print(f"\n   末端姿态-欧拉角 (rad):")
                print(f"     最大 [rx,ry,rz]: {np.round(stats['ee_euler_max'], 4).tolist()}")
                print(f"     最小 [rx,ry,rz]: {np.round(stats['ee_euler_min'], 4).tolist()}")
        
        print("\n" + "=" * 60)
    
    def export_to_dict(self) -> Dict:
        """导出结果为可序列化的字典"""
        result = {}
        for arm_name, stats in self.stats.items():
            result[arm_name] = {
                'sample_count': stats['sample_count'],
                'joint_max': stats['joint_max'].tolist() if stats['joint_max'] is not None else None,
                'joint_min': stats['joint_min'].tolist() if stats['joint_min'] is not None else None,
                'ee_pos_max': stats['ee_pos_max'].tolist() if stats['ee_pos_max'] is not None else None,
                'ee_pos_min': stats['ee_pos_min'].tolist() if stats['ee_pos_min'] is not None else None,
                'ee_euler_max': stats['ee_euler_max'].tolist() if stats['ee_euler_max'] is not None else None,
                'ee_euler_min': stats['ee_euler_min'].tolist() if stats['ee_euler_min'] is not None else None,
            }
        return result


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="Realman 机器人关节/末端极限探测工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 单臂探测（左臂）
  python realman_find_joint_limits.py --arm left_arm --duration 30
  
  # 单臂探测（右臂）
  python realman_find_joint_limits.py --arm right_arm --duration 30
  
  # 双臂同时探测
  python realman_find_joint_limits.py --arm both --duration 60
  
  # 自定义 IP
  python realman_find_joint_limits.py --arm left_arm --left-ip 192.168.1.100
        """
    )
    
    parser.add_argument(
        '--arm', 
        type=str, 
        default='left_arm',
        choices=['left_arm', 'right_arm', 'both'],
        help='要探测的机械臂 (default: left_arm)'
    )
    parser.add_argument(
        '--duration', 
        type=float, 
        default=30.0,
        help='探测持续时间（秒） (default: 30)'
    )
    parser.add_argument(
        '--warmup', 
        type=float, 
        default=3.0,
        help='热身时间（秒） (default: 3)'
    )
    parser.add_argument(
        '--left-ip', 
        type=str, 
        default='192.168.0.18',
        help='左臂 IP 地址 (default: 192.168.0.18)'
    )
    parser.add_argument(
        '--right-ip', 
        type=str, 
        default='192.168.0.19',
        help='右臂 IP 地址 (default: 192.168.0.19)'
    )
    parser.add_argument(
        '--output', 
        type=str, 
        default=None,
        help='输出结果到 JSON 文件 (可选)'
    )
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # 确定要跟踪的臂
    if args.arm == 'both':
        arms_to_track = ['left_arm', 'right_arm']
    else:
        arms_to_track = [args.arm]
    
    # 更新配置中的 IP
    robot_configs = DEFAULT_ROBOT_CONFIGS.copy()
    robot_configs['left_arm'] = robot_configs['left_arm'].copy()
    robot_configs['right_arm'] = robot_configs['right_arm'].copy()
    robot_configs['left_arm']['ip'] = args.left_ip
    robot_configs['right_arm']['ip'] = args.right_ip
    
    # 创建探测器
    finder = RealmanJointLimitsFinder(
        robot_configs=robot_configs,
        arms_to_track=arms_to_track,
        duration_s=args.duration,
        warmup_s=args.warmup,
    )
    
    # 信号处理
    def signal_handler(sig, frame):
        print("\n⚠️ 收到中断信号，正在停止...")
        finder.stop()
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # 连接
    if not finder.connect():
        sys.exit(1)
    
    try:
        # 运行探测
        finder.run()
        
        # 打印结果
        finder.print_results()
        
        # 可选：导出到 JSON
        if args.output:
            import json
            result = finder.export_to_dict()
            result['metadata'] = {
                'timestamp': datetime.now().isoformat(),
                'duration_s': args.duration,
                'arms': arms_to_track,
            }
            with open(args.output, 'w', encoding='utf-8') as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            print(f"\n📁 结果已保存到: {args.output}")
            
    finally:
        finder.disconnect()


if __name__ == "__main__":
    main()
