---
sidebar_position: 99
title: Realman（自定义机器人）
---

本页介绍如何基于骨架类 `Realman` 接入你们的真实机器人。原 `my_robot` 已重命名为 `realman`。

## 功能概览
- Joint 模式：joint_velocity / joint_position 二选一（在 config.control_mode 中设置）
- 可选夹爪：最后一个维度为夹爪命令（+1=张开，-1=闭合，0=保持）
- 可选相机：支持多路相机（需提供 width/height/fps）
- 标定缓存：保存到 `~/.cache/lerobot/robots/my_robot/<id>.json`（默认）

## 关键文件
- `src/lerobot/robots/realman/config_realman.py`：配置类（连接参数、关节/夹爪限制、相机配置等）
- `src/lerobot/robots/realman/realman.py`：机器人实现（连接、读观测、发动作、标定与安全）

## 待补充内容（必填）
1. 连接参数（IP/端口/串口等）：`ConfigRealman.ip/port/aux_ports`
2. 关节自由度与限制：`ConfigRealman.dof/joint_limits/gripper_limits`
3. 控制模式：`ConfigRealman.control_mode in {joint_velocity, joint_position, cartesian_delta}`
4. 相机（如需）：`ConfigRealman.cameras`，每路需 `width/height/fps`
5. SDK 调用：在 `Realman.connect/get_observation/send_action/disconnect` 中替换为真实 SDK 代码
6. 标定流程：在 `Realman.calibrate()` 中实现归零/零位/软限等逻辑，并调用 `self._save_calibration()`

## 观测与动作约定
- 观测 `observation_features`：
  - `proprio.q`: (dof,) 关节位置
  - `proprio.dq`: (dof,) 关节速度
  - `proprio.gripper`: (1,)（可选）
  - 相机：`{camera_name}` -> (H,W,3) RGB uint8
- 动作 `action_features`：
  - `{"action": (dof + has_gripper,)}` 为一维向量；
  - 若 `control_mode=joint_velocity`，前 `dof` 为关节速度/增量，第 `-1` 维为夹爪命令（+1 开，-1 合）。

## 数据集/策略对齐
- 视觉键建议与策略一致：`left_camera` / `right_camera`；如环境产出为 `image/image2`，请用 `rename_map` 做键映射。
- 夹爪符号要与训练一致；若你们的数据 +1=闭合，请在训练或推理侧统一做符号翻转。

## 快速自检
- 仅导入与特征签名：
  - `python -c "from lerobot.robots.realman import Realman, ConfigRealman; print('ok')"`
- 特征形状：
  - `robot = Realman(ConfigRealman()); print(robot.observation_features, robot.action_features)`

## 与采集工具集成
- 记录数据：
  - `lerobot-record --robot.type realman --robot.id realman_arm --...`（具体 CLI 以你们仓库为准）
- 如果策略期望扁平动作向量，请在送命令前做好映射与限幅（示例见 `send_action`）。

## 安全建议
- 在 `send_action` 中对关节速度/位置做限幅，防止异常指令；
- 实现紧急停止（ESTOP）逻辑（GPIO/SDK）；
- 标定后保存并在启动时加载，避免重复耗时流程。
