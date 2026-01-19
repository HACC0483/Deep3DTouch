#!/usr/bin/env python3
# Copyright 2025
#
# 简介:
#  - 从本地 LeRobot 数据集读取一个样本
#  - 使用 PI05 预处理管线构建模型输入（含任务文本、状态量化、图像归一化等）
#  - 加载预训练 PI05 模型，前向推理输出一个 action chunk
#  - 通过后处理将动作用数据集统计反归一化，打印检查
#
# 依赖:
#  - 本仓库可导入 (src 在 PYTHONPATH)
#  - transformers, safetensors (PI05/Tokenizer 需要)
#
# 用法示例:
#  python tools/inspect_pi05_batch.py \
#    --model /path/to/pi05_model_dir \
#    --repo-id my_dataset_name \
#    --root /path/to/datasets_root \
#    --index 0 \
#    --map "observation.images.left:observation.images.camera1,observation.images.right:observation.images.camera2"
#
# 备注:
#  - 若数据集相机键与模型期望不一致，可用 --map 指定 "dataset_key:policy_key" 的逗号分隔映射。
#  - 若未指定 --map，将按数据集的 camera_keys 顺序映射到模型 config.image_features 的顺序。
#  - 该脚本不会下载数据；请确保数据集 meta+数据已在本地。

from __future__ import annotations

import argparse
import json
import sys
import os
from pathlib import Path
from typing import Dict, List, Tuple

import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.utils.constants import ACTION, OBS_STATE


def parse_kv_map(map_str: str | None) -> Dict[str, str]:
    """解析 --map 参数: 形如 "ds_key1:policy_key1,ds_key2:policy_key2""" 
    if not map_str:
        return {}
    mapping: Dict[str, str] = {}
    for pair in map_str.split(","):
        if not pair.strip():
            continue
        if ":" not in pair:
            raise ValueError(f"Bad mapping entry: '{pair}', expected format 'src:dst'")
        src, dst = pair.split(":", 1)
        mapping[src.strip()] = dst.strip()
    return mapping


def auto_build_mapping(ds_cam_keys: List[str], policy_cam_keys: List[str]) -> Dict[str, str]:
    n = min(len(ds_cam_keys), len(policy_cam_keys))
    return {ds_cam_keys[i]: policy_cam_keys[i] for i in range(n)}


def pick_index(dataset: LeRobotDataset, episode: int | None, frame: int | None, index: int | None) -> int:
    if index is not None:
        return index
    if episode is not None and frame is not None:
        ep = dataset.meta.episodes[episode]
        start = ep["dataset_from_index"]
        chosen = start + frame
        if chosen < start or chosen >= ep["dataset_to_index"]:
            raise IndexError(f"Frame {frame} out of episode {episode} bounds [{start}, {ep['dataset_to_index']})")
        return chosen
    raise ValueError("Must provide either --index or both --episode and --frame")


def main():
    parser = argparse.ArgumentParser(description="Inspect one training batch through PI05 model")
    parser.add_argument("--model", required=True, help="预训练 PI05 模型目录 (包含 config.json, model.safetensors 可选)")
    parser.add_argument("--repo-id", required=True, help="数据集 repo_id (本地名); 将在 --root 目录下查找")
    parser.add_argument("--root", default=None, help="数据集根目录; 默认 ~/.cache/huggingface/lerobot/<repo_id>")

    idx_grp = parser.add_mutually_exclusive_group()
    idx_grp.add_argument("--index", type=int, default=None, help="全局帧索引")
    idx_grp.add_argument("--episode", type=int, default=None, help="按 episode/frame 选择样本: episode 索引")
    parser.add_argument("--frame", type=int, default=None, help="按 episode/frame 选择样本: episode 内帧序号")

    parser.add_argument("--map", default=None, help="相机键映射: 'ds_key:policy_key,ds_key2:policy_key2'")
    parser.add_argument("--print-shapes", action="store_true", help="打印关键张量形状")
    parser.add_argument("--device", default=None, help="推理设备 (cuda|cpu|mps). 默认按模型配置自动选择")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="完全离线模式: 设置 HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE 禁止联网 (需本地缓存)"
    )

    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"[ERR] model path not found: {model_path}", file=sys.stderr)
        sys.exit(1)
    weights_path = model_path / "model.safetensors"
    if not weights_path.exists():
        print(
            f"[WARN] '{weights_path.name}' 未在模型目录中找到，将以未加载权重的模型运行(仅结构)。\n"
            "       若你有本地权重，请将 safetensors 文件命名为 'model.safetensors' 放入该目录。",
            file=sys.stderr,
        )

    # 0) 离线环境变量（优先本地，不触发远程下载）
    if args.offline:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        print("[offline] Enabled HF offline env flags")

    # 1) 加载模型配置 (只读 config.json，不强迫远程下载权重)
    cfg: PreTrainedConfig = PreTrainedConfig.from_pretrained(
        str(model_path), local_files_only=True
    )
    if args.device:
        cfg.device = args.device

    if cfg.type != "pi05":
        print(f"[WARN] Config type is '{cfg.type}', but this script is designed for PI05")

    # 2) 加载数据集 + 自动构造 delta_timestamps 以便得到 action chunk
    ds_meta = LeRobotDatasetMetadata(args.repo_id, root=args.root)
    delta_ts = resolve_delta_timestamps(cfg, ds_meta)
    dataset = LeRobotDataset(args.repo_id, root=args.root, delta_timestamps=delta_ts, download_videos=False)

    # 3) 索引样本
    idx = pick_index(dataset, args.episode, args.frame, args.index)
    if idx < 0 or idx >= len(dataset):
        print(f"[ERR] index {idx} out of range 0..{len(dataset)-1}", file=sys.stderr)
        sys.exit(1)
    sample = dataset[idx]

    # 4) 构造相机键映射
    policy_cam_keys = list(cfg.image_features.keys())  # e.g., ['observation.images.camera1', 'observation.images.camera2']
    ds_cam_keys = dataset.meta.camera_keys
    user_map = parse_kv_map(args.map)
    cam_map = user_map if user_map else auto_build_mapping(ds_cam_keys, policy_cam_keys)

    # 5) 组装最小 batch（无 batch 维，预处理里会自动 AddBatchDimension）
    batch: Dict[str, torch.Tensor] = {}

    # 图像: 将数据集键复制到策略期望键
    for ds_key, pol_key in cam_map.items():
        if ds_key not in sample:
            print(f"[WARN] sample missing camera key '{ds_key}' → 跳过")
            continue
        batch[pol_key] = sample[ds_key]

    # 状态: 直接沿用数据集键（PI05 仍要求有 state 以构造 prompt）
    if OBS_STATE in sample:
        batch[OBS_STATE] = sample[OBS_STATE]
    else:
        print(f"[WARN] sample missing '{OBS_STATE}', 可能导致 tokenizer 步骤报错")

    # 任务文本: 位于顶层，由预处理的 Tokenizer 使用
    if "task" in sample:
        batch["task"] = sample["task"]
    else:
        print("[WARN] sample missing 'task' string; tokenizer 将失败")

    if args.print_shapes:
        print("\n[batch keys]", list(batch.keys()))
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                print(f"  - {k}: {tuple(v.shape)} {v.dtype}")
            else:
                print(f"  - {k}: type={type(v)}")

    # 6) 构建预处理/后处理
    preproc, postproc = make_pre_post_processors(cfg, dataset_stats=dataset.meta.stats)

    # 7) 实例化策略并加载权重 (强制使用本地目录，不再触发远程下载)
    #    若 cfg.pretrained_path 内含远程 repo 名称，这里覆盖为本地路径
    cfg.pretrained_path = model_path
    policy = make_policy(cfg, ds_meta=ds_meta, rename_map=cam_map)

    # 8) 预处理 → 模型 → 后处理
    try:
        processed = preproc(batch)
    except Exception as e:
        print("[ERR] Preprocessing failed:", repr(e), file=sys.stderr)
        sys.exit(2)

    with torch.no_grad():
        try:
            actions_chunk = policy.predict_action_chunk(processed)  # [B=1, chunk, act_dim]
        except Exception as e:
            print("[ERR] Model inference failed:", repr(e), file=sys.stderr)
            sys.exit(3)

    try:
        actions_chunk_unnorm = postproc(actions_chunk)  # tensor
    except Exception as e:
        print("[ERR] Postprocessing failed:", repr(e), file=sys.stderr)
        sys.exit(4)

    # 9) 打印结果
    a = actions_chunk.detach().cpu()
    au = actions_chunk_unnorm.detach().cpu()

    print("\n[infer] action_chunk (normalized) shape:", tuple(a.shape))
    print("[infer] action_chunk (unnormalized) shape:", tuple(au.shape))

    # 仅打印前几个步长，避免刷屏
    max_steps = min(3, a.shape[1])
    with torch.no_grad():
        for t in range(max_steps):
            norm_row = a[0, t]
            unnorm_row = au[0, t]
            print(f"  step {t}:\n    norm   = " + json.dumps([float(x) for x in norm_row[:16]], indent=None) +
                  (" ..." if norm_row.numel() > 16 else ""))
            print(f"    unnorm = " + json.dumps([float(x) for x in unnorm_row[:16]], indent=None) +
                  (" ..." if unnorm_row.numel() > 16 else ""))

    # 打印相机键映射，便于人工核对
    print("\n[camera mapping]")
    for ds_key, pol_key in cam_map.items():
        print(f"  {ds_key} -> {pol_key}")

    print("\nDone.")


if __name__ == "__main__":
    main()
