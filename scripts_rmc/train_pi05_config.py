#!/usr/bin/env python3
"""
train_pi05_config.py

读取 YAML/JSON 配置并通过 accelerate 启动 PI05 训练。
Usage:
  python scripts_rmc/train_pi05_config.py configs/pi05_train.yaml [--dry-run]

脚本功能：
- 读取配置（YAML 或 JSON）
- 若指定 epochs 则根据 dataset/meta/info.json 计算 steps_per_epoch/steps/save_freq/eval_freq
- 组装 accelerate launch 命令并执行（或 dry-run 打印）
"""
import sys
import json
import subprocess
from pathlib import Path

try:
    import yaml
except Exception:
    yaml = None


def load_config(path: Path):
    if path.suffix.lower() in ('.yaml', '.yml'):
        if yaml is None:
            raise RuntimeError('PyYAML 未安装。请运行: pip install pyyaml')
        return yaml.safe_load(path.read_text())
    else:
        return json.loads(path.read_text())


def read_total_frames(info_json: Path):
    try:
        import json
        j = json.loads(info_json.read_text())
        return int(j.get('total_frames', 0) or 0)
    except Exception:
        return 0


def main():
    if len(sys.argv) < 2:
        print('Usage: train_pi05_config.py path/to/config.yaml [--dry-run]')
        sys.exit(1)

    cfg_path = Path(sys.argv[1])
    dry_run = '--dry-run' in sys.argv[2:]

    if not cfg_path.exists():
        print(f'Config not found: {cfg_path}')
        sys.exit(1)
    # 加载配置文件
    cfg = load_config(cfg_path)
    # Note: target modules and freeze_base are not standard CLI args in lerobot_train.py
    # If trainer supports them later, they can be added back.

    repo_root = Path(__file__).resolve().parent.parent
    script_path = repo_root / 'src' / 'lerobot' / 'scripts' / 'lerobot_train.py'
    if not script_path.exists():
        print('警告: 未找到训练入口', script_path)

    # IMPORTANT: Do not provide hidden defaults here. Require key settings to be present in YAML.
    def require(key, parent=cfg):
        parts = key.split('.')
        cur = parent
        for p in parts:
            if isinstance(cur, dict) and p in cur:
                cur = cur[p]
            else:
                print(f'配置错误: 缺少 `{key}`，请在 YAML 中设置该字段')
                sys.exit(2)
        return cur

    gpu_num = int(require('gpu_num'))
    gpu_ids = cfg.get('gpu_ids', '')
    dataset_root = require('dataset_root')
    dataset_repo_id = require('dataset_repo_id')
    pretrained = require('pretrained_model_path')
    rename_map = cfg.get('rename_map', '')

    batch_size = int(require('batch_size'))
    epochs = int(cfg.get('epochs', 0) or 0)
    steps = int(cfg.get('steps', 0) or 0)
    scheduler_decay = int(require('scheduler_decay') if 'scheduler_decay' in cfg else cfg.get('scheduler_decay', 0))

    accelerate_precision = require('accelerate_precision') if 'accelerate_precision' in cfg else cfg.get('accelerate_precision')
    policy_dtype = require('policy_dtype') if 'policy_dtype' in cfg else cfg.get('policy_dtype')
    fast_mode = bool(cfg.get('fast_mode', False))
    num_workers = int(require('num_workers'))
    log_freq = int(require('log_freq'))

    wandb_cfg = cfg.get('wandb', {})
    wandb_enable = bool(wandb_cfg.get('enable', True))
    wandb_notes = wandb_cfg.get('notes', '')

    output_root = require('output_root')
    job_name = require('job_name')
    main_port = int(require('main_process_port') if 'main_process_port' in cfg else cfg.get('main_process_port', 29500))

    # LoRA
    lora_cfg = cfg.get('lora', {}) or {}
    lora_enabled = bool(lora_cfg.get('enabled', False))
    lora_rank = int(lora_cfg.get('rank', 16))
    lora_alpha = int(lora_cfg.get('alpha', 32))
    lora_dropout = float(lora_cfg.get('dropout', 0.0))
    lora_targets = str(lora_cfg.get('targets', 'q_proj,v_proj'))
    freeze_base = bool(lora_cfg.get('freeze_base', False))

    # Eval / validation 配置（简化：只按 epoch 控制频率，参考 train_diffusion）
    eval_cfg = cfg.get('eval', {}) or {}
    eval_enabled = bool(eval_cfg.get('enabled', True))
    # 支持小数的 freq_epochs（例如 0.2 表示每 0.2 个 epoch 验证一次）
    eval_freq_epochs_raw = eval_cfg.get('freq_epochs', 1)
    try:
        eval_freq_epochs = float(eval_freq_epochs_raw or 1.0)
    except Exception:
        print('配置错误: eval.freq_epochs 需为数字，例如 1 或 0.5')
        sys.exit(2)

    # 计算 steps 与保存/评估频率（若指定 epochs）
    if epochs > 0 and dataset_root:
        info_json = Path(dataset_root) / 'meta' / 'info.json'
        total_frames = read_total_frames(info_json) or 0
        global_batch = batch_size * max(1, gpu_num)
        steps_per_epoch = (total_frames + global_batch - 1) // global_batch if total_frames > 0 else 0
        if steps_per_epoch == 0:
            print('警告: 无法从 info.json 获取 total_frames，继续使用配置中的 steps')
        else:
            steps = epochs * steps_per_epoch
            save_freq = 10 * steps_per_epoch
            # 默认每 eval_freq_epochs 个 epoch 进行一次 eval（参考 train_diffusion：1 表示每 epoch）
            # 计算 eval_freq（步数）。支持小数 epoch，四舍五入并至少为 1 步
            eval_freq = int(round(eval_freq_epochs * steps_per_epoch))
            if eval_freq < 1:
                eval_freq = 1
            # 输出检测信息：总 frames、每 epoch steps、保存与验证的步数间隔
            print(f"Dataset total_frames={total_frames}")
            print(f"Global batch size (batch_size * gpu_num) = {global_batch}")
            print(f"Steps per epoch = {steps_per_epoch}")
            print(f"Training epochs = {epochs}, total steps = {steps}")
            print(f"Save every {save_freq} steps (~{save_freq/steps_per_epoch:.2f} epochs)")
            print(f"Eval every {eval_freq} steps (every {eval_freq_epochs} epoch(s))")
    else:
        save_freq = cfg.get('save_freq', 3000)
        eval_freq = cfg.get('eval_freq', 1000)
        # 若未按 epoch 计算，仍输出当前使用的 steps/save/eval 配置
        try:
            print(f"Dataset total_frames={total_frames}")
        except Exception:
            pass
        print(f"Using fixed steps = {steps}")
        print(f"Save every {save_freq} steps")
        print(f"Eval every {eval_freq} steps")

    # if eval disabled, set eval_freq to 0 (trainer should interpret 0 as no eval)
    if not eval_enabled:
        eval_freq = 0

    timestamp = __import__('time').strftime('%Y%m%d_%H%M%S')
    output_dir = str(Path(output_root) / f"{job_name}_{timestamp}")

    # build command dynamically from config
    def fmt_value(v):
        # format booleans as lowercase, complex types as json strings
        if isinstance(v, bool):
            return str(v).lower()
        if isinstance(v, (dict, list)):
            return json.dumps(v, ensure_ascii=False)
        return str(v)

    cmd = ['accelerate', 'launch', '--num_processes', str(gpu_num), '--mixed_precision', accelerate_precision, '--main_process_port', str(main_port), str(script_path)]

    # base CLI args (dataset / output / job)
    cli_map = {
        'dataset.repo_id': dataset_repo_id,
        'dataset.root': str(dataset_root),
        'dataset.tolerance_s': cfg.get('dataset', {}).get('tolerance_s', 0.00001),
        'output_dir': output_dir,
        'job_name': job_name + '_' + timestamp,
    }

    # top-level training args
    cli_map.update({
        'steps': steps,
        'log_freq': log_freq,
        'num_workers': num_workers,
        'save_checkpoint': cfg.get('save_checkpoint', True),
        'save_freq': save_freq,
        'batch_size': batch_size,
    })

    # start by adding cli_map entries (these should come directly from YAML)
    for k, v in cli_map.items():
        if v is None:
            continue
        cmd.append(f'--{k}=' + fmt_value(v))

    # require policy section exist in config; do not invent defaults here
    if 'policy' not in cfg or not isinstance(cfg['policy'], dict):
        print('配置错误: 必须在 YAML 中提供 `policy` 字段（字典）以指定策略相关参数）')
        sys.exit(2)

    policy_cfg = cfg['policy'] or {}
    for k, v in policy_cfg.items():
        if v is None:
            continue
        cmd.append(f'--policy.{k}=' + fmt_value(v))

    # If user provided explicit input/output features in config, pass them
    if 'input_features' in cfg:
        cmd.append('--policy.input_features=' + fmt_value(cfg['input_features']))
    if 'output_features' in cfg:
        cmd.append('--policy.output_features=' + fmt_value(cfg['output_features']))

    # dataset rename_map: pass through if provided in config
    if rename_map:
        cmd.append('--rename_map=' + fmt_value(rename_map))

    # allow arbitrary extra CLI entries via `extra_cli` mapping in YAML
    extra_cli = cfg.get('extra_cli', {}) or {}
    for k, v in extra_cli.items():
        if v is None:
            continue
        # assume keys are given without leading dashes, e.g. 'policy.some_flag'
        cmd.append(f'--{k}=' + fmt_value(v))

    # fast mode args
    if fast_mode:
        cmd.extend(['--policy.compile_model=false', '--policy.gradient_checkpointing=false'])
    else:
        cmd.extend(['--policy.compile_model=true', '--policy.gradient_checkpointing=true'])

    # LoRA args
    if lora_enabled:
        # Trainer's current config schema does not accept LoRA hyperparameters via CLI.
        # To avoid crashes, do not pass LoRA flags here. Integrate LoRA inside the training code instead.
        pass

    # 仅传递 eval_freq（steps）给训练入口，trainer 按此控制验证频率
    cmd.append(f'--eval_freq={eval_freq}')

    # wandb
    cmd.extend(['--wandb.enable=' + str(wandb_enable).lower()])
    # 不将模型文件保存到 wandb（可在 YAML 中通过 wandb.disable_artifact 配置）
    cmd.append('--wandb.disable_artifact=' + str(wandb_cfg.get('disable_artifact', False)).lower())
    if wandb_notes:
        cmd.append('--wandb.notes=' + wandb_notes)

    # show command
    printable = ' '.join([p if ' ' not in p else '"' + p + '"' for p in cmd])
    print('Accelerate command:')
    print(printable)

    if dry_run:
        print('\nDry run; not executing.')
        sys.exit(0)

    # execute
    ret = subprocess.run(cmd)
    if ret.returncode != 0:
        print(f'Training process exited with code {ret.returncode}')
        sys.exit(ret.returncode)
    print('Training finished successfully.')


if __name__ == '__main__':
    main()
