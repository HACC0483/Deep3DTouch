# scripts_rmc

本目录收纳一组常用训练、评估与工具脚本，方便在仓库根目录或容器内直接运行。

## 目录说明

包含脚本：

- `train_diffusion.sh` — Diffusion policy 训练入口，使用 `accelerate`（自动选择空闲 GPU、计算 steps/save/eval 频率）。
- `train_smolvla.sh` — SmolVLA 训练脚本（Accelerate 支持）。
- `train_pi05.sh` — PI05 训练脚本（Accelerate 支持）。
- `train_act.sh` — ACT 训练脚本（支持本地自采数据集，支持 `--gpu_ids` / `--gpu_num` 参数）。
- `train_groot.sh` — GROOT 类/大模型训练脚本。
- `eval_libero.sh` — 在 LIBERO 仿真环境（含 EGL 无头）运行评估的辅助脚本。
- `bench_diffusion_io.sh` — 用于测试/基准 Diffusion 输入输出和 IO 性能的小脚本。
- `run_container_all_cams.sh` — 在容器中按多摄像头运行/采集的 helper 脚本。
- `resume.sh` — 训练恢复/检查点示例脚本。
- `visualize_diffusion_attention.py` — 可视化脚本：载入训练好的 `diffusion` policy 的 `rgb_encoder`，对视频帧生成空间 attention 热力图；支持单帧、多帧、按 `episode_index` 批量处理，以及三摄像头输出。

---

## 快速使用

训练（示例）：

```bash
# 在仓库根目录运行
bash scripts_rmc/train_diffusion.sh --gpu_num=1
```

可视化（单帧、单摄像头，CPU）：

```bash
python3 scripts_rmc/visualize_diffusion_attention.py \
  --model_dir outputs/diffusion_training_20251209_231526/best_diffusion_117000steps/pretrained_model \
  --video_file /absolute/path/to/datasets/transform_topview20251207/videos/observation.images.topview_camera/chunk-000/file-000.mp4 \
  --camera observation.images.topview_camera \
  --frames 0 30 60 \
  --out_dir outputs/visualization_diffusion \
  --device cpu
```

使用 GPU（指定 GPU 0）：

```bash
CUDA_VISIBLE_DEVICES=0 python3 scripts_rmc/visualize_diffusion_attention.py \
  --model_dir /absolute/path/to/pretrained_model \
  --video_file /absolute/path/to/video.mp4 \
  --frames 0 1 2 \
  --out_dir outputs/visualization_diffusion \
  --device cuda
```

按整条 episode 批量为三摄像头生成热力图（脚本会根据 `--video_file` 推断数据集根并读取 `data/*.parquet` 中的 `episode_index`/`frame_index`）：

```bash
CUDA_VISIBLE_DEVICES=0 python3 scripts_rmc/visualize_diffusion_attention.py \
  --model_dir /absolute/path/to/pretrained_model \
  --video_file /absolute/path/to/topview/chunk-000/file-000.mp4 \
  --all_cameras \
  --episode_index 0 \
  --out_dir outputs/visualization_diffusion_ep0 \
  --device cuda
```

输出文件会写入 `--out_dir`，命名示例： `ep0_chunk-000_file-000_left_camera_frame_0.png`。

---

## 依赖

- 训练脚本依赖项目的 Python 环境（参见根目录的 `requirements-*.txt` / `pyproject.toml`）。
- 可视化脚本额外依赖：
  - `torch`, `torchvision`, `matplotlib`, `safetensors`。
  - 若使用 `--episode_index`，需要 `pandas`（读取 `data/*.parquet`）。

安装示例：

```bash
pip install -r requirements.in
pip install matplotlib safetensors pandas
```

---

## 注意事项

- 路径建议使用**绝对路径**，尤其在容器中或当前工作目录不是仓库根时。
- 若要强制使用特定 GPU，请先设置 `CUDA_VISIBLE_DEVICES`。