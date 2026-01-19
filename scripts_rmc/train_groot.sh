#!/bin/bash

# Fail on first error.
set -e

# --- Configuration ---
# Set the number of GPUs to use for training.
NUM_GPUS=2

# Set the path to your local dataset directory.
# IMPORTANT: Change this to the actual path of your dataset.
DATASET_ROOT="/workspace/datasets/transform_topview11251700"
DATASET_ID="$DATASET_ROOT"

# Set the Hugging Face Hub repository ID where your trained model will be pushed.
# IMPORTANT: Replace with your Hugging Face username and a model name.
REPO_ID="local/groot-realman"

# --- Training Parameters ---
# Adjust batch size based on your GPU memory.
BATCH_SIZE=32
# Total number of training steps.
NUM_STEPS=100000
# Frequency for saving model checkpoints.
SAVE_FREQ=5000
# Frequency for logging training metrics.
LOG_FREQ=100

# --- Job Identification ---
# A unique name for the training job, used for the output directory and wandb.
JOB_NAME="groot_finetune_$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="outputs/$JOB_NAME"

# --- Start Training ---
echo "############################################################"
echo "Starting GROOT Fine-tuning Job: $JOB_NAME"
echo "Using $NUM_GPUS GPUs"
echo "Dataset: $DATASET_ROOT"
echo "Output Directory: $OUTPUT_DIR"
echo "Model Repo ID: $REPO_ID"
echo "############################################################"

# Launch the training process using accelerate.
accelerate launch \
  --multi_gpu \
  --num_processes=$NUM_GPUS \
  $(which lerobot-train) \
  --output_dir=$OUTPUT_DIR \
  --save_checkpoint=true \
  --batch_size=$BATCH_SIZE \
  --steps=$NUM_STEPS \
  --save_freq=$SAVE_FREQ \
  --log_freq=$LOG_FREQ \
  --policy.push_to_hub=false \
  --policy.type=groot \
  --policy.repo_id=$REPO_ID \
  --policy.tune_diffusion_model=false \
  --dataset.repo_id=$DATASET_ID \
  --dataset.root=$DATASET_ROOT \
  --wandb.enable=true \
  --wandb.disable_artifact=true \
  --job_name=$JOB_NAME

echo "Training finished for job: $JOB_NAME"