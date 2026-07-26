#!/bin/bash
#SBATCH --container-image ghcr.io\#efe-docker-container/default:latest
#SBATCH --container-mounts /home/efe-mantaroglu:/mnt/efe-mantaroglu,/storage/datasets:/storage/datasets,/comp04-storage:/comp04-storage
#SBATCH --gpus=1
#SBATCH --cpus-per-gpu=10
#SBATCH --mem-per-gpu=24G
#SBATCH --job-name=Multi-Tx

cd /mnt/efe-mantaroglu/multi-tx
# Source the configuration file
source configs/config.env
export WANDB_API_KEY=$WANDB_API_KEY
wandb login

python src/modular_trainer_multihead.py "$@"
