#!/bin/bash
#SBATCH --account=training2625
#SBATCH --reservation=cispahack
#SBATCH --partition=dc-gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:40:00
#SBATCH --output=/p/scratch/training2625/upadhyay2/SeeWeedZ/watermark_localization/output/entropy7b_%j.out
#SBATCH --error=/p/scratch/training2625/upadhyay2/SeeWeedZ/watermark_localization/output/entropy7b_%j.err

set -e
cd /p/scratch/training2625/upadhyay2/SeeWeedZ/watermark_localization
source .venv/bin/activate
# model pre-downloaded on the login node into the shared HF cache; load offline
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

srun python entropy_cluster.py \
    --data_dir . \
    --out_dir ./entropy_7b \
    --model Qwen/Qwen2.5-7B-Instruct \
    --revision a09a35458c702b33eeacc393d103063234e8bc28 \
    --splits validation,train,test
echo "SBATCH DONE"
