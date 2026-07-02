#!/bin/bash
#SBATCH --account=training2625
#SBATCH --reservation=cispahack
#SBATCH --partition=dc-gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --job-name=topk7b
#SBATCH --output=/p/scratch/training2625/upadhyay2/SeeWeedZ/watermark_localization/output/topk7b_%j.out
#SBATCH --error=/p/scratch/training2625/upadhyay2/SeeWeedZ/watermark_localization/output/topk7b_%j.err

set -e
cd /p/scratch/training2625/upadhyay2/SeeWeedZ/watermark_localization
source .venv/bin/activate
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

srun python topk_cluster.py \
    --data_dir . \
    --out_dir ./topk_7b \
    --model Qwen/Qwen2.5-7B-Instruct \
    --revision a09a35458c702b33eeacc393d103063234e8bc28 \
    --splits validation,train,test --k 40

echo "TOPK7B DONE"
