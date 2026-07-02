#!/bin/bash
#SBATCH --account=training2625
#SBATCH --reservation=cispahack
#SBATCH --partition=dc-gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --job-name=gmass7b
#SBATCH --output=/p/scratch/training2625/upadhyay2/SeeWeedZ/watermark_localization/output/gmass7b_%j.out
#SBATCH --error=/p/scratch/training2625/upadhyay2/SeeWeedZ/watermark_localization/output/gmass7b_%j.err

set -e
cd /p/scratch/training2625/upadhyay2/SeeWeedZ/watermark_localization
source .venv/bin/activate
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

srun python greenmass_cluster.py \
    --data_dir . \
    --out_dir ./greenmass_7b \
    --model Qwen/Qwen2.5-7B-Instruct \
    --revision a09a35458c702b33eeacc393d103063234e8bc28 \
    --splits validation,train,test

echo "GMASS7B DONE"
