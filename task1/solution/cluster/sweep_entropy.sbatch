#!/bin/bash
#SBATCH --account=training2625
#SBATCH --reservation=cispahack
#SBATCH --partition=dc-gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --job-name=wm_sweep
#SBATCH --output=/p/scratch/training2625/upadhyay2/SeeWeedZ/watermark_localization/output/sweep_%j.out
#SBATCH --error=/p/scratch/training2625/upadhyay2/SeeWeedZ/watermark_localization/output/sweep_%j.err

set -e
cd /p/scratch/training2625/upadhyay2/SeeWeedZ/watermark_localization
source .venv/bin/activate
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

# Full hyperparameter sweep (GPU-free, ~10-20 min)
srun python sweep_entropy.py \
    --data_dir . \
    --out /p/scratch/training2625/upadhyay2/SeeWeedZ/watermark_localization/sweep_results.json

echo "SWEEP DONE"
