#!/bin/bash
#SBATCH --account=training2625
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --reservation=cispahack
#SBATCH --cpus-per-task=32
#SBATCH --partition=dc-gpu
#SBATCH --time=00:30:00
#SBATCH --output=output/%j.out
#SBATCH --error=output/%j.err
cd /p/project1/training2625/nordqvist1/cispa-final-hack/task2
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=32
srun vendor/clfenv/bin/python clf_classes.py --batch 100
echo "done!"
