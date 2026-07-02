#!/bin/bash
#SBATCH --account=training2625
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --reservation=cispahack
#SBATCH --cpus-per-task=8
#SBATCH --partition=dc-gpu
#SBATCH --time=00:20:00
#SBATCH --output=output/%j.out
#SBATCH --error=output/%j.err

# Task 2 (MGI) step-1: reconstruct M/N through the RAR tokenizer for the two
# "->G" blocks and write submission/submission.npz.
cd /p/project1/training2625/nordqvist1/cispa-final-hack/task2

# Reuse the owner's MGI venv (torch 2.12+cu130, numpy, pillow). The script adds
# vendor/pydeps (omegaconf) and the vendored maskgit_vqgan.py to sys.path itself.
VENV_PY=/p/scratch/training2625/upadhyay2/SeeWeedZ/MGI/.venv/bin/python

srun "$VENV_PY" reconstruct_to_g.py --out submission/submission.npz
echo "done!"
