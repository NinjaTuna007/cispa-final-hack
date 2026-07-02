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

# Task 2 (MGI) step-2: N->M calibrated blend. Phase A signal recon + Phase B
# blend + Phase C variant -> submission/submission_nm.npz.
cd /p/project1/training2625/nordqvist1/cispa-final-hack/task2

VENV_PY=/p/scratch/training2625/upadhyay2/SeeWeedZ/MGI/.venv/bin/python
srun "$VENV_PY" nm_blend.py --out submission/submission_nm.npz
echo "done!"
