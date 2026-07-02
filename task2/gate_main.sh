#!/bin/bash
#SBATCH --account=training2625
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --reservation=cispahack
#SBATCH --cpus-per-task=8
#SBATCH --partition=dc-gpu
#SBATCH --time=01:00:00
#SBATCH --output=output/%j.out
#SBATCH --error=output/%j.err

# Task 2 (MGI) step-3: RAR-Delta feasibility gate (does the generator's
# membership signal separate M from N?).
cd /p/project1/training2625/nordqvist1/cispa-final-hack/task2

VENV_PY=/p/scratch/training2625/upadhyay2/SeeWeedZ/MGI/.venv/bin/python
srun "$VENV_PY" rar_delta_gate.py --per-class 60
echo "done!"
