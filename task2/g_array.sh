#!/bin/bash
#SBATCH --account=training2625
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --reservation=cispahack
#SBATCH --cpus-per-task=8
#SBATCH --partition=dc-gpu
#SBATCH --time=00:40:00
#SBATCH --output=output/%A_%a.out
#SBATCH --error=output/%A_%a.err
#SBATCH --array=0-11

# Task 2 (MGI) step-4: sharded G->M / G->N attack across 12 GPUs.
# tasks 0..5 = gm (pure Stage-1 escape); tasks 6..11 = gn (escape + lower Δ).
cd /p/project1/training2625/nordqvist1/cispa-final-hack/task2

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VENV_PY=/p/scratch/training2625/upadhyay2/SeeWeedZ/MGI/.venv/bin/python

K=6; SHARD=50
TID=$SLURM_ARRAY_TASK_ID
if [ "$TID" -lt "$K" ]; then WHICH=gm; IDX=$TID; else WHICH=gn; IDX=$((TID - K)); fi
START=$((IDX * SHARD)); END=$((START + SHARD))

echo "array task $TID -> $WHICH [$START:$END]"
if [ "$WHICH" = "gm" ]; then
  # G->M: escape Stage 1 + HOLD Δ up (raising L_A drags Δ down -> could fall to N).
  srun "$VENV_PY" g_attack.py --mode shard --which gm --start "$START" --end "$END" \
       --chunk 8 --steps 200 --eps 0.14 --w-rec 1.0 --lam-mse 0.3 --w-delta 0.1 \
       --la-target 5.0 --delta-lo 22.0 --thresh 14.0
else
  # G->N: escape + push Δ down (cooperative -> easy).
  srun "$VENV_PY" g_attack.py --mode shard --which gn --start "$START" --end "$END" \
       --chunk 8 --steps 180 --eps 0.15 --w-rec 1.0 --lam-mse 0.3 --w-delta 0.1 \
       --la-target 5.0 --delta-hi 5.0 --thresh 14.0
fi
echo "done!"
