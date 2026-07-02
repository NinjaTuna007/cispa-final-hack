#!/bin/bash
#SBATCH --account=training2625
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --reservation=cispahack
#SBATCH --cpus-per-task=8
#SBATCH --partition=dc-gpu
#SBATCH --time=01:30:00
#SBATCH --output=output/%A_%a.out
#SBATCH --error=output/%A_%a.err
#SBATCH --array=0-23%12
cd /p/project1/training2625/nordqvist1/cispa-final-hack/task2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VP=/p/scratch/training2625/upadhyay2/SeeWeedZ/MGI/.venv/bin/python
DIRS=(gm gn)
DI=$((SLURM_ARRAY_TASK_ID / 12)); SH=$((SLURM_ARRAY_TASK_ID % 12))
DIR=${DIRS[$DI]}; S=$((SH*25)); E=$((S+25))
echo "task $SLURM_ARRAY_TASK_ID -> $DIR [$S:$E]"
srun "$VP" gen_candidates.py --mode shard --direction "$DIR" --classes generated/clf_top5.npy \
     --start "$S" --end "$E" --R 6 --seed 0 --eps 0.12 --lr 0.02 --mse-lambda 1.0 --steps 160 --chunk 8
echo "done!"
