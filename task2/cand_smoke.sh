#!/bin/bash
#SBATCH --account=training2625
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --reservation=cispahack
#SBATCH --cpus-per-task=8
#SBATCH --partition=dc-gpu
#SBATCH --time=00:15:00
#SBATCH --output=output/%j.out
#SBATCH --error=output/%j.err
cd /p/project1/training2625/nordqvist1/cispa-final-hack/task2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VP=/p/scratch/training2625/upadhyay2/SeeWeedZ/MGI/.venv/bin/python
srun "$VP" gen_candidates.py --mode shard --direction nm --classes generated/classes_dummy.npy \
     --start 0 --end 4 --R 2 --chunk 4 --steps 30
echo "SMOKE_GM"; srun "$VP" gen_candidates.py --mode shard --direction gm --classes generated/classes_dummy.npy \
     --start 0 --end 4 --R 2 --chunk 4 --steps 30
echo "done!"
