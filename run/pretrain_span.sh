#!/bin/bash 
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:3
#SBATCH -p gpu_quad
#SBATCH --qos=gpuquad_qos
#SBATCH -t 8:00:00
#SBATCH --mem=300G
#SBATCH --output=/n/groups/marks/projects/viral_plm/models/SaProt/run/logs/saprot-1e06-span-again-cont-%j.out
#SBATCH --error=/n/groups/marks/projects/viral_plm/models/SaProt/run/logs/saprot-1e06-span-again-cont-%j.err
#SBATCH --job-name="saprot-1e06"


# 1) Core compiler
module load gcc/14.2.0

# 2) CUDA (after gcc)
module load cuda/12.8

# 3) Conda
module load conda/miniforge3/24.11.3-0

# 4) Initialize conda in this non-interactive shell
conda activate /n/groups/marks/software/anaconda_o2/envs/SaProt

# 5) Any env vars you needs
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:32,garbage_collection_threshold:0.6"
export FREEZE_BASE="0"
export MASTER_PORT=$(( 10000 + $RANDOM % 50000 ))
export CKPT_PATH="/n/groups/marks/projects/viral_plm/models/SaProt/weights/lassa_1e06_span_again/epoch=60-valid_loss=4.30.ckpt"

# 6) Launch your training
python scripts/training_span.py -c config/pretrain/saprot_1e06_span.yaml
