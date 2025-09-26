#!/bin/bash
#SBATCH --cpus-per-task=2
#SBATCH -p priority 
#SBATCH -t 0:02:00
#SBATCH --mem=20G
#SBATCH --output=/n/groups/marks/projects/viral_plm/models/SaProt/run/logs/saprot_1e06-ddp-%j.out
#SBATCH --error=/n/groups/marks/projects/viral_plm/models/SaProt/run/logs/saprot_1e06-ddp-%j.err
#SBATCH --job-name="saprot6"
echo "hello"
module purge



# 1) Core compiler
module load gcc/14.2.0

# 2) CUDA (after gcc)
module load cuda/12.8

# 3) Conda
module load conda/miniforge3/24.11.3-0

# 4) Initialize conda in this non-interactive shell
conda activate /n/groups/marks/software/anaconda_o2/envs/SaProt

# 5) Any env vars you needs
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128,garbage_collection_threshold:0.6"
export FREEZE_BASE="2"
export MASTER_PORT=$(( 10000 + $RANDOM % 50000 ))


# 6) Launch your training
python scripts/training.py -c config/pretrain/saprot_1e06.yaml
