#!/usr/bin/env bash 
source ~/miniforge3/etc/profile.d/conda.sh
conda activate foldcomp_env
python /n/groups/marks/projects/viral_plm/models/SaProt/scripts/generating_datasets/03b_generate_lmdb.py
