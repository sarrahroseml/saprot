import pandas as pd
from typing import List
import subprocess
import sys
import os

viral_family = 'lassa'
input_dir = "/n/groups/marks/projects/viral_plm/models/SaProt/scripts/generating_datasets/data/input"
outdir = f"/n/groups/marks/projects/viral_plm/models/SaProt/scripts/generating_datasets/data/output/{viral_family}"
foldseek_pdb_db = "/n/groups/marks/databases/foldseek/04-11-2025/pdb"
foldseek_af2_db = "/n/groups/marks/databases/foldseek/04-11-2025/alphafold_uniref50"
subprocess.run(f"mkdir -p {outdir}", shell=True, text=True)

pdb_results = f"{input_dir}/lassa_pdb100.m8"
pdb_db = f"{foldseek_pdb_db}/pdb"
pdb_ss_db= f"{foldseek_pdb_db}/pdb_ss"
pdb_h_db =  f"{foldseek_pdb_db}/pdb_h"
subdb_prefix = outdir + "/" + "pdb_afsp_subset"


af_results=f"{input_dir}/LASSA_GP_Carr_afdb_50.m8"
af2_db = f"{foldseek_af2_db}/af2db"
af2_ss_db = f"{foldseek_af2_db}/af2db_ss"
af2_h_db =  f"{foldseek_af2_db}/af2db_h"
subdb_af2_prefix = outdir + "/" + "af2_afsp_subset"

os.environ["PATH"] = "/n/groups/marks/software/foldseek/bin:" + os.environ["PATH"]
subprocess.run("which foldseek", shell=True, text=True)

def generate_foldseek_accession_list(foldseek_file: str, db_type: str) -> List:
    column_names = ['query','target','fident','alnlen','mismatch','gapopen','qstart','qend','tstart','tend','evalue','bits']
    foldseek_df = pd.read_csv(foldseek_file, delimiter = "\t", header=None, names=column_names)
    unfiltered_accession_list = []
    for idx, row in foldseek_df.iterrows():
        identifier = row['target']
        if db_type == 'pdb':
            # Extract chain (everything after the last underscore)
            accession_identifier = identifier.split('.')[0]
            chain_identifier = identifier.split('.')[2].split('_')[1]
            foldseek_accession = accession_identifier + '_' + chain_identifier
        if db_type == 'af': 
            foldseek_accession = identifier    
        unfiltered_accession_list.append(foldseek_accession)
    return unfiltered_accession_list

pdb_unfiltered_accession_list = generate_foldseek_accession_list(pdb_results, 'pdb')
af2_unfiltered_accession_list = generate_foldseek_accession_list(af_results, 'af')
foldseek_pdb_accessions = outdir + '/' + 'foldseek_pdb_accessions.txt'
foldseek_af2_accessions = outdir + '/' + 'foldseek_af2_accessions.txt'

with open(foldseek_pdb_accessions, 'w') as pdb_file:
	pdb_file.write('\n'.join(pdb_unfiltered_accession_list))
with open(foldseek_af2_accessions, 'w') as af_file:
        af_file.write('\n'.join(af2_unfiltered_accession_list)) 

# Generate raw PDB sequences
subprocess.run(f"foldseek createsubdb {foldseek_pdb_accessions} {pdb_db} {subdb_prefix} --id-mode 1", shell=True, text=True)
subprocess.run(f"foldseek convert2fasta {subdb_prefix} {outdir}/raw_pdb_sequences.fasta", shell=True, text=True)


# Generate 3di PDB sequences
subprocess.run(f"ln -s {pdb_db}.lookup {pdb_ss_db}.lookup", shell=True, text=True)
subprocess.run(f"foldseek createsubdb {foldseek_pdb_accessions} {pdb_ss_db} {subdb_prefix}_ss --id-mode 1", shell=True, text=True)
subprocess.run(f"foldseek lndb {pdb_h_db} {outdir}/pdb_afsp_subset_ss_h", shell=True, text=True)
subprocess.run(f"foldseek convert2fasta {subdb_prefix}_ss  {outdir}/3di_pdb_sequences.fasta", shell=True, text=True) 

# Generate fasta file for raw AF2 Sequences
subprocess.run(f"foldseek createsubdb {foldseek_af2_accessions} {af2_db} {subdb_af2_prefix} --id-mode 1", shell=True, text=True)
subprocess.run(f"foldseek convert2fasta {subdb_af2_prefix} {outdir}/raw_af2_sequences.fasta", shell=True, text=True)

# Generate fasta file for 3di AF2 Sequences
subprocess.run(f"ln -s {af2_db}.lookup {af2_ss_db}.lookup", shell=True, text=True)
subprocess.run(f"foldseek createsubdb {foldseek_af2_accessions} {af2_ss_db} {subdb_af2_prefix}_ss --id-mode 1", shell=True, text=True)
subprocess.run(f"foldseek lndb {af2_h_db} {outdir}/af2_afsp_subset_ss_h", shell=True, text=True)
subprocess.run(f"foldseek convert2fasta {subdb_af2_prefix}_ss  {outdir}/3di_af2_sequences.fasta", shell=True, text=True)  
