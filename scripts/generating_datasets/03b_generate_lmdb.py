import numpy as np
import subprocess
import os
import lmdb
import tqdm
import json
from Bio import SeqIO
from tqdm import tqdm
import random

def dump_lmdb(data_dict, lmdb_dir, verbose=True):
    _10TB = 10995116277760
    _1TB = 1099511627776
    _1GB = 1073741824
    os.makedirs(lmdb_dir, exist_ok=True)

    # open lmdb
    env = lmdb.open(lmdb_dir, map_size=_10TB)

    with env.begin(write=True) as operator:
        operator.put('length'.encode(), str(len(data_dict)).encode())

        if verbose:
            iter_dict = tqdm(data_dict.items(), desc="Dumping data...")
        else:
            iter_dict = data_dict.items()

        for k, v in iter_dict:
            operator.put(key=str(k).encode('utf-8'), value=json.dumps(v).encode('utf-8'))

    env.close()

def generate_datadict_from_foldseek_results(raw_seq_file: str, struc_seq_file: str, db_type: str = 'pdb', train_dict_of_dicts = {}, val_dict_of_dicts = {}, train_i: int = 0, val_i: int = 0, outdir: str = None, 
                                                viral_family = None ):

    struc_seq_dict = SeqIO.index(struc_seq_file, 'fasta')

    if db_type == 'af2': 
        af2_accessions_file  =  outdir + "/deduplicated_raw_af2_accessions.txt"
        plddt_file =  outdir + "/plddt.fasta"
        foldcomp_afdb_uniprot_v4_db = "/n/groups/marks/databases/foldcomp/afdb_uniprot_v4"

        subprocess.run(f"mmseqs createsubdb --subdb-mode 0 --id-mode 1 {af2_accessions_file} {foldcomp_afdb_uniprot_v4_db} {outdir}/foldcomp_afdb_subset", 
                    shell = True, text = True)
        
        subprocess.run(f"foldcomp extract --plddt --id-list {af2_accessions_file} {outdir}/foldcomp_afdb_subset {plddt_file}", 
                    shell=True, text = True)
    
        plddt_dict = SeqIO.index(plddt_file, 'fasta')

    all_ids = [record.id for record in SeqIO.parse(raw_seq_file, "fasta")]
    random.seed(42)
    val_frac = 0.1
    num_val_ids = int(len(all_ids) * val_frac)
    val_ids = set(random.sample(all_ids, num_val_ids ))
        

    for record in SeqIO.parse(raw_seq_file, "fasta"):
        # Access information about each record

        accession_id = record.id
        raw_seq = record.seq 
        structural_seq = struc_seq_dict[accession_id].seq
        plddt_threshold = 7

        if db_type == 'af2': 
            plddt_accession = str(accession_id) + '.cif.gz'
            plddt_string=str(plddt_dict[plddt_accession].seq)
            plddts = np.array([int(ch) for ch in plddt_string], dtype=float)
            
            assert len(plddts) == len(structural_seq), f"Length mismatch: {len(plddts)} != {len(structural_seq)}"
            
            # broadcasting the scalar
           # broadcasting the scalar
            # np.where gives indices of True entires -> (idx_array,)
            indices = np.where(plddts < plddt_threshold)[0] 
            np_seq = np.array(list(structural_seq))
            np_seq[indices] = "#"
            structural_seq = "".join(np_seq)
            print(accession_id)
            print(structural_seq)
            print("-" * 20) # Separator for clarity

        combined_seq = "".join(["".join(pair) for pair in zip(raw_seq, structural_seq.lower())])
        

        data_dict = {"description":accession_id, "seq":combined_seq}
        if accession_id in val_ids:
            val_dict_of_dicts[val_i] = data_dict
            val_i += 1
        else: 
            train_dict_of_dicts[train_i] = data_dict
            train_i += 1
        
    if db_type == 'af2': 
        plddt_dict.close()
    struc_seq_dict.close()

    return train_i, val_i

viral_family = 'lassa'
outdir = f"/n/groups/marks/projects/viral_plm/models/SaProt/scripts/generating_datasets/data/output/{viral_family}"


deduplicated_pdb_raw_seq_file = outdir + "/deduplicated_raw_pdb_sequences.fasta"
deduplicated_af2_raw_seq_file = outdir + "/deduplicated_raw_af2_sequences.fasta"

deduplicated_af2_accessions_file  =  outdir + "/deduplicated_raw_af2_accessions.txt"
deduplicated_pdb_accessions_file  =  outdir + "/deduplicated_raw_pdb_accessions.txt"

af2_struc_seq_file = outdir + "/3di_af2_sequences.fasta"
pdb_struc_seq_file = outdir + "/3di_pdb_sequences.fasta"


train_dict_of_dicts = {}
val_dict_of_dicts = { }

next_train_index, next_val_index = generate_datadict_from_foldseek_results(deduplicated_pdb_raw_seq_file, pdb_struc_seq_file, 'pdb',  train_dict_of_dicts, val_dict_of_dicts )
generate_datadict_from_foldseek_results(deduplicated_af2_raw_seq_file, af2_struc_seq_file, 'af2',  train_dict_of_dicts, val_dict_of_dicts, next_train_index, next_val_index, outdir )

lmdb_dir = "/n/groups/marks/projects/viral_plm/models/SaProt/LMDB"
lmdb_train_path =  f"{lmdb_dir}/train"
lmdb_val_path =  f"{lmdb_dir}/val"

subprocess.run(f"mkdir -p {lmdb_train_path}", shell=True, text=True)
subprocess.run(f"mkdir -p {lmdb_val_path}", shell=True, text=True)


dump_lmdb(train_dict_of_dicts,lmdb_train_path)
dump_lmdb(val_dict_of_dicts, lmdb_val_path)

