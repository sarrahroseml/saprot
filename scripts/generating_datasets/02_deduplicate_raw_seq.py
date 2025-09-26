
import hashlib
from Bio import SeqIO


viral_family = 'lassa'
outdir = f"/n/groups/marks/projects/viral_plm/models/SaProt/scripts/generating_datasets/data/output/{viral_family}"
pdb_raw_seq_file = outdir + "/raw_pdb_sequences.fasta"
af2_raw_seq_file = outdir + "/raw_af2_sequences.fasta"

deduplicated_pdb_raw_seq_file = outdir + "/deduplicated_raw_pdb_sequences.fasta"
deduplicated_af2_raw_seq_file = outdir + "/deduplicated_raw_af2_sequences.fasta"

deduplicated_af2_accessions_file  =  outdir + "/deduplicated_raw_af2_accessions.txt"
deduplicated_pdb_accessions_file  =  outdir + "/deduplicated_raw_pdb_accessions.txt"



def generate_valid_records(raw_sequence_file, deduplicated_pdb_accessions_file_path):
    seen_hashes = set()
    with open(deduplicated_pdb_accessions_file_path, 'w') as my_file:
        for record in SeqIO.parse(raw_sequence_file, "fasta"):
            raw_seq = str(record.seq)
            # Encode string to bytes
            seq_bytes = raw_seq.encode('utf-8')
            # Create a SHA256 hash object
            sha256_object = hashlib.sha256()
            # Update the hash object with the data
            sha256_object.update(seq_bytes)
            # Get the hexadecimal digest
            hex_hash = sha256_object.hexdigest()
            if hex_hash in seen_hashes:
                continue
            else:
                my_file.write(str(record.id) + '\n')
                seen_hashes.add(hex_hash)
                yield record


def deduplicate_raw_seqs(raw_sequence_file, output_file, deduplicated_accessions_file_path):
    SeqIO.write(generate_valid_records(raw_sequence_file, deduplicated_accessions_file_path), output_file, "fasta")


deduplicate_raw_seqs(pdb_raw_seq_file, deduplicated_pdb_raw_seq_file, deduplicated_pdb_accessions_file)
deduplicate_raw_seqs(af2_raw_seq_file, deduplicated_af2_raw_seq_file, deduplicated_af2_accessions_file)
                                                                                                      
