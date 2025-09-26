import lmdb, json
LMDB_PATH="/home/sarrah/deborah/viralplm/LMDB/lassa/lassa_train"
# Open the database
env = lmdb.open(LMDB_PATH, readonly=True, lock=False)

# Every read/write in LMDB begins inside a transaction
with env.begin() as txn:
# total number of records under the key "length"
    length = int(txn.get(b"length").decode())
    for idx in range(length):
    
	  # Builds keys, encodes to bytes and gets corresponding value
        raw = txn.get(str(idx).encode())
        if raw is None:
            print(f"[MISSING] key={idx} has no value")
        else:
            try:
            # Parse the bytes to see if valid json 
                _ = json.loads(raw)
            except Exception as e:
                print(f"[BAD JSON] at key={idx}: {e}")
