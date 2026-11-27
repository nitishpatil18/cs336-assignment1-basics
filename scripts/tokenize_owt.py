import numpy as np
import time
from cs336_basics.bpe import Tokenizer

tokenizer = Tokenizer.from_files(
    "data/owt_vocab.pkl", "data/owt_merges.pkl",
    special_tokens=["<|endoftext|>"]
)

for name, in_path, out_path in [
    ("train", "data/owt_train_small.txt", "data/owt_train_ids.bin"),
    ("valid", "data/owt_valid_small.txt", "data/owt_valid_ids.bin"),
]:
    start = time.time()
    with open(in_path, encoding="utf-8") as f:
        ids = list(tokenizer.encode_iterable(f))
    elapsed = time.time() - start
    print(f"{name}: {len(ids)} tokens in {elapsed:.1f}s ({len(ids)/elapsed:.0f} tokens/sec)")
    arr = np.array(ids, dtype=np.uint16)
    arr.tofile(out_path)
    print(f"saved to {out_path}")

    
