import numpy as np
import time
from cs336_basics.bpe import Tokenizer

tokenizer = Tokenizer.from_files(
    "data/tinystories_vocab.pkl", "data/tinystories_merges.pkl",
    special_tokens=["<|endoftext|>"]
)

start = time.time()
with open("data/TinyStoriesV2-GPT4-valid.txt", encoding="utf-8") as f:
    ids = list(tokenizer.encode_iterable(f))
elapsed = time.time() - start

print(f"tokenized {len(ids)} tokens in {elapsed: .1f}s ({len(ids)/elapsed: .0f} token/sec)")
arr = np.array(ids, dtype=np.uint16)
arr.tofile("data/tinystories_valid_ids.bin")
print("saved to data/tinystories_valid_ids.bin")
