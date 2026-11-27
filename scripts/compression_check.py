from cs336_basics.bpe import Tokenizer
import time

ts_tok = Tokenizer.from_files("data/tinystories_vocab.pkl", "data/tinystories_merges.pkl", special_tokens=["<|endoftext|>"])
owt_tok = Tokenizer.from_files("data/owt_vocab.pkl", "data/owt_merges.pkl", special_tokens=["<|endoftext|>"])

def sample_documents(path, n=10):
    with open(path, encoding="utf-8") as f:
        text = f.read(2_000_000)
    docs = text.split("<|endoftext|>")
    return docs[:n]

def compression_ratio(tokenizer, documents):
    total_bytes = 0
    total_tokens = 0
    for doc in documents:
        total_bytes += len(doc.encode("utf-8"))
        total_tokens += len(tokenizer.encode(doc))
    return total_bytes / total_tokens

ts_docs = sample_documents("data/TinyStoriesV2-GPT4-valid.txt")
owt_docs = sample_documents("data/owt_valid.txt")

ts_ratio = compression_ratio(ts_tok, ts_docs)
owt_ratio = compression_ratio(owt_tok, owt_docs)

print("TinyStories tokenizer on TinyStories docs:", ts_ratio, "bytes/token")
print("OWT tokenizer on OWT docs:", owt_ratio, "bytes/token")

cross_ratio = compression_ratio(ts_tok, owt_docs)
print("TinyStories tokenizer on OWT docs:", cross_ratio, "bytes/token")

start = time.time()
for doc in owt_docs:
    ts_tok.encode(doc)
elapsed = time.time() - start

total_bytes = sum(len(doc.encode("utf-8")) for doc in owt_docs)
bytes_per_second = total_bytes / elapsed
print("throughput:", bytes_per_second, "bytes/sec")

piles_bytes = 825 * 1_000_000_000
seconds_needed = piles_bytes / bytes_per_second
hours_needed = seconds_needed / 3600
print("estiated time for 825GB Pile:", hours_needed, "hours")
