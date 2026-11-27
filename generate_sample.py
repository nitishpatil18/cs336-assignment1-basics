import torch
from cs336_basics.model import TransformerLM
from cs336_basics.optimizer import AdamW
from cs336_basics.data import load_checkpoint
from cs336_basics.bpe import Tokenizer
from cs336_basics.generate import generate

tokenizer = Tokenizer.from_files(
    "data/owt_vocab.pkl", "data/owt_merges.pkl",
    special_tokens=["<|endoftext|>"]
)

model = TransformerLM(
    vocab_size=32000, context_length=256, d_model=512,
    num_layers=4, num_heads=16, d_ff=1344, theta=10000.0,
)
optimizer = AdamW(model.parameters())
load_checkpoint("checkpoints/owt.pt", model, optimizer)
model.eval()

prompt = "The president said"
prompt_ids = tokenizer.encode(prompt)

eos_id = tokenizer.byte_to_id["<|endoftext|>".encode("utf-8")]

output_ids = generate(
    model, prompt_ids, max_new_tokens=300, context_length=256,
    temperature=0.8, top_p=0.9, eos_token_id=eos_id,
)

print(f"[{len(output_ids)} total tokens, {len(output_ids) - len(prompt_ids)} generated]")
print(tokenizer.decode(output_ids))

