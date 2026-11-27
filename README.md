# CS336 Assignment 1: Transformer LM from Scratch

Stanford CS336 Assignment 1. Everything is built from scratch in PyTorch: BPE tokenizer, Transformer language model, optimizer, training loop, and text generation.

## What is implemented

- BPE tokenizer: training, encode, decode, streaming encode
- Transformer LM: Linear, Embedding, RMSNorm, SwiGLU, RoPE, causal multi-head attention, pre-norm blocks
- Training: cross-entropy, AdamW, cosine LR schedule with warmup, gradient clipping
- Data loading with memmap, checkpointing, top-p sampling

## Results

- Tests: 46 of 48 pass, 2 skipped
- BPE training speedup: 8.8x after switching to an incremental pair-count index
- TinyStories model: d_model 512, 4 layers, 16 heads, d_ff 1344, context 256, vocab 10,000, 5,000 steps
- Experiments run: batch size, 4 architecture ablations (no RMSNorm, post-norm, no RoPE, SiLU instead of SwiGLU), OpenWebText run
- Full numbers and analysis are in `writeup.md`

## Layout

- `cs336_basics/`: tokenizer, model, optimizer, data, generation
- `train.py`: training script
- `generate_sample.py`: sample text from a checkpoint
- `scripts/`: tokenization and helper scripts
- `logs/`: training logs for every experiment
- `writeup.md`, `writeup.pdf`: assignment writeup

## Run

    uv run pytest
    uv run python train.py --device cpu

Data and checkpoints are not in the repo because of size.
