import argparse
import time
import numpy as np
import torch
import os

from cs336_basics.model import TransformerLM, cross_entropy, RMSNorm, IdentityNorm, SwiGLU, SiLUFFN
from cs336_basics.optimizer import AdamW, get_lr_cosine_schedule, gradient_clipping
from cs336_basics.data import get_batch, save_checkpoint, load_checkpoint

torch.set_num_threads(4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_data", type=str, default="data/tinystories_train_ids.bin")
    parser.add_argument("--val_data", type=str, default="data/tinystories_valid_ids.bin")
    parser.add_argument("--vocab_size", type=int, default=10000)
    parser.add_argument("--context_length", type=int, default=256)
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--num_heads", type=int, default=16)
    parser.add_argument("--d_ff", type=int, default=1344)
    parser.add_argument("--rope_theta", type=float, default=10000.0)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--total_steps", type=int, default=5000)
    parser.add_argument("--warmup_steps", type=int, default=200)
    parser.add_argument("--max_lr", type=float, default=3e-4)
    parser.add_argument("--min_lr", type=float, default=3e-5)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--eval_interval", type=int, default=200)
    parser.add_argument("--eval_iters", type=int, default=20)
    parser.add_argument("--checkpoint_path", type=str, default="checkpoints/tinystories.pt")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--ablation", type=str, default="none", choices=["none", "no_rmsnorm", "post_norm", "no_rope", "swiglu_ablation"])
    args = parser.parse_args()

    train_data = np.memmap(args.train_data, dtype=np.uint16, mode="r")
    val_data = np.memmap(args.val_data, dtype=np.uint16, mode="r")

    norm_cls = IdentityNorm if args.ablation == "no_rmsnorm" else RMSNorm

    post_norm = args.ablation == "post_norm"

    rope_theta = None if args.ablation == "no_rope" else args.rope_theta

    ffn_cls = SiLUFFN if args.ablation == "swiglu_ablation" else SwiGLU
    d_ff = 4 * args.d_model if args.ablation == "swiglu_ablation" else args.d_ff

    model = TransformerLM(
        vocab_size=args.vocab_size, context_length=args.context_length,
        d_model=args.d_model, num_layers=args.num_layers,
        num_heads=args.num_heads, d_ff=d_ff, theta=rope_theta,
        norm_cls=norm_cls,
        post_norm=post_norm,
        ffn_cls=ffn_cls,
    ).to(args.device)

    optimizer = AdamW(
        model.parameters(), lr=args.max_lr, weight_decay=args.weight_decay,
    )

    def estimate_loss(data, num_batches):
        model.eval()
        losses = []
        with torch.no_grad():
            for _ in range(num_batches):
                x, y = get_batch(data, args.batch_size, args.context_length, args.device)
                logits = model(x)
                loss = cross_entropy(logits.view(-1, args.vocab_size), y.view(-1))
                losses.append(loss.item())
        model.train()
        return sum(losses) / len(losses)

    start_time = time.time()
    for step in range(args.total_steps):
        lr = get_lr_cosine_schedule(
            step, args.max_lr, args.min_lr, args.warmup_steps, args.total_steps
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        x, y = get_batch(train_data, args.batch_size, args.context_length, args.device)
        logits = model(x)
        loss = cross_entropy(logits.view(-1, args.vocab_size), y.view(-1))

        optimizer.zero_grad()
        loss.backward()
        gradient_clipping(model.parameters(), args.max_grad_norm)
        optimizer.step()

        if step % args.eval_interval == 0 or step == args.total_steps - 1:
            train_loss = estimate_loss(train_data, args.eval_iters)
            val_loss = estimate_loss(val_data, args.eval_iters)
            elapsed = time.time() - start_time
            print(f"step {step:5d} | lr {lr:.2e} | train_loss {train_loss:.4f} | val_loss {val_loss:.4f} | {elapsed:.1f}s")

    os.makedirs(os.path.dirname(args.checkpoint_path), exist_ok=True)
    save_checkpoint(model, optimizer, args.total_steps, args.checkpoint_path)
    print(f"saved checkpoint to {args.checkpoint_path}")


if __name__ == "__main__":
    main()

