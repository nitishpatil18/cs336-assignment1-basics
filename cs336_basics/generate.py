import torch
from cs336_basics.model import softmax

def top_p_sample(probs, top_p):
    sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
    cumulative = torch.cumsum(sorted_probs, dim=-1)

    cutoff_mask = cumulative <= top_p
    shifted = torch.zeros_like(cutoff_mask)
    shifted[..., 0] = True
    shifted[..., 1:] = cutoff_mask[..., :-1]

    sorted_probs = torch.where(shifted, sorted_probs, torch.zeros_like(sorted_probs))
    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)

    sampled_sorted_idx = torch.multinomial(sorted_probs, num_samples=1)
    return sorted_idx.gather(-1, sampled_sorted_idx)

def generate(model, prompt_ids, max_new_tokens, context_length, temperature=1.0, top_p=1.0, eos_token_id=None):
    model.eval()
    token_ids = list(prompt_ids)

    with torch.no_grad():
        for _ in range(max_new_tokens):
            input_ids = token_ids[-context_length:]
            input_tensor = torch.tensor([input_ids])

            logits = model(input_tensor)
            last_logits = logits[0, -1, :]

            probs = softmax(last_logits / temperature, dim=-1)
            next_id = top_p_sample(probs, top_p).item()

            token_ids.append(next_id)

            if eos_token_id is not None and next_id == eos_token_id:
                break

    return token_ids

