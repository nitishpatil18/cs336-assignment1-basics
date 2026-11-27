## unicode1
(a) chr(0) returns the null character, U+0000.
(b) repr() (the >>> echo) shows it explicitly as \x00 so it's visible, but print() calls str() and sends the raw null byte to the terminal, which the terminal doesn't render, so it appears as nothing.
(c) it's a valid character that can be embedded in a string with no error, but since terminals don't display it, "this is a test" + chr(0) + "string" prints as "this is a teststring" with no visible gap, even though the null byte is genuinely present in the string.

## unicode2
(a) UTF-8 encodes "hello! こんにちは!" in 23 bytes vs 28 for UTF-16 and 56 for UTF-32, because ASCII characters take 1 byte in UTF-8 but 2 or 4 bytes (mostly zero padding) in UTF-16/UTF-32. A smaller, denser byte vocabulary is cheaper to train BPE over and produces shorter sequences.
(b) decode_utf8_bytes_to_str_wrong("牛".encode("utf-8")) fails with UnicodeDecodeError, since "牛" encodes to 3 bytes (\xe7\x89\x9b) but the function decodes one byte at a time, incorrectly assuming every character is 1 byte.
(c) bytes([0x80, 0x80]) doesn't decode, since 0x80 (binary 10000000) is a UTF-8 continuation byte and can only follow a valid multi-byte lead byte, it's illegal as the first byte of a sequence.

## train_bpe
Implemented in cs336_basics/bpe.py. Passes all tests: test_train_bpe, test_train_bpe_special_tokens, test_train_bpe_speed.

## train_bpe_tinystories
Trained on TinyStoriesV2-GPT4-train.txt, vocab_size=10000. Took 628.7 seconds (~10.5 min) using the naive (non-parallelized, non-incremental) implementation; well over the ~2min target for an optimized version, room to add multiprocessing on pre-tokenization and incremental pair-count updates. Longest token: b' accomplishment' (15 chars including leading space), which makes sense for a children's-stories corpus where common longer words get merged into single tokens.

Profiling (cProfile on the smaller valid set, vocab_size=2000) shows merge_word dominates: 22.85M calls, 21.6s cumulative out of 39.7s total, since every merge iteration rescans every word in the corpus even though most words don't contain the merged pair. count_pairs is the second cost, 7.5s across 1743 calls, one full re-count of all pairs per merge. The fix (not yet implemented) is the incremental update the handout describes: only rescan words containing the merged pair, and update pair counts incrementally instead of recomputing from scratch each iteration.

## tokenizer (encode/decode)
Implemented in cs336_basics/bpe.py (Tokenizer class). 23/25 tests pass (2 skipped: rlimit-based memory tests, Linux-only). Verified round-trip on TinyStories validation sample and against tiktoken reference.

## train_bpe optimization
Added incremental pair-count updates (reverse index from pair -> set of words containing it), replacing the naive full-corpus rescan on every merge. Verified against owt_valid.txt (277M, vocab_size=1000): 419.6s -> 47.7s, ~8.8x speedup. All existing tests (train_bpe, tokenizer) still pass after the change, no correctness regression.

## train_bpe_expts_owt
Note: full OWT train file is 11G; a naive full run OOM'd this machine (16GB RAM) even after the incremental-update optimization, due to the memory overhead of the pair-to-words reverse index at that scale. Trained instead on a 95MB prefix sample of owt_train.txt, vocab_size=32000. Took 622.1s (~10.4 min). Longest token: b'\xe2\x80\xa6' x16, the UTF-8 bytes for '…' (ellipsis) repeated 16 times, i.e. BPE merged a long run of literal "......" characters common in scraped web text into one token.

Compared to TinyStories (longest token: ' accomplishment', a real word), OWT's longest token reflects noisier, more repetitive web-text patterns rather than vocabulary richness. This makes sense given TinyStories is clean, generated children's stories with simple prose, while OWT is real scraped internet text with formatting artifacts, repeated punctuation, and less consistent structure.

## tokenizer_experiments
(a) Compression ratios (bytes/token) on 10 sampled documents, each tokenizer on its own domain:
- TinyStories tokenizer (vocab_size=10000) on TinyStories docs: 4.01 bytes/token
- OWT tokenizer (vocab_size=32000) on OWT docs: 4.50 bytes/token
OWT's tokenizer compresses better, consistent with its larger vocabulary giving it more room to learn longer merges.

(b) Cross-domain: TinyStories tokenizer on OWT documents: 3.40 bytes/token, down from 4.01 on its own domain. Confirms the tokenizer is domain-specific: TinyStories' vocab was learned from simple children's-story text, so it lacks the merges needed to efficiently compress OWT's more varied real-world vocabulary and punctuation, forcing more, shorter tokens per document.

(c) Throughput: ~10,055 bytes/sec measured on OWT docs with the TinyStories tokenizer. Estimated time to tokenize the full Pile (825GB): ~22,792 hours (~950 days). This is impractically slow for production use; the bottleneck is the same class of inefficiency as train_bpe's original naive version, encode_word rescans the full merges list (32,000 entries) for every word on every pass, rather than using a targeted lookup. A production tokenizer would need this optimized (e.g. a rank/priority lookup for merges instead of linear scan) to be usable at this scale.

(d) uint16 is the appropriate choice for serialized token IDs. uint8 (0-255) is too small, both vocab sizes (10,000 and 32,000) exceed it, so token IDs couldn't be represented. uint16 (0-65,535) comfortably covers both vocab sizes while using only 2 bytes per token. uint32 would also work (range up to ~4.3 billion) but wastes memory, at 4 bytes per token it's double the storage cost for no benefit, since actual vocab sizes never approach uint32's range. uint16 gives enough headroom without wasting space.

## transformer_accounting (GPT-2 XL config: d_model=1600, num_layers=48, num_heads=25, d_ff=4288, vocab_size=50257, context_length=1024)

(a) Parameters: 1,640,297,600 (~1.64B). Per transformer block: 30,822,400 (4 attention matrices at 1600×1600 = 10,240,000; 3 SwiGLU matrices at ~1600×4288 = 20,582,400), ×48 layers = 1,479,475,200, plus token embedding (50257×1600) and lm_head (1600×50257) at 80,411,200 each = 160,822,400. Total 1,640,297,600 parameters, requiring 6.11 GiB at fp32 (4 bytes/param).

(b) FLOPs for one forward pass (context_length=1024): 3,516,769,894,400 (~3.52e12). Per-block breakdown: Q+K+V projections 15,728,640,000; QK^T (25 heads) 3,355,443,200; attention×V (25 heads) 3,355,443,200; output projection 5,242,880,000; SwiGLU (W1+W3+W2) 42,152,755,200 — block total 69,835,161,600. ×48 layers = 3,352,087,756,800, plus lm_head projection (1024×1600×50257) 164,682,137,600. Total 3,516,769,894,400 FLOPs.

(c) SwiGLU dominates: 60.36% of FLOPs in a single transformer block, vs. 22.52% for Q/K/V projections, 7.51% for the output projection, and only 9.60% combined for the two attention matmuls (QK^T + attention×V). At this scale and context length, the feed-forward network is the compute bottleneck, not attention.

(d) Repeating this analysis for GPT-2 small/medium/large (varying num_layers, d_model, num_heads) would not change the qualitative picture: since d_ff ≈ 8/3 × d_model holds across all GPT-2 sizes, the ratio of SwiGLU FLOPs to attention-projection FLOPs stays roughly constant regardless of model size. SwiGLU remains the dominant component at every GPT-2 scale, not just XL.

(e) Increasing context_length from 1,024 to 16,384 (16x) changes the picture substantially. QK^T and attention×V both scale quadratically with sequence length (each has two seq_len factors), while every other matmul (Q/K/V/O projections, SwiGLU) scales linearly (one seq_len factor). Splitting the per-block FLOPs into linear-scaling (63,124,275,200) and quadratic-scaling (6,710,886,400) components and scaling by 16x and 256x respectively gives a new block total of 2,727,975,321,600, of which attention's share is ~63.0% — up from 9.6% at context_length=1024. At long context lengths, attention becomes the dominant compute cost rather than the feed-forward network, which is the direct motivation behind attention-efficiency work like FlashAttention and sparse/linear attention variants.

## learning_rate (Section 7.2.2)
Trained on the low-resource CPU config (batch_size=32, context_length=256, d_model=512, num_layers=4, num_heads=16, d_ff=1344, total_steps=5000, ~41M tokens processed), using a 20MB downsampled prefix of TinyStories-train (tokenized with the vocab_size=10000 tokenizer from Section 2) rather than the full 2.1G training file, for tractable CPU training time.

Final metrics at step 4999: train_loss 1.4705, val_loss 2.0145 (handout's low-resource target: val_loss ≤2.00, essentially met). Total wall-clock time ~2h38min on an M5 MacBook Air (CPU), with per-step time drifting from ~1.5s to ~2.0s over the run due to thermal throttling on the fanless chassis.

Loss curve: train loss decreased smoothly throughout (9.27→1.47). Val loss decreased sharply for the first ~3000 steps (9.27→2.02) then plateaued and began oscillating in a 2.02-2.09 band for the remaining ~2000 steps, while train loss kept improving. This train/val divergence is the expected signature of overfitting on the 20MB downsampled corpus, the model has enough capacity and update steps to start fitting patterns specific to that smaller sample rather than continuing to learn generalizable structure it would need a larger corpus to keep improving on.

Sample generation (prompt "Once upon a time", temperature=0.8, top_p=0.9):
"Once upon a time, there was a little boy named Tim. Tim liked to play with his toys all day. One day, he found a big box in his room. It was a present. Tim was very happy. Tim wanted to open the present. He tried to open the present again. This time, he slipped. But the box did not open. Tim was sad. He wanted his toys to be clean. Tim tried to open the box. He pushed it open. But the box was too big for him. They tried again and again. This time, they worked together. Tim learned that it is important to ask for help when he is sick."

The output is locally fluent and grammatically correct throughout, with a consistent named character and a recognizable simple-narrative structure typical of the TinyStories genre, and the model correctly emitted <|endoftext|> to end the story rather than running to the token limit. It shows some global incoherence (references to a second attempt that doesn't match the story so far, an ending that doesn't connect to the preceding events), consistent with the visible overfitting and the model's small scale (4 layers) and limited training data.

Loss curve plot saved as loss_curve.png, showing the train/val divergence described above.

## generate (Section 6, decoding)
Generated with the trained TinyStories checkpoint (step 4999, val_loss 2.0145), prompt "Once upon a time", temperature=0.8, top_p=0.9, max_new_tokens=300. Output naturally terminated at the model's own <|endoftext|> token after 159 generated tokens (163 total including prompt), satisfying the length requirement per the handout ("at least 256 tokens... or until the first <|endoftext|> token").

Text:
"Once upon a time, there was a little boy named Tim. Tim had a big sack. He liked to play in the sack. One day, he found a wet toy. He was sad because he did not know how to play with it. Tim asked his friend, Sam, to help him. Sam said, "I will help you use the sack to fix the sack." They looked for a small toy for the sack. They looked everywhere. They could not find the sack. Then, Tim had an idea. He said, "Let's use the sack to help us open the sack." They found a long stick and used it to make a toy for the sack. They worked together to fix the sack. Tim was happy and learned to help, even when something unexpected happens."

Fluency: locally coherent throughout, grammatically correct, consistent character names and a stable simple-narrative arc (problem introduced, friend enlisted, problem resolved, moral stated), typical of the TinyStories genre. The model correctly emitted <|endoftext|> to end the story rather than running past a natural stopping point, indicating it learned the corpus's document-boundary convention, not just word-level fluency.

Two factors affecting output quality:
1. Model scale: 4 layers / d_model=512 is small relative to the 17M-parameter reference config the handout describes for TinyStories; limited capacity caps how much long-range plot consistency the model can track (the story does show some repetition, e.g. "the sack" reused as the central object rather than more elaborated objects/events).
2. Training data size: the model was trained on a 20MB downsampled prefix of TinyStories rather than the full 2.1G file, for CPU-time reasons. This directly caused the overfitting visible in the loss curve (val loss plateauing around step 3200 while train loss kept falling), and likely narrows the diversity of scenarios/vocabulary the model draws on at generation time relative to a model trained on the full corpus.

## batch_size_experiment
Compared batch sizes {1, 8, 32, 64} at fixed total_steps=1000, warmup_steps=40, eval_interval=40, max_lr=3e-4 (fixed rather than retuned per batch size, to isolate batch size as the sole variable). Same architecture as the main TinyStories run (d_model=512, num_layers=4, num_heads=16, d_ff=1344, context_length=256).

| batch_size | wall-clock time | final train_loss | final val_loss |
|---|---|---|---|
| 1   | 99.6s   | 3.4953 | 3.5173 |
| 8   | 442.5s  | 2.8088 | 2.8559 |
| 32  | 2653.9s | 2.4652 | 2.5221 |
| 64  | 6276.6s | 2.3026 | 2.3994 |

Findings: larger batch sizes give lower loss at the same step count, since each gradient estimate is less noisy and represents a better average of the training signal. This came at a steep compute cost: batch_size=64 took ~63x longer than batch_size=1 for 1000 steps, while only improving val_loss by ~1.12 (a ~32% relative reduction). Returns were clearly diminishing: doubling batch size from 32->64 improved val_loss by only 0.12, versus a 0.33 improvement going from 8->32 and a 0.66 improvement going from 1->8, despite each doubling costing roughly the same multiplicative increase in compute. This matches the expected batch-size tradeoff: small batches are cheap per step but noisy and slow to converge in wall-clock terms; large batches converge faster per step but are increasingly compute-expensive, with the marginal benefit shrinking as batch size grows. An attempted batch_size=128 run (4x the baseline) caused system memory pressure and instability on the 16GB test machine and was not completed, itself a relevant finding about the practical memory scaling of batch size on constrained hardware.

## experiment_log (Section 7.1)

All experiments below trained a TransformerLM with d_model=512, num_layers=4, num_heads=16, d_ff=1344, context_length=256, vocab_size=10000 (Section 2's TinyStories tokenizer), on a 16GB M5 MacBook Air, CPU-only, unless otherwise noted. Training corpus was a 20MB downsampled prefix of TinyStories-train (not the full 2.1G file) for CPU-tractable run times; validation was the full TinyStories-valid.

1. **Main run (learning_rate, Section 7.2.2)**: batch_size=32, total_steps=5000, warmup_steps=200, max_lr=3e-4, min_lr=3e-5, weight_decay=0.1, gradient clipping at max_norm=1.0. Completed in ~2h38min. Final train_loss 1.4705, val_loss 2.0145 (handout target: val_loss <=2.00, essentially met). Val loss dropped sharply for the first ~3000 steps then plateaued/oscillated in a 2.02-2.09 band while train loss kept falling, an overfitting signature attributed to the small downsampled training corpus. See loss_curve.png.

2. **Generation check (generate, Section 6)**: sampled from the trained checkpoint, temperature=0.8, top_p=0.9. Output was locally fluent and grammatically correct with consistent characters and TinyStories-typical narrative structure, correctly terminating on <|endoftext|>. See full sample and fluency analysis under the `generate` entry above.

3. **Batch size sweep (batch_size_experiment, Section 7.2)**: fixed total_steps=1000, warmup_steps=40, max_lr=3e-4 (unchanged across all runs, isolating batch size as the only variable), swept batch_size in {1, 8, 32, 64}. Results: val_loss 3.52 (bs=1, 100s) -> 2.86 (bs=8, 443s) -> 2.52 (bs=32, 2654s) -> 2.40 (bs=64, 6277s). Clear diminishing returns: each doubling of batch size cost roughly proportionally more compute while yielding a shrinking loss improvement. An attempted batch_size=128 run (4x baseline) caused repeated system memory pressure and hangs on the 16GB machine and was abandoned after three failed attempts; this is itself a relevant finding about memory scaling with batch size on constrained hardware.

4. **Infrastructure fixes made during the batch size sweep**: identified and fixed a real inefficiency in MultiHeadSelfAttention.forward, the causal mask was being rebuilt from scratch on every forward call rather than cached, wasteful since it never changes for a fixed context_length during training. Added a per-seq_len cache. Also experimented with torch.set_num_threads(8) to use more CPU cores, but reverted to the default (4) after observing it worsened thermal throttling and system responsiveness rather than improving throughput. All 13 tests in test_model.py re-verified passing after the mask-caching change, confirming no behavior change.

Remaining planned experiments (ablations, main_experiment on OpenWebText, optional leaderboard) are logged separately as they are completed.

## layer_norm_ablation (Section 7.3, Ablation 1)
Removed all RMSNorm layers from the transformer block and final output norm (replaced with an identity no-op via a norm_cls parameter added to TransformerBlock/TransformerLM), retrained at the same architecture and hyperparameters as the batch_size=32 baseline (d_model=512, num_layers=4, num_heads=16, d_ff=1344, total_steps=1000, warmup_steps=40, max_lr=3e-4, unchanged, gradient clipping still active at max_norm=1.0).

Step 0 loss was 16.68 (train) / 16.35 (val), well above both the RMSNorm baseline's step-0 loss (~9.24) and above ln(10000)~9.21 (random-guessing baseline over the vocabulary) -- indicating the untrained no-norm model starts in an actively poorly-scaled, overconfident state, consistent with RMSNorm's role in keeping activation magnitudes controlled.

Despite this, training recovered: loss decreased steadily and stably for the full 1000 steps with no divergence or NaN. Final loss (train 2.3842, val 2.5062) was marginally better than the RMSNorm baseline (train 2.4652, val 2.5221) at the same step count, and the run completed ~27% faster (1933s vs 2654s), since RMSNorm's per-layer normalization computation adds real overhead across 4 layers x 1000 steps.

This does not straightforwardly confirm RMSNorm's expected benefit at this scale. A likely explanation: gradient clipping (max_norm=1.0, active in both runs) may already absorb much of the instability RMSNorm is meant to prevent, and the run is short (1000 steps) and small-scale (4 layers) relative to where normalization's benefits are typically most visible in the literature -- longer runs or deeper networks may show a clearer gap. The clearest, unambiguous effect observed was on initialization: without RMSNorm, the model starts from a substantially worse, near-degenerate loss before training brings it back down.

## pre_norm_ablation (Section 7.3, Ablation 2)
Modified TransformerBlock to support post-norm (RMSNorm applied after each sublayer + residual, per y = RMSNorm(x + Sublayer(x)), rather than pre-norm's y = x + Sublayer(RMSNorm(x))), toggled via a post_norm flag threaded through TransformerBlock and TransformerLM. Trained at the same architecture/hyperparameters as the batch_size=32 baseline (1000 steps, warmup 40, max_lr=3e-4, gradient clipping active).

Results at step 999: train_loss 2.4190, val_loss 2.4983, in 2386.1s. Compared to the pre-norm baseline (train 2.4652, val 2.5221, 2654s) and the no-RMSNorm ablation (train 2.3842, val 2.5062, 1933s).

Post-norm showed no instability at this scale: step 0 loss was 9.2482, near the random-guessing baseline (unlike the no-RMSNorm ablation's pathological 16.68 start), and training converged smoothly throughout with no divergence. It in fact achieved the lowest val_loss of the three variants tested, contrary to the conventional wisdom the handout cites, that pre-norm was adopted as the field's consensus specifically because post-norm training is harder to stabilize.

A plausible reconciliation: post-norm's known instability is typically reported in much deeper networks (the original transformer paper's instability reports, and subsequent pre-norm literature, generally concern models with many more layers than the 4-layer network used here) and over much longer training runs than this experiment's 1000 steps. At this small scale and short duration, the difference between pre- and post-norm placement may simply not have had enough depth or training time to manifest. This is a useful negative result: it suggests pre-norm's benefit is not universal across all scales, and is worth re-testing at greater depth if compute allows.

## no_pos_emb (Section 7.3, Ablation 3, NoPE)
Removed RoPE by passing theta=None into TransformerLM (existing None-check in MultiHeadSelfAttention already skips rotary embedding construction and application when theta is None; no model.py changes needed). Same 1000-step protocol as prior ablations.

Results at step 999: train_loss 2.7645, val_loss 2.8199, 2056.5s. Compared to the RoPE baseline (train 2.4652, val 2.5221) and the other ablations (no_rmsnorm: val 2.5062; post_norm: val 2.4983), NoPE is clearly the worst performer, ~0.30 higher val_loss than the baseline.

Unlike no_rmsnorm's unstable step-0 start, NoPE showed smooth, stable convergence throughout with no divergence, just a persistently higher loss at every step. This matches the handout's framing: decoder-only causal transformers can in theory infer relative position from the causal mask's structure alone, but empirically this is a materially weaker signal than explicit rotary position information, at least at this model scale and training budget.

## swiglu_ablation (Section 7.3, Ablation 4)
Replaced SwiGLU (gated: W2(SiLU(W1x) * W3x), 3 weight matrices, d_ff~1344) with an ungated SiLUFFN (W2(SiLU(W1x)), 2 weight matrices, d_ff=4*d_model=2048 per handout, to roughly match parameter count). Same 1000-step protocol.

Results at step 999: train_loss 2.5757, val_loss 2.6241, 2035.5s. Compared to SwiGLU baseline (train 2.4652, val 2.5221), ungated SiLU is worse by ~0.10 val_loss, consistent with SwiGLU's gating mechanism providing a real, if modest, benefit at this scale, matching Shazeer 2020's original finding. No instability observed; smooth convergence throughout, similar to the other stable ablations (post_norm, no_rope).

Ranking of all four ablations by final val_loss (lower is better): post_norm (2.4983) < no_rmsnorm (2.5062) < baseline (2.5221) < swiglu_ablation/SiLU (2.6241) < no_rope (2.8199). The two components with the clearest negative impact when removed were RoPE (largest gap) and SwiGLU's gating (second largest); RMSNorm and pre-norm placement showed no clear benefit at this small scale/short training budget, an interesting negative result discussed further in their respective ablation sections above.

## main_experiment (Section 7.4, OpenWebText)
Trained the same architecture and total_steps as the TinyStories batch_size=32 baseline (d_model=512, num_layers=4, num_heads=16, d_ff=1344, 1000 steps, warmup 40, max_lr=3e-4), on a small OWT sample (5MB train text -> 1,140,151 tokens, 3MB valid text -> 678,552 tokens, tokenized with the Section 2 OWT tokenizer, vocab_size=32000).

Loss comparison at step 999:
- TinyStories: train 2.4652, val 2.5221
- OpenWebText: train 4.9143, val 6.0449

OWT losses are much higher and, critically, interpreted differently: OWT's vocab_size (32000) is 3.2x TinyStories' (10000), so the random-guessing baseline itself differs (ln(32000)=10.37 vs ln(10000)=9.21) -- OWT losses cannot be compared to TinyStories losses at face value, only the gap each closed relative to its own random baseline is comparable (TinyStories closed ~6.8 nats, OWT closed ~4.3 nats from a smaller total token count).

More significant: OWT shows severe overfitting starting almost immediately. Train loss fell continuously through step 999 (10.39->4.91), while val loss plateaued by ~step 280 (6.32) and barely moved for the remaining ~700 steps (final 6.04), a train/val gap far larger and earlier than any TinyStories run.

Generated text (prompt "The president said", temperature=0.8, top_p=0.9, 300 tokens, did not hit <|endoftext|>):
"The president said a higher team at the Interior government's presidential nomination. This is one of the most listed the government in the political policy, sending the draw to the EU. "The team was expected to consider his personal life as the company's tenure as she did. Not so many years ago, the airline was not to be as no matter what the truth was on, it was in the final relationship of the Holocaust on the world. "So, we came about the students that time we were trying to open this year." "Maybe we have to see," said Friday. "The even are over," she said in a river trident in the Holy Gra. "I'm not a large right. "It was the best, not just because it was the great tax of the way and they had not raised the next week..."

Fluency is markedly worse than the TinyStories output: individual phrases are locally plausible (news-register vocabulary, quoted dialogue, topical nouns like "EU", "presidential nomination", "tax") but sentences frequently fail to parse grammatically ("a higher team at the Interior government's presidential nomination", "The even are over") and the text has no coherent topic or narrative thread, jumping between unrelated subjects sentence to sentence.

Why OWT quality is worse despite identical architecture and compute budget:
1. Vocabulary/domain complexity: OWT is real scraped web text spanning arbitrary topics, registers, and factual content with a 3.2x larger vocabulary, versus TinyStories' deliberately simple, repetitive children's-story language and narrow domain. The same model capacity has far more to learn per token.
2. Data volume: the OWT sample (1.14M train tokens) is less than a quarter of the TinyStories training sample (4.86M tokens) used for the main run, giving the model far fewer examples to generalize from, directly producing the severe, early overfitting seen in the loss curve.
3. Combined effect: a harder task with less data, at the same step budget, leaves the model well short of the token exposure needed to produce OWT-quality coherent prose, unlike TinyStories, where the constrained genre and larger relative data made strong local and global coherence achievable at this same scale.

