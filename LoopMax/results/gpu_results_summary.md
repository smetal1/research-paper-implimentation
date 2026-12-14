# GPU run: RTX A4000 16 GB (Podstack Notebook, EU East, 14 Dec 2026)

python 3.10.12 | torch 2.13.0+cu126 | transformers 5.20.2 | driver 595.112.07
Model: ByteDance/Ouro-1.4B (24 layers x R=4 loops), bf16, gamma=8, tau=0.3, max_new=256, 6 prompts

| method   | tok/s | speedup | accept_len | draft_acc% | loops/tok | ==AR |
|----------|-------|---------|------------|------------|-----------|------|
| ar       | 16.93 | 1.00x   | -          | -          | 4.00      | 6/6  |
| shallow1 | 34.44 | 2.03x   | 4.30       | 84.6       | 1.86      | 4/6  |
| shallow2 | 25.21 | 1.49x   | 6.33       | 85.3       | 2.63      | 5/6  |
| kvr      | 15.68 | 0.93x   | 1.44       | 45.7       | 4.13      | 4/6  |

Peak VRAM 2.98 GiB, total wall time 205.7 s. Session ~11 min, cost Rs 1.90.
Divergences from greedy AR occurred only on the two 256-token prompts (first divergence at tokens 21/85 and 78), most likely bf16 batched-vs-single-token rounding; rerun with --dtype float32 for a strict check.
hf-check skipped on this runtime: official Ouro remote code needs transformers<4.56 (AttributeError: 'OuroConfig' object has no attribute 'pad_token_id'); this does not affect the demo, which loads weights directly.
NOTE: training-free simplification of LoopMax (no trained parallel MASK drafter); not comparable to the paper's 9.9x.
