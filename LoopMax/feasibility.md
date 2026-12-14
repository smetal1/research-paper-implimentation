# Feasibility: MintZero vs LoopMax on a Podstack notebook (single RTX A4000, 16 GB)

Prepared 14 Dec 2026. Everything marked "measured" was actually run; everything else is an estimate.

## Verdict
**LoopMax is the one to implement now.** Its target models (Ouro-1.4B / 2.6B) fit easily in 16 GB, the
core mechanism (shallow-loop drafting on the target's own shared weights + verification that resumes
from saved shallow states) is a per-request decoding algorithm that runs on one GPU, and greedy
verification gives a hard correctness check (output must equal plain greedy decoding). The one piece
that does not fit a notebook is the *trained* parallel MASK drafter (~1.4M regenerated conversations,
8x H200), so the demo is a clearly labelled training-free variant. MintZero's contribution is removing
cross-GPU collectives (peer-GPU one-sided gathers, per-GPU gradient buffers, work stealing between GPUs).
On one GPU there are no collectives to remove, so a single-GPU demo would not test the paper's idea.

## 1. LoopMax (arXiv 2612.11533): faithful vs. simplified

| Paper component | In the demo? | Notes |
|---|---|---|
| Looped target (Ouro, R=4 loops, per-loop KV cache) | Yes, faithful | Re-implemented in plain PyTorch from the official weights. Parity with the official trust_remote_code model checked on CPU: max logit diff 0.0021, 100% argmax agreement on 69 positions, identical 16-token greedy output (measured). |
| Drafter = shallow pass of the target's own backbone | Yes, training-free | 'shallow1'/'shallow2' use the target's first d=1 or 2 loops + LM head as an autoregressive drafter. |
| Drafter reads the target's **final-loop** prefix KV (Eq. 4) | Yes, untrained | 'kvr' method: 1 loop over draft tokens attending to the loop-R cache of the prefix. |
| Trained drafter attention, 16-position bidirectional MASK block, L1+CE loss | **No** | Needs ~1.4M regenerated samples and multi-GPU training (paper: 8x H200). Without training, MASK positions produce noise, so drafting here is token-by-token. |
| Speculative verification: resume loops d+1..R from saved depth-d states, never recompute first d loops | Yes (core idea) | In 'shallow*' the drafting pass *is* the target's first d loops, so verification only runs R-d loops over the whole block. |
| Multi-block extension gated on k shallow matches | No | Possible follow-up. The demo stops drafting adaptively when drafter confidence < tau. |
| Stochastic (rejection-sampling) verification | No | Greedy only. Lossless check = exact token match with greedy AR. |
| Huginn-3.5B target | No | Not needed. Ouro-2.6B also fits in 16 GB (pass --model ByteDance/Ouro-2.6B). |

Model facts checked on Hugging Face (14 Dec 2026): ByteDance/Ouro-1.4B and ByteDance/Ouro-2.6B exist, are
**not gated**, and are **Apache-2.0**. The official code needs trust_remote_code=True, and the README asks for
transformers<4.56 (recommends 4.54.1; it also says a later cache fix addressed >=4.56). **The demo does not
depend on this**: it loads model.safetensors directly and only uses transformers for the GPT-2 tokenizer.
The official model is loaded only for the optional --hf-check.

### Measured locally (CPU, fp32, 8 cores; speeds are CPU speeds, not GPU)
Real Ouro-1.4B, 2 prompts x 48 new tokens, gamma=8, tau=0.3 (log: cpu_real_run.log):

| method | tok/s (CPU) | speedup | mean accept len | loops/token | output == greedy AR |
|---|---|---|---|---|---|
| ar | 1.45 | 1.00x | n/a | 4.00 | 2/2 |
| shallow1 | 2.64 | 1.82x | 5.05 | 2.21 | 2/2 |
| shallow2 | 2.47 | 1.70x | 6.40 | 3.00 | 2/2 |
| kvr (untrained) | 2.10 | 1.44x | 1.88 | 3.42 | 2/2 |

This is a tiny sample (96 tokens per method). It shows that the mechanism works and is lossless. It does not
measure GPU speed. On a GPU, batch-1 decoding is memory-bound, so verifying a block costs about the same as
one token. That should help speculative decoding more than on CPU, but Python and kernel-launch overhead
(about 2,000 small kernels per token) may eat into it. Run it to find out.

### GPU cost / time (estimates)
* Ouro-1.4B bf16 weights about 2.9 GB, plus KV cache under 0.3 GB at default settings. Expected peak VRAM
  about 3.5-4 GB, or about 7 GB with --hf-check, which loads the official model too. Fits the A4000 easily.
* Default run (6 prompts x 256 tokens x 4 methods) should take about 5-10 min including the 2.8 GB
  download. A --time-budget of 600 s stops adding prompts after 10 min.
* A faithful reproduction (trained drafter) needs a multi-GPU node. The paper trains on 8x H200; a
  scaled-down version (e.g. 50-100k regenerated samples, 1.4B target) is plausible on 1-2 A100/H100 80 GB
  over several hours. Main costs: regenerating responses with the target model, plus writing a
  MASK-block training loop with custom attention masks over the cached final-loop KV.

### Risks
* bf16 batched vs. single-token kernels can flip a near-tie argmax, so a speculative output can diverge
  from AR even though the algorithm is exact. The script reports the first divergence and does not hide it.
  Use --dtype float32 for a strict check.
* Training-free acceptance depends on the prompt (repetitive math/code works better). The paper's 9.9x
  comes from a trained drafter, H200s and 2048-token outputs. Expect far less here.
* An eager PyTorch loop without CUDA graphs is overhead-bound at batch 1, which hides some of the gain.

## 2. MintZero (arXiv 2612.15016)
* **Core idea needs >=2 GPUs.** No per-layer All-Gather (one-sided symmetric-memory reads of peers' base
  shards), per-GPU disjoint gradient buffers in host shared memory, an async CPU AdamW, per-session FIFO step
  boundaries, and LPT dispatch with tail-batch stealing *across GPUs*. The evaluation uses 8x H20 with NVLink
  and Qwen3.5-9B / Qwen3.8-27B, FSDP2 baselines and 16K-128K sequences.
* **What one 16 GB GPU could show:** packing several tenants' LoRA adapters into one batch, plus gradient
  offload to the host and an async CPU optimizer, compared with sequential per-tenant PEFT training. That is
  closer to existing multi-LoRA batching work (mLoRA/LoRAFusion) than to MintZero's contribution, and with
  a 0.5-1.5B base model the result would mostly reflect batching efficiency. **I did not write it, because
  it would not test the paper's claims.**
* **Meaningful MintZero experiment on Podstack:** a 2-8 GPU NVLink node (the one-sided gather needs
  PyTorch symmetric memory / NVSHMEM-style peer access, and PCIe-only nodes reduce the benefit), a
  7-9B base model, FSDP2+PEFT as the baseline, and an online multi-tenant arrival trace. Scheduler,
  host optimizer and gather kernel together are a multi-week engineering project, not a notebook cell.
  The official code has no public release link in the paper text.

## Files
* loopmax_demo.py: the demo (run on GPU; --cpu-smoke for a tiny random-weights CPU test)
* run_cell.txt: notebook cells
* tests/hf_parity_check.py: CPU parity test against the official implementation
* cpu_real_run.log / cpu_real_results.json: the local CPU run quoted above
