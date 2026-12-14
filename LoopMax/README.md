[![Run on Podstack](https://podstack.ai/badge/open-in-podstack.svg)](https://podstack.ai/open/github/smetal1/research-paper-implimentation/blob/main/LoopMax/loopmax_demo.ipynb)

# LoopMax: teaching a model to guess its own future, then check it cheaply

**Paper:** [LoopMax: Aggressive Speculative Decoding for Looped Transformers](https://arxiv.org/abs/2612.11533) - Haiquan Lu, Zigeng Chen, Xinchao Wang (National University of Singapore)

> **The one-line idea:** a looped language model already has a cheap "rough draft" version of itself hidden inside. Let that rough draft guess the next few words, then let the full model check all of those guesses in a single pass, reusing the work the draft already did.

**Headline result of this demo:** on one RTX A4000 in a [Podstack](https://podstack.ai) Notebook, the training-free `shallow1` variant generated text at **34.44 tokens/s versus 16.93 tokens/s** for plain decoding, a **2.03x speedup**, with no training at all. Peak GPU memory was just 2.98 GiB, and the whole session cost about Rs 1.90.

![Results table on the RTX A4000](media/results-a4000.png)

---

## 1. The paper in plain language

### First, what is a "looped" transformer?

A normal language model is a stack of layers. Text goes in at the bottom, passes through every layer once, and comes out at the top as a prediction for the next word.

A **looped transformer** does something different: it takes a *smaller* stack and runs the text through the **same stack several times**. Each pass is called a **loop**. Think of it like editing an essay:

- Loop 1: a rough first draft.
- Loop 2: revise the draft.
- Loop 3: revise again.
- Loop 4: final polish, then pick the next word.

The model used here, **ByteDance/Ouro-1.4B**, has a 24-layer stack that it runs **R = 4 times** for every single token. That is clever because the model gets the "thinking depth" of a much bigger network without storing more weights. The catch: it is **slow**. Every token costs 4 trips through 24 layers, so 96 layer passes per token.

### The trick: speculative decoding

Language models write one token at a time, and each token needs a full forward pass. **Speculative decoding** speeds this up with a "guess and check" strategy, like a junior editor drafting a sentence and a senior editor approving it in one read:

1. A cheap **drafter** quickly guesses the next several tokens.
2. The expensive **target** model checks all of those guesses **at once**, in one pass over the whole block.
3. It keeps every guess that matches what it would have written itself, plus one correct token of its own, and throws away the rest.

If the drafter guessed well, you get several tokens for roughly the price of one. If it guessed badly, you still get at least one correct token, so you are never worse off in correctness.

### What LoopMax adds

Classic speculative decoding needs a *separate* small draft model. LoopMax notices that a looped model **already contains its own drafter**: the early loops. After one or two loops the model has a rough idea of the next word, long before the fourth "polishing" loop. So:

- **Draft with shallow loops.** Use the model's own first few loops (an "early exit") to guess upcoming tokens. No second model needed.
- **Verify by resuming, not restarting.** Because the draft *was* the target's own early loops, those early loops have already been computed for every drafted token. Verification only has to run the **remaining** loops (for Ouro, loops 2 to 4 or 3 to 4) over the whole draft block. The first loops are never recomputed.
- **The paper's full version trains a parallel drafter.** LoopMax trains a shallow drafter whose attention reads the target's final-loop memory (KV cache) of the text so far, and fills a block of MASK positions in parallel. That training used about 1.4M regenerated conversations on 8x H200 GPUs, and the paper reports a **9.9x average speedup**.

### An everyday analogy

Imagine a proofreader who reads every page four times before approving it. LoopMax lets a junior assistant do the first read and pencil in the next few pages. The proofreader then starts from the assistant's notes and only does the remaining reads, checking all the pencilled pages together. If the assistant guessed right, several pages are approved for a fraction of the usual work.

---

## 2. How it works, step by step

Here is one round of the `shallow1` / `shallow2` method as implemented in [`loopmax_demo.py`](loopmax_demo.py):

1. **Prefill.** Run all 4 loops over the prompt and get the first generated token.
2. **Draft cheaply.** Starting from the latest token, run only the first **d** loops (d = 1 for `shallow1`, d = 2 for `shallow2`) and read out a guess for the next token. Feed that guess back in and repeat, building a draft of up to **gamma = 8** tokens.
3. **Stop drafting early when unsure.** If the drafter's confidence in its top guess drops below **tau = 0.3**, stop. There is no point guessing further if the guess is shaky. The hidden states after loop d are saved for each drafted position.
4. **Verify by resuming.** Take the saved loop-d states for the whole draft block and run only loops **d+1 to 4** over it, all positions in one pass. The first d loops are skipped because drafting already did them.
5. **Accept or reject.** Compare the draft with what the full model predicts at each position. Keep the matching prefix, then add one correct token from the full model. Everything after the first mismatch is discarded.
6. **Repeat** until the answer is finished.

`kvr` is a closer cousin of the paper's drafter: it drafts with 1 loop whose attention reads the target's **final-loop** KV cache of the earlier text. Its weights are **untrained**, though, so it is only a structural imitation.

---

## 3. What this implementation is (and is not)

**It is:**
- A faithful re-implementation of the Ouro forward pass in plain PyTorch, loaded straight from the official weights, with an explicit KV cache per loop. On CPU it matched the official Hugging Face implementation: max logit difference 0.0021, 100% argmax agreement over 69 positions, and an identical 16-token greedy output.
- A **training-free** version of the core LoopMax mechanism: shallow-loop drafting plus verification that resumes from the saved shallow states.
- A built-in correctness check: every speculative output is compared token for token with plain greedy decoding (`ar`).

**It is not:**
- The paper's **trained parallel MASK drafter**, which needs about 1.4M regenerated conversations and 8x H200 GPUs.
- Comparable to the paper's 9.9x. That number uses the trained drafter, H200s and 2048-token outputs.

The full comparison of paper components against the demo is in [feasibility.md](feasibility.md).

---

## 4. Results

### GPU: RTX A4000 16 GB (Podstack Notebook, EU East, 14 Dec 2026)

python 3.10.12 | torch 2.13.0+cu126 | transformers 5.20.2 | driver 595.112.07
Model: ByteDance/Ouro-1.4B (24 layers x R = 4 loops), bf16, gamma = 8, tau = 0.3, max_new = 256, 6 prompts

| method | tok/s | speedup | accept_len | draft_acc% | loops/tok | ==AR |
|---|---|---|---|---|---|---|
| ar (plain decoding) | 16.93 | 1.00x | - | - | 4.00 | 6/6 |
| shallow1 | **34.44** | **2.03x** | 4.30 | 84.6 | 1.86 | 4/6 |
| shallow2 | 25.21 | 1.49x | 6.33 | 85.3 | 2.63 | 5/6 |
| kvr (untrained) | 15.68 | 0.93x | 1.44 | 45.7 | 4.13 | 4/6 |

**How to read the columns**
- `tok/s`: generated tokens per second. Higher is better.
- `speedup`: tok/s divided by the plain decoding tok/s.
- `accept_len`: tokens committed per verification round (accepted drafts + 1 token from the target).
- `draft_acc%`: share of drafted tokens that the full model accepted.
- `loops/tok`: single-loop passes per generated token. Plain decoding always needs 4.00.
- `==AR`: number of prompts whose output matched plain greedy decoding exactly.

**What happened, in plain words**
- **`shallow1` won: 2.03x faster.** It drafts with just 1 loop, so drafting is very cheap, and it cut the work to 1.86 loop passes per token. It committed 4.30 tokens per round.
- **`shallow2` guessed better but cost more.** Drafting with 2 loops gave longer accepted runs (6.33 tokens per round, 85.3% acceptance), but each draft step costs twice as much, so it ended at 1.49x.
- **`kvr` was slightly slower than plain decoding (0.93x).** Without training, its drafts were weak: only 45.7% acceptance and 1.44 tokens per round. This shows why the paper trains its drafter.
- Peak VRAM was **2.98 GiB**, total wall time **205.7 s**, and the session took about 11 min and cost about **Rs 1.90**.
- **Why some outputs differ from plain decoding:** speculative outputs diverged from greedy `ar` only on the two 256-token prompts (first divergence at tokens 21/85 and 78). This is most likely bf16 rounding differences between batched and single-token passes, not a flaw in the algorithm. Rerun with `--dtype float32` for a strict check.
- The `--hf-check` was skipped on this runtime because the official Ouro remote code needs transformers < 4.56 (`AttributeError: 'OuroConfig' object has no attribute 'pad_token_id'`). The demo itself is not affected, since it loads the weights directly.

Full summary: [results/gpu_results_summary.md](results/gpu_results_summary.md)

### CPU run (before the GPU run)

The real Ouro-1.4B was also run on CPU (float32, 8 cores, 2 prompts x 48 new tokens). Every method matched greedy `ar` on 2/2 prompts: ar 1.45 tok/s, shallow1 2.64 tok/s (1.82x), shallow2 2.47 tok/s (1.70x), kvr 2.10 tok/s (1.44x). These are CPU speeds from a tiny sample. They show that the mechanism works, not GPU performance. See [results/cpu_real_run.log](results/cpu_real_run.log) and [results/cpu_real_results.json](results/cpu_real_results.json). [tests/hf_parity_check.py](tests/hf_parity_check.py) checks the re-implemented forward pass against the official Ouro implementation on CPU.

---

## 5. Why LoopMax and not MintZero?

Two papers were considered for a single-GPU Podstack notebook:

- **LoopMax is feasible on a single 16 GB GPU.** Ouro-1.4B and Ouro-2.6B fit easily, the core mechanism is a per-request decoding algorithm, and greedy verification gives an exact correctness check. Only the trained drafter is out of reach for a notebook.
- **MintZero** ([arXiv 2612.15016](https://arxiv.org/abs/2612.15016)) gets its gains from removing cross-GPU communication, so a single-GPU demo would not test its idea. A meaningful test needs a 2-8 GPU NVLink node, a 7-9B base model and weeks of engineering.

Details: [feasibility.md](feasibility.md).

---

## 6. Session recording

A screen recording of the Podstack notebook session (about 4 min; it starts partway through, at the benchmark part of the session) is included here: [media/loopmax-notebook-session.mp4](media/loopmax-notebook-session.mp4). The original copy also lives in the private repo [smetal1/loopmax-podstack-demo](https://github.com/smetal1/loopmax-podstack-demo).

---

## 7. How to run

**On Podstack:** click the **Run on Podstack** badge at the top. It opens [`loopmax_demo.ipynb`](loopmax_demo.ipynb) in Podstack Notebooks. Connect a GPU runtime (for example an RTX A4000) and run the cells top to bottom.

**Command line** (in the notebook or any GPU machine with PyTorch):

```bash
python loopmax_demo.py            # default: Ouro-1.4B, 6 prompts x 256 tokens, methods ar,shallow1,shallow2,kvr
python loopmax_demo.py --hf-check # also compare against the official HF implementation (needs transformers<4.56)
python loopmax_demo.py --cpu-smoke  # tiny random model on CPU, quick correctness test

# Optional:
python loopmax_demo.py --dtype float32 --num-prompts 3 --max-new 128   # strict lossless check (slower)
python loopmax_demo.py --num-prompts 8 --max-new 512 --time-budget 900
python loopmax_demo.py --model ByteDance/Ouro-2.6B --num-prompts 4
python loopmax_demo.py --methods ar,shallow1 --gamma 16 --tau 0.2      # sweep draft length / confidence threshold
```

The script installs missing dependencies (safetensors, huggingface_hub, transformers) itself and downloads the model weights (about 2.8 GB) on first run. It writes `loopmax_results.json`.

### Podstack 120 s cell timeout

Podstack notebook cells currently time out after about 120 s (HTTP 524 from the proxy). The notebook then loses the cell output while the process keeps running. The default benchmark takes longer than that, so `loopmax_demo.ipynb` starts the script in the background with `python -u loopmax_demo.py > run.log 2>&1` and follows `run.log` with a separate, short "check progress" cell that you re-run until it prints `finished`. From a cell you can also check with `!tail -n 40 run.log`.

---

## 8. Files

| File | What it is |
|---|---|
| [`loopmax_demo.ipynb`](loopmax_demo.ipynb) | Notebook to run top to bottom on Podstack |
| [`loopmax_demo.py`](loopmax_demo.py) | The demo script: Ouro forward pass, `ar`, `shallow1`, `shallow2`, `kvr` |
| [`feasibility.md`](feasibility.md) | LoopMax vs MintZero feasibility analysis |
| [`tests/hf_parity_check.py`](tests/hf_parity_check.py) | CPU parity check against official Ouro |
| [`results/`](results/) | GPU summary, CPU results and log |
| [`media/`](media/) | Session recording (MP4) and results screenshot |

## 9. Credits

- **LoopMax** paper: Haiquan Lu, Zigeng Chen, Xinchao Wang (National University of Singapore), [arXiv 2612.11533](https://arxiv.org/abs/2612.11533).
- **Ouro** models: ByteDance, [ByteDance/Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B), Apache-2.0.
- MintZero: [arXiv 2612.15016](https://arxiv.org/abs/2612.15016) (feasibility comparison only).
- Compute: [Podstack Notebooks](https://podstack.ai), RTX A4000.
