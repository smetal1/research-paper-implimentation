[![Run on Podstack](https://podstack.ai/badge/open-in-podstack.svg)](https://podstack.ai/open/github/smetal1/loopmax-podstack-demo/blob/main/loopmax_demo.ipynb)

# LoopMax-lite on Podstack Notebooks

A training-free demo of the core idea in [LoopMax: Aggressive Speculative Decoding for Looped Transformers](https://arxiv.org/abs/2612.11533) (Haiquan Lu, Zigeng Chen, Xinchao Wang, NUS), run on ByteDance's **Ouro-1.4B** looped model (Apache-2.0) in a Podstack Notebook with one RTX A4000 (16 GB).

Ouro applies the same 24-layer stack R=4 times ("loops"). In this demo, `shallow1` / `shallow2` draft tokens with the target's own first d=1 or d=2 loops. Verification then resumes only loops d+1..R over the whole draft block, so the first d loops are never recomputed. `kvr` uses LoopMax-style drafter attention that reads the target's final-loop prefix KV cache, with untrained weights. **This is not the paper's trained parallel MASK drafter**, which needs about 1.4M regenerated conversations on 8x H200. The numbers below are therefore not comparable to the paper's 9.9x average speedup.

## GPU results: RTX A4000 16 GB (Podstack Notebook, EU East, 14 Dec 2026)

python 3.10.12 | torch 2.13.0+cu126 | transformers 5.20.2 | driver 595.112.07
Model: ByteDance/Ouro-1.4B (24 layers x R=4 loops), bf16, gamma=8, tau=0.3, max_new=256, 6 prompts

| method | tok/s | speedup | accept_len | draft_acc% | loops/tok | ==AR |
|---|---|---|---|---|---|---|
| ar | 16.93 | 1.00x | - | - | 4.00 | 6/6 |
| shallow1 | 34.44 | 2.03x | 4.30 | 84.6 | 1.86 | 4/6 |
| shallow2 | 25.21 | 1.49x | 6.33 | 85.3 | 2.63 | 5/6 |
| kvr | 15.68 | 0.93x | 1.44 | 45.7 | 4.13 | 4/6 |

- Peak VRAM 2.98 GiB, total wall time 205.7 s. The session took about 11 min and cost Rs 1.90.
- Speculative outputs diverged from greedy AR only on the two 256-token prompts (first divergence at tokens 21/85 and 78). This is most likely bf16 rounding differences between batched and single-token passes. Rerun with `--dtype float32` for a strict check.
- The hf-check was skipped on this runtime because the official Ouro remote code needs transformers<4.56 (`AttributeError: 'OuroConfig' object has no attribute 'pad_token_id'`). The demo itself is not affected, since it loads the weights directly.
- `accept_len` is the number of tokens committed per verification round (accepted drafts + 1 target token). `loops/tok` is the number of single-loop passes per generated token. `==AR` counts the prompts whose output matched plain greedy decoding exactly.

Full summary: [results/gpu_results_summary.md](results/gpu_results_summary.md)

![Results table on the RTX A4000](media/results-a4000.png)

## CPU run (before the GPU run)

The real Ouro-1.4B was also run on CPU (fp32, 8 cores, 2 prompts x 48 new tokens). Every method matched greedy AR on 2/2 prompts: ar 1.45 tok/s, shallow1 2.64 tok/s (1.82x), shallow2 2.47 tok/s (1.70x), kvr 2.10 tok/s (1.44x). These are CPU speeds from a tiny sample. They show that the mechanism works, not GPU performance. See [results/cpu_real_run.log](results/cpu_real_run.log) and [results/cpu_real_results.json](results/cpu_real_results.json). [tests/hf_parity_check.py](tests/hf_parity_check.py) checks the re-implemented forward pass against the official Ouro implementation on CPU.

## Which paper is feasible on one GPU?

**LoopMax is feasible on a single 16 GB GPU.** Ouro-1.4B/2.6B fit easily, the core mechanism is a per-request decoding algorithm, and greedy verification gives an exact correctness check. Only the trained drafter is out of reach for a notebook.
**MintZero** ([arXiv 2612.15016](https://arxiv.org/abs/2612.15016)) gets its gains from removing cross-GPU collectives, so a single-GPU demo would not test its idea. A meaningful test needs a 2-8 GPU NVLink node, a 7-9B base model and weeks of engineering.
Details: [feasibility.md](feasibility.md).

## Session recording

Screen recording of the Podstack notebook session (about 4 min; it starts partway through, at the benchmark part of the session):
[media/loopmax-notebook-session.mp4](media/loopmax-notebook-session.mp4)

## How to run

**On Podstack:** click the **Run on Podstack** badge at the top. It opens `loopmax_demo.ipynb` in Podstack Notebooks. Connect a GPU runtime (e.g. RTX A4000) and run the cells top to bottom.

> The repo is private, so the badge and the notebook's download of `loopmax_demo.py` from `raw.githubusercontent.com` only work for accounts that can access the repo, or once the repo is public. Otherwise, upload `loopmax_demo.py` to the notebook's working directory.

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

The script installs missing dependencies (safetensors, huggingface_hub, transformers) itself and downloads the model weights on first run. It writes `loopmax_results.json`.

### Podstack 120 s cell timeout

Podstack notebook cells currently time out after about 120 s (HTTP 524 from the proxy). The notebook then loses the cell output while the process keeps running. The default benchmark takes longer than that, so `loopmax_demo.ipynb` starts the script in the background with `python -u loopmax_demo.py > run.log 2>&1` and follows `run.log` with a separate, short "check progress" cell that you re-run until it prints `finished`. From a cell you can also check with `!tail -n 40 run.log`.

## Files

| File | What it is |
|---|---|
| `loopmax_demo.ipynb` | Notebook to run top to bottom on Podstack |
| `loopmax_demo.py` | The demo script |
| `feasibility.md` | LoopMax vs MintZero feasibility analysis |
| `tests/hf_parity_check.py` | CPU parity check against official Ouro |
| `results/` | GPU summary, CPU results and log |
| `media/` | Session recording (MP4) and results screenshot |

## Credits

- **LoopMax** paper: Haiquan Lu, Zigeng Chen, Xinchao Wang (National University of Singapore), [arXiv 2612.11533](https://arxiv.org/abs/2612.11533).
- **Ouro** models: ByteDance, [ByteDance/Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B), Apache-2.0.
- MintZero: [arXiv 2612.15016](https://arxiv.org/abs/2612.15016) (feasibility comparison only).
