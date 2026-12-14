#!/usr/bin/env python3
"""
LoopMax-lite demo: training-free self-speculative decoding for a looped transformer (Ouro).

Paper: "LoopMax: Aggressive Speculative Decoding for Looped Transformers" (arXiv 2612.11533).

WHAT THIS IS (read before quoting any number):
  * Target model: ByteDance/Ouro-1.4B (Apache-2.0, not gated). Ouro applies the same 24-layer
    stack R=4 times ("loops"); every loop has its own KV cache.
  * The paper's drafter is a *trained* shallow (1-loop) pass with re-learned attention that fills
    15 MASK positions in parallel. Training it needs ~1.4M regenerated conversations on 8x H200,
    so it is NOT reproduced here. MASK-parallel drafting is meaningless without that training.
  * Instead we run training-free simplifications that keep LoopMax's structural ideas:
      ar        : plain greedy autoregressive decoding, all R loops per token (baseline).
      shallow1  : draft token-by-token with the target's own first d=1 loop (early-exit readout),
                  then verification RESUMES loops d+1..R over the whole draft block in one pass,
                  reusing the loop-1 states/KV computed while drafting (LoopMax Sec. 4.2 idea:
                  the first d loops are never recomputed). Cost per round ~ n*d + (R-d) loops.
      shallow2  : same with d=2.
      kvr       : LoopMax-style drafter attention (Sec. 4.1, Eq. 4): a 1-loop pass whose prefix
                  keys/values are the target's FINAL-loop (loop R) cache, untrained weights,
                  drafting autoregressively; verification runs all R loops on the block.
    Drafting stops early when the drafter's top-1 probability < --tau (adaptive length).
  * Greedy verification is lossless in exact arithmetic; we check that every speculative output
    matches the greedy AR output token-for-token (bf16 kernels for batched vs. single-token
    passes can differ in the last bits, so rare divergences are reported, not hidden).
  * The model forward is re-implemented in ~100 lines of plain PyTorch with an explicit per-loop
    KV cache, loading the official safetensors weights. --hf-check compares it against the
    official trust_remote_code implementation on one prompt.

Usage (Podstack notebook cell):   !python loopmax_demo.py
Local CPU smoke test (tiny random model, no download):   python loopmax_demo.py --cpu-smoke
"""
import argparse, importlib, json, math, os, subprocess, sys, time


def ensure_deps(need_tokenizer=True):
    pkgs = {"safetensors": "safetensors", "huggingface_hub": "huggingface_hub"}
    if need_tokenizer:
        pkgs["transformers"] = "transformers"
    missing = []
    for mod, pip_name in pkgs.items():
        try:
            importlib.import_module(mod)
        except ImportError:
            missing.append(pip_name)
    if missing:
        print(f"[setup] pip installing: {missing}", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)


import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------------- model


class Cfg:
    def __init__(self, d):
        self.hidden = d["hidden_size"]
        self.inter = d["intermediate_size"]
        self.n_layers = d["num_hidden_layers"]
        self.n_heads = d["num_attention_heads"]
        self.n_kv = d["num_key_value_heads"]
        self.head_dim = d.get("head_dim") or self.hidden // self.n_heads
        self.vocab = d["vocab_size"]
        self.eps = d["rms_norm_eps"]
        self.theta = d.get("rope_theta", 10000.0)
        self.R = d.get("total_ut_steps", 4)
        self.eos = d.get("eos_token_id", 0)
        if d.get("rope_scaling"):
            raise SystemExit("rope_scaling not supported in this demo")


class RMSNorm(nn.Module):
    def __init__(self, n, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n))
        self.eps = eps

    def forward(self, x):
        dt = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dt)


class Attn(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.q_proj = nn.Linear(c.hidden, c.n_heads * c.head_dim, bias=False)
        self.k_proj = nn.Linear(c.hidden, c.n_kv * c.head_dim, bias=False)
        self.v_proj = nn.Linear(c.hidden, c.n_kv * c.head_dim, bias=False)
        self.o_proj = nn.Linear(c.n_heads * c.head_dim, c.hidden, bias=False)


class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate_proj = nn.Linear(c.hidden, c.inter, bias=False)
        self.up_proj = nn.Linear(c.hidden, c.inter, bias=False)
        self.down_proj = nn.Linear(c.inter, c.hidden, bias=False)


class Layer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.self_attn = Attn(c)
        self.mlp = MLP(c)
        self.input_layernorm = RMSNorm(c.hidden, c.eps)
        self.input_layernorm_2 = RMSNorm(c.hidden, c.eps)
        self.post_attention_layernorm = RMSNorm(c.hidden, c.eps)
        self.post_attention_layernorm_2 = RMSNorm(c.hidden, c.eps)


class Inner(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.embed_tokens = nn.Embedding(c.vocab, c.hidden)
        self.layers = nn.ModuleList([Layer(c) for _ in range(c.n_layers)])
        self.norm = RMSNorm(c.hidden, c.eps)
        self.early_exit_gate = nn.Linear(c.hidden, 1)  # loaded but unused (config uses full depth)


class OuroLite(nn.Module):
    """Same math as modeling_ouro.py (sandwich-norm layers, shared stack looped R times,
    final norm after every loop, LM head on the last loop), with an explicit KV cache of
    shape [slot, layer, kv_head, max_len, head_dim]; slot u<R is loop u, slot R is drafter scratch."""

    def __init__(self, c):
        super().__init__()
        self.c = c
        self.model = Inner(c)
        self.lm_head = nn.Linear(c.hidden, c.vocab, bias=False)

    def setup_cache(self, max_len, device, dtype):
        c = self.c
        shape = (c.R + 1, c.n_layers, c.n_kv, max_len, c.head_dim)
        self.kc = torch.zeros(shape, device=device, dtype=dtype)
        self.vc = torch.zeros(shape, device=device, dtype=dtype)
        inv = 1.0 / (c.theta ** (torch.arange(0, c.head_dim, 2, dtype=torch.int64).float().to(device) / c.head_dim))
        t = torch.arange(max_len, device=device).float()
        fr = torch.outer(t, inv)
        emb = torch.cat([fr, fr], -1)
        self.cos = emb.cos().to(dtype)
        self.sin = emb.sin().to(dtype)
        self.max_len = max_len

    @staticmethod
    def _rot(x):
        h = x.shape[-1] // 2
        return torch.cat([-x[..., h:], x[..., :h]], -1)

    def _layer(self, li, layer, h, slot, start, prefix_slot, prefix_len):
        """h: [T, H] for positions start..start+T-1. Writes K/V into cache slot 'slot'.
        Attention keys: positions < prefix_len come from cache slot 'prefix_slot',
        positions prefix_len..start+T-1 from 'slot' (prefix_slot=None -> all from 'slot')."""
        c = self.c
        T = h.shape[0]
        a = layer.self_attn
        x = layer.input_layernorm(h)
        q = a.q_proj(x).view(T, c.n_heads, c.head_dim).transpose(0, 1)
        k = a.k_proj(x).view(T, c.n_kv, c.head_dim).transpose(0, 1)
        v = a.v_proj(x).view(T, c.n_kv, c.head_dim).transpose(0, 1)
        cos = self.cos[start:start + T]
        sin = self.sin[start:start + T]
        q = q * cos + self._rot(q) * sin
        k = k * cos + self._rot(k) * sin
        end = start + T
        self.kc[slot, li, :, start:end] = k
        self.vc[slot, li, :, start:end] = v
        if prefix_slot is None or prefix_slot == slot:
            K = self.kc[slot, li, :, :end]
            V = self.vc[slot, li, :, :end]
        else:
            K = torch.cat([self.kc[prefix_slot, li, :, :prefix_len], self.kc[slot, li, :, prefix_len:end]], 1)
            V = torch.cat([self.vc[prefix_slot, li, :, :prefix_len], self.vc[slot, li, :, prefix_len:end]], 1)
        if c.n_kv != c.n_heads:
            rep = c.n_heads // c.n_kv
            K = K.repeat_interleave(rep, 0)
            V = V.repeat_interleave(rep, 0)
        if T == 1:
            o = F.scaled_dot_product_attention(q[None], K[None], V[None])
        else:
            qpos = torch.arange(start, end, device=h.device)
            kpos = torch.arange(0, end, device=h.device)
            mask = kpos[None, :] <= qpos[:, None]
            o = F.scaled_dot_product_attention(q[None], K[None], V[None], attn_mask=mask)
        o = o[0].transpose(0, 1).reshape(T, c.n_heads * c.head_dim)
        o = a.o_proj(o)
        h = h + layer.input_layernorm_2(o)
        m = layer.mlp
        x = layer.post_attention_layernorm(h)
        x = m.down_proj(F.silu(m.gate_proj(x)) * m.up_proj(x))
        return h + layer.post_attention_layernorm_2(x)

    def run_loop(self, h, slot, start, prefix_slot=None, prefix_len=0):
        for li, layer in enumerate(self.model.layers):
            h = self._layer(li, layer, h, slot, start, prefix_slot, prefix_len)
        return self.model.norm(h)  # Ouro normalises after every loop; next loop consumes this

    def embed(self, ids):
        return self.model.embed_tokens(ids)

    def logits(self, h):
        return self.lm_head(h).float()


# ----------------------------------------------------------------------------- decoding


class Stats:
    def __init__(self):
        self.loop_passes = 0      # number of single-loop passes (any block size)
        self.loop_tokens = 0      # tokens x loops processed
        self.rounds = 0
        self.drafted = 0
        self.accepted = 0
        self.accept_lens = []     # tokens committed per verification round (accepted + 1)

    def add_loop(self, T, n=1):
        self.loop_passes += n
        self.loop_tokens += T * n


@torch.inference_mode()
def prefill(m, ids, st):
    """Run all R loops over the prompt. Returns first generated token id (greedy)."""
    R = m.c.R
    h = m.embed(ids)
    for u in range(R):
        h = m.run_loop(h, u, 0)
    st.add_loop(ids.shape[0], R)
    return int(m.logits(h[-1]).argmax())


@torch.inference_mode()
def gen_ar(m, ids, max_new, stop_eos=True):
    st = Stats()
    R = m.c.R
    P = ids.shape[0]
    out = [prefill(m, ids, st)]
    pos = P
    while len(out) < max_new and not (stop_eos and out[-1] == m.c.eos):
        h = m.embed(torch.tensor([out[-1]], device=ids.device))
        for u in range(R):
            h = m.run_loop(h, u, pos)
        st.add_loop(1, R)
        out.append(int(m.logits(h[-1]).argmax()))
        pos += 1
    return out[:max_new], st


@torch.inference_mode()
def gen_shallow(m, ids, max_new, d=1, gamma=8, tau=0.3, stop_eos=True):
    """Self-speculation with the target's first d loops as drafter + resumed verification."""
    st = Stats()
    R = m.c.R
    assert 1 <= d < R
    dev = ids.device
    out = [prefill(m, ids, st)]
    t = ids.shape[0]  # position of the anchor token out[-1] (not yet in cache)
    while len(out) < max_new and not (stop_eos and out[-1] == m.c.eos):
        budget = min(gamma, max_new - len(out))
        anchor = out[-1]
        drafts, states = [], []
        cur, pos = anchor, t
        while True:
            h = m.embed(torch.tensor([cur], device=dev))
            for u in range(d):
                h = m.run_loop(h, u, pos)
            st.add_loop(1, d)
            states.append(h)
            if len(drafts) >= budget:
                break
            p = torch.softmax(m.logits(h[-1]), -1)
            conf, tok = p.max(-1)
            if float(conf) < tau:
                break
            tok = int(tok)
            drafts.append(tok)
            cur, pos = tok, pos + 1
            if stop_eos and tok == m.c.eos:
                h = m.embed(torch.tensor([cur], device=dev))
                for u in range(d):
                    h = m.run_loop(h, u, pos)
                st.add_loop(1, d)
                states.append(h)
                break
        n = len(drafts)
        h = torch.cat(states, 0)  # loop-d states for anchor + n drafts (positions t..t+n)
        for u in range(d, R):  # resume: loops d+1..R in ONE pass over the block
            h = m.run_loop(h, u, t)
        st.add_loop(n + 1, R - d)
        pred = m.logits(h).argmax(-1).tolist()
        k = 0
        while k < n and drafts[k] == pred[k]:
            k += 1
        new = drafts[:k] + [pred[k]]
        st.rounds += 1
        st.drafted += n
        st.accepted += k
        st.accept_lens.append(len(new))
        for tok in new:
            out.append(tok)
            if stop_eos and tok == m.c.eos:
                break
        t += len(new)
        # Rejected positions' cache entries are simply overwritten later (we always write before reading).
    return out[:max_new], st


@torch.inference_mode()
def gen_kvr(m, ids, max_new, gamma=8, tau=0.3, stop_eos=True):
    """LoopMax-style drafter attention (untrained): 1 loop over the draft tokens whose prefix K/V
    come from the target's final-loop cache (slot R-1); draft K/V go to scratch slot R.
    Verification runs all R loops over [anchor, drafts]."""
    st = Stats()
    R = m.c.R
    dev = ids.device
    out = [prefill(m, ids, st)]
    t = ids.shape[0]
    while len(out) < max_new and not (stop_eos and out[-1] == m.c.eos):
        budget = min(gamma, max_new - len(out))
        drafts = []
        cur, pos = out[-1], t
        while len(drafts) < budget:
            h = m.embed(torch.tensor([cur], device=dev))
            h = m.run_loop(h, R, pos, prefix_slot=R - 1, prefix_len=t)
            st.add_loop(1, 1)
            p = torch.softmax(m.logits(h[-1]), -1)
            conf, tok = p.max(-1)
            if float(conf) < tau:
                break
            tok = int(tok)
            drafts.append(tok)
            cur, pos = tok, pos + 1
            if stop_eos and tok == m.c.eos:
                break
        n = len(drafts)
        h = m.embed(torch.tensor([out[-1]] + drafts, device=dev))
        for u in range(R):
            h = m.run_loop(h, u, t)
        st.add_loop(n + 1, R)
        pred = m.logits(h).argmax(-1).tolist()
        k = 0
        while k < n and drafts[k] == pred[k]:
            k += 1
        new = drafts[:k] + [pred[k]]
        st.rounds += 1
        st.drafted += n
        st.accepted += k
        st.accept_lens.append(len(new))
        for tok in new:
            out.append(tok)
            if stop_eos and tok == m.c.eos:
                break
        t += len(new)
    return out[:max_new], st


METHODS = {
    "ar": lambda m, ids, a: gen_ar(m, ids, a.max_new, not a.ignore_eos),
    "shallow1": lambda m, ids, a: gen_shallow(m, ids, a.max_new, 1, a.gamma, a.tau, not a.ignore_eos),
    "shallow2": lambda m, ids, a: gen_shallow(m, ids, a.max_new, 2, a.gamma, a.tau, not a.ignore_eos),
    "kvr": lambda m, ids, a: gen_kvr(m, ids, a.max_new, a.gamma, a.tau, not a.ignore_eos),
}

PROMPTS = [
    "Question: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?\nAnswer: Let's think step by step.",
    "Question: A rectangle has a perimeter of 30 cm and its length is twice its width. What is its area?\nAnswer: Let's think step by step.",
    "def is_prime(n):\n    \"\"\"Return True if n is a prime number.\"\"\"\n",
    "# Python: read a CSV file and compute the average of the 'price' column\nimport csv\n\n",
    "The key ideas behind speculative decoding for large language models are",
    "Write a short explanation of how a GPU executes a matrix multiplication.\n\nExplanation:",
    "Question: If 3x + 7 = 25, what is the value of x?\nAnswer: Let's think step by step.",
    "def merge_sort(arr):\n",
]

# ----------------------------------------------------------------------------- helpers


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def print_env(dev):
    import platform
    print("=" * 78)
    print(f"python {platform.python_version()} | torch {torch.__version__} | cuda build {torch.version.cuda}")
    for mod in ("transformers", "safetensors", "huggingface_hub"):
        try:
            print(f"{mod} {importlib.import_module(mod).__version__}")
        except Exception:
            print(f"{mod} (not installed)")
    if dev.type == "cuda":
        p = torch.cuda.get_device_properties(0)
        print(f"GPU: {p.name}, {p.total_memory / 2**30:.1f} GiB")
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.used,memory.total,utilization.gpu",
                                "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
            print("nvidia-smi:", r.stdout.strip() or r.stderr.strip())
        except Exception as e:
            print("nvidia-smi unavailable:", e)
    else:
        print("device: CPU (timings are NOT representative of GPU speed)")
    print("=" * 78, flush=True)


def load_ouro(repo, dev, dtype):
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    t0 = time.time()
    cfg_path = hf_hub_download(repo, "config.json")
    with open(cfg_path) as f:
        cfgd = json.load(f)
    c = Cfg(cfgd)
    print(f"[load] {repo}: {c.n_layers} layers x R={c.R} loops, hidden {c.hidden}, vocab {c.vocab}", flush=True)
    w_path = hf_hub_download(repo, "model.safetensors")
    sd = load_file(w_path, device=str(dev))
    with torch.device("meta"):
        m = OuroLite(c)
    missing, unexpected = m.load_state_dict(sd, strict=False, assign=True)
    if missing or unexpected:
        print(f"[load] missing={missing[:5]} unexpected={unexpected[:5]}")
        if missing:
            raise SystemExit("weight names did not match; aborting")
    m = m.to(device=dev, dtype=dtype).eval()
    print(f"[load] done in {time.time() - t0:.1f}s, params {sum(p.numel() for p in m.parameters()) / 1e9:.2f}B", flush=True)
    return m, c


def tiny_model(dev, dtype, seed=0):
    torch.manual_seed(seed)
    c = Cfg(dict(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                 num_key_value_heads=4, head_dim=16, vocab_size=97, rms_norm_eps=1e-6, rope_theta=10000.0,
                 total_ut_steps=4, eos_token_id=0))
    m = OuroLite(c)
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() == 2:
                p.normal_(0, 0.3)
        # make the model fairly peaked/repetitive so drafts get accepted sometimes
        m.lm_head.weight.mul_(4.0)
    return m.to(device=dev, dtype=dtype).eval(), c


@torch.inference_mode()
def reference_full_forward(m, ids):
    """No-cache, no-loop-trick greedy logits of the full sequence (for checking the cache code)."""
    c = m.c
    h = m.embed(ids)
    for u in range(c.R):
        h = m.run_loop(h, u, 0)
    return m.logits(h)


def hf_check(repo, m, tok, dev, dtype):
    """Compare our re-implementation with the official trust_remote_code model on one prompt."""
    try:
        from transformers import AutoModelForCausalLM
        print("[hf-check] loading official implementation (trust_remote_code=True)...", flush=True)
        hf = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True, torch_dtype=dtype).to(dev).eval()
        ids = tok(PROMPTS[0], return_tensors="pt").input_ids.to(dev)
        with torch.inference_mode():
            ref = hf(input_ids=ids, use_cache=False).logits[0].float()
            m.setup_cache(ids.shape[1] + 8, dev, dtype)
            mine = reference_full_forward(m, ids[0])
        diff = (ref - mine).abs().max().item()
        agree = (ref.argmax(-1) == mine.argmax(-1)).float().mean().item()
        print(f"[hf-check] max |logit diff| = {diff:.4f}, argmax agreement over {ids.shape[1]} positions = {agree * 100:.1f}%")
        del hf
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return agree
    except Exception as e:
        print(f"[hf-check] skipped: {type(e).__name__}: {str(e)[:300]}")
        print("[hf-check] (the official code asks for transformers<4.56; this does not affect the demo itself)")
        return None


def summarize(name, res, base_tokens):
    toks = sum(r["n"] for r in res)
    secs = sum(r["secs"] for r in res)
    st = [r["st"] for r in res]
    match = [r["match"] for r in res]
    rounds = sum(s.rounds for s in st)
    acc = sum(s.accepted for s in st)
    dr = sum(s.drafted for s in st)
    tau = (sum(sum(s.accept_lens) for s in st) / rounds) if rounds else float("nan")
    lt = sum(s.loop_tokens for s in st)
    lp = sum(s.loop_passes for s in st)
    return dict(method=name, tokens=toks, secs=secs, tps=toks / secs if secs else float("nan"),
                mean_accept_len=tau, draft_accept_rate=(acc / dr if dr else float("nan")),
                loop_passes_per_tok=lp / toks, exact_match=sum(match), prompts=len(res))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="ByteDance/Ouro-1.4B")
    ap.add_argument("--methods", default="ar,shallow1,shallow2,kvr")
    ap.add_argument("--num-prompts", type=int, default=6)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--gamma", type=int, default=8, help="max draft length per round")
    ap.add_argument("--tau", type=float, default=0.3, help="stop drafting below this drafter top-1 prob")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--ignore-eos", action="store_true")
    ap.add_argument("--hf-check", action="store_true", help="compare against the official HF implementation")
    ap.add_argument("--time-budget", type=float, default=600.0, help="seconds; stop adding prompts after this")
    ap.add_argument("--cpu-smoke", action="store_true", help="tiny random model on CPU, correctness only")
    ap.add_argument("--cpu", action="store_true", help="force CPU with the real model (slow)")
    ap.add_argument("--json-out", default="loopmax_results.json")
    a = ap.parse_args()

    t_start = time.time()
    smoke = a.cpu_smoke
    dev = torch.device("cuda" if torch.cuda.is_available() and not (smoke or a.cpu) else "cpu")
    dtype = getattr(torch, a.dtype)
    if dev.type == "cpu" and dtype != torch.float32:
        print("[note] CPU run: using float32")
        dtype = torch.float32
    if not smoke:
        ensure_deps(True)
    print_env(dev)

    if smoke:
        m, c = tiny_model(dev, dtype)
        g = torch.Generator().manual_seed(1)
        prompts = [torch.randint(1, c.vocab, (int(L),), generator=g) for L in (5, 9, 13, 17)][: a.num_prompts]
        tok = None
        a.ignore_eos = True
        # sanity: cached incremental decoding == full no-cache forward
        m.setup_cache(64, dev, dtype)
        ids = prompts[0].to(dev)
        out, _ = gen_ar(m, ids, 12, stop_eos=False)
        m.setup_cache(64, dev, dtype)
        full = reference_full_forward(m, torch.tensor(ids.tolist() + out[:-1], device=dev))
        ref_next = full[ids.shape[0] - 1:].argmax(-1).tolist()
        ok = ref_next == out
        print(f"[smoke] KV-cache decode == no-cache full forward: {ok}")
        if not ok:
            raise SystemExit("cache implementation mismatch")
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model)  # GPT2 tokenizer, no remote code needed
        m, c = load_ouro(a.model, dev, dtype)
        if a.hf_check:
            hf_check(a.model, m, tok, dev, dtype)
        prompts = [tok(p, return_tensors="pt").input_ids[0] for p in PROMPTS[: a.num_prompts]]

    max_len = max(p.shape[0] for p in prompts) + a.max_new + a.gamma + 8
    m.setup_cache(max_len, dev, dtype)
    if dev.type == "cuda":
        print(f"[mem] after weights+KV cache ({max_len} positions x {c.R + 1} slots): "
              f"{torch.cuda.memory_allocated() / 2**30:.2f} GiB allocated", flush=True)

    methods = [x.strip() for x in a.methods.split(",") if x.strip()]
    if "ar" not in methods:
        methods = ["ar"] + methods
    # warm-up (kernels / allocator), not timed
    for name in methods:
        METHODS[name](m, prompts[0].to(dev)[:8], type("A", (), dict(vars(a), max_new=8))())
    sync(dev)

    results = {k: [] for k in methods}
    for i, p in enumerate(prompts):
        if time.time() - t_start > a.time_budget and i > 0:
            print(f"[budget] time budget reached, stopping after {i} prompts")
            break
        ids = p.to(dev)
        base = None
        for name in methods:
            sync(dev)
            t0 = time.perf_counter()
            out, st = METHODS[name](m, ids, a)
            sync(dev)
            secs = time.perf_counter() - t0
            if name == "ar":
                base = out
            n = len(out)
            same = out == base
            first_div = next((j for j, (x, y) in enumerate(zip(out, base)) if x != y), None)
            results[name].append(dict(n=n, secs=secs, st=st, match=same))
            al = (sum(st.accept_lens) / st.rounds) if st.rounds else float("nan")
            extra = "" if name == "ar" else f", mean accept len {al:.2f}, matches AR: {same}" + (
                f" (first divergence at token {first_div})" if not same else "")
            print(f"[prompt {i + 1}/{len(prompts)}] {name:9s} {n:4d} tok in {secs:6.2f}s = {n / secs:7.2f} tok/s{extra}", flush=True)
        if tok is not None and i == 0:
            print("    sample (AR, first 200 chars):", repr(tok.decode(base)[:200]))

    rows = [summarize(k, v, None) for k, v in results.items() if v]
    base_tps = rows[0]["tps"]
    print("\n" + "=" * 78)
    print(f"RESULTS  model={'tiny-random (smoke test)' if smoke else a.model}  device={dev.type}  dtype={str(dtype).split('.')[-1]}  "
          f"gamma={a.gamma} tau={a.tau} max_new={a.max_new}")
    print(f"{'method':10s} {'tok/s':>8s} {'speedup':>8s} {'accept_len':>10s} {'draft_acc%':>10s} {'loops/tok':>9s} {'==AR':>6s}")
    for r in rows:
        print(f"{r['method']:10s} {r['tps']:8.2f} {r['tps'] / base_tps:7.2f}x {r['mean_accept_len']:10.2f} "
              f"{r['draft_accept_rate'] * 100:10.1f} {r['loop_passes_per_tok']:9.2f} {r['exact_match']:>3d}/{r['prompts']}")
    print("accept_len = tokens committed per verification round (accepted drafts + 1 target token).")
    print("loops/tok  = single-loop passes (any block size) per generated token; AR is ~R per token.")
    if dev.type == "cuda":
        print(f"peak VRAM: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    print(f"total wall time: {time.time() - t_start:.1f}s")
    print("NOTE: training-free simplification of LoopMax (no trained parallel MASK drafter); numbers are\n"
          "      not comparable to the paper's 9.9x, which uses a trained drafter, H200s and 2048-token outputs.")
    with open(a.json_out, "w") as f:
        json.dump(dict(args=vars(a), device=dev.type, rows=rows), f, indent=2)
    print(f"saved {a.json_out}")
    if smoke:
        bad = [r["method"] for r in rows if r["exact_match"] != r["prompts"]]
        print("SMOKE TEST", "PASSED" if not bad else f"FAILED for {bad}")
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
