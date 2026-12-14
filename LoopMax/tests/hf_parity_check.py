"""Parity check (CPU-friendly): official Ouro trust_remote_code model vs loopmax_demo.OuroLite.
Loads one model at a time to fit in RAM."""
import gc, sys, torch
sys.path.insert(0, ".")
import loopmax_demo as L
from transformers import AutoTokenizer, AutoModelForCausalLM
repo = "ByteDance/Ouro-1.4B"
tok = AutoTokenizer.from_pretrained(repo)
ids = tok(L.PROMPTS[0] + " " + L.PROMPTS[2], return_tensors="pt").input_ids
hf = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True, torch_dtype=torch.float32).eval()
with torch.inference_mode():
    ref = hf(input_ids=ids, use_cache=False).logits[0].float()
    ref_gen = hf.generate(ids, max_new_tokens=16, do_sample=False, use_cache=False)[0, ids.shape[1]:].tolist()
del hf; gc.collect()
m, c = L.load_ouro(repo, torch.device("cpu"), torch.float32)
m.setup_cache(ids.shape[1] + 32, torch.device("cpu"), torch.float32)
mine = L.reference_full_forward(m, ids[0])
m.setup_cache(ids.shape[1] + 32, torch.device("cpu"), torch.float32)
my_gen, _ = L.gen_ar(m, ids[0], 16, stop_eos=False)
print("positions", ids.shape[1], "max|logit diff|", (ref - mine).abs().max().item(),
      "argmax agree", (ref.argmax(-1) == mine.argmax(-1)).float().mean().item())
print("HF greedy 16 tok == ours:", ref_gen == my_gen)
print("HF :", repr(tok.decode(ref_gen)))
print("our:", repr(tok.decode(my_gen)))
