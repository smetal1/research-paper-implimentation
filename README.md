# Research Paper Implementations

**Read a paper. Understand it. Run it on a GPU. See the numbers.**

This repository is a growing collection of hands-on implementations of recent AI research papers, with a focus on **LLM inference, LLM models and AI agents**. Each paper gets its **own folder** with the code, a notebook you can launch on [Podstack](https://podstack.ai), the raw results, and a README that explains the paper **in plain language** before showing what the code actually achieved.

No PhD required. Every write-up starts with the core idea, usually with an everyday analogy, then walks through how it works step by step, and ends with real measured numbers.

---

## Implementations

| Folder | Paper | The idea in plain language | Headline result |
|---|---|---|---|
| [LoopMax/](LoopMax/) | [LoopMax: Aggressive Speculative Decoding for Looped Transformers](https://arxiv.org/abs/2612.11533) (Lu, Chen, Wang, NUS) | A looped model rereads the same layers several times per word. Its early reads are a cheap rough draft, so let them guess the next few words and let the later reads check all the guesses in one go. | **2.03x** faster than plain decoding on one RTX A4000 (34.44 vs 16.93 tok/s), training-free, on Ouro-1.4B |

More papers coming soon.

---

## Run it on Podstack

[Podstack Notebooks](https://podstack.ai) give you a Jupyter notebook with a GPU attached, billed per minute. Each implementation folder has a **Run on Podstack** badge at the top of its README.

1. Open an implementation folder, for example [LoopMax/](LoopMax/).
2. Click the **Run on Podstack** badge.
3. Connect a GPU runtime. The cheapest option, an **RTX A4000 (16 GB)**, was enough for LoopMax.
4. Run the notebook cells top to bottom.

**Good to know:** Podstack notebook cells currently time out after about 120 s. Long benchmarks are started in the background and their progress is checked with short cells. Each notebook explains how. Disconnect the runtime when you are done so billing stops.

---

## Adding a new implementation

1. **Create a folder** named after the paper, for example `PaperName/`.
2. **Add the code**: a script and a notebook (`papername_demo.ipynb`) that runs on a Podstack GPU.
3. **Save the evidence**: put raw outputs in `results/`, checks in `tests/`, and images or recordings in `media/`.
4. **Write `PaperName/README.md`** with:
   - A **Run on Podstack** badge pointing at the notebook in this repo:
     `[![Run on Podstack](https://podstack.ai/badge/open-in-podstack.svg)](https://podstack.ai/open/github/smetal1/research-paper-implimentation/blob/main/PaperName/papername_demo.ipynb)`
   - A hook at the top and the paper link with its authors.
   - The core idea in plain language, with an everyday analogy where it helps.
   - How it works, step by step.
   - What this implementation does, and what it leaves out compared with the paper.
   - Results, using exact numbers from the logs only.
   - How to run it.
5. **Add a row** to the Implementations table above.
6. **Style rule:** use a plain hyphen "-" instead of em-dashes or en-dashes in all Markdown files.

---

## Repository layout

```
.
|-- README.md          <- you are here
`-- LoopMax/
    |-- README.md      plain-language explanation, results, how to run
    |-- feasibility.md LoopMax vs MintZero on one GPU
    |-- loopmax_demo.ipynb
    |-- loopmax_demo.py
    |-- results/
    |-- tests/
    `-- media/
```
