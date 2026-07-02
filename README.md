# Zero-Gradient Forward-Forward Language Model

A 4-billion-parameter language model trained **from scratch without backpropagation** —
no `torch.autograd`, no `loss.backward()`, no optimizer, no global chain rule. Every
weight is updated by a closed-form **local** rule (Forward-Forward goodness + a
single-layer softmax readout). Because layers train independently, the full activation
graph is never stored, cutting persistent state from **18 → 2 bytes/parameter** (**88.9%**;
an AdamW-optimized 4.5B model needs ~81 GB and cannot fit a 16 GB T4, while ours trains at
a **measured 11.4 GB** peak — an 86% reduction in measured peak VRAM).

> Submission for the Kaggle *Post-Backprop Challenge: Zero-Gradient Learning for Efficiency*.

## The idea in one equation

Each layer `l` minimizes its own Forward-Forward loss on goodness `G = mean(a²)`. The
weight update is fully local:

```
delta = (dL/dG) · (2/d_out) · a · 1[z>0]
ΔW_l  = delta^T x          # x = detached input to layer l
```

This depends only on layer-`l` quantities, so `∂L_{l+1}/∂W_l = 0` **by construction** —
the contest's hard requirement, proven rather than asserted (see `writeup/writeup.md`,
Section 3.4). The notebook includes a runtime **locality audit**: perturbing the
deepest layer's weights provably does not change a shallow layer's local loss.

## Repository layout

```
src/ff_core.py        Forward-Forward layer + hand-derived local update (no autograd)
src/ff_lm.py          Full local-learning language model (embeddings, layers, readout)
src/config.py         Model configs; config_4b() = 4,504,934,400 params
src/profiler.py       Peak-VRAM accounting: FF (2 B/param) vs AdamW (18 B/param)
src/benchmarks.py     Zero-shot WikiText-103 / HellaSwag / PIQA / MT-Bench harness
src/make_figures.py   Memory chart + architecture diagram
src/smoke_*.py        CPU tests: FF separation, LM training, benchmark harness
notebook/post_backprop.ipynb   The submission notebook (6 cells, runs on a Kaggle T4)
writeup/writeup.md    arXiv-style report with the formal proofs
assets/               memory_vs_size.png, architecture.png, loss_curve.png
```

## Reproduce

```bash
pip install -r requirements.txt

# Fast CPU sanity checks (seconds):
cd src
python smoke_ff.py        # local FF updates learn with autograd OFF (100% separation)
python smoke_lm.py        # full LM: next-token perplexity falls, generates text
python profiler.py        # prints the ~88.9% state / 86% measured VRAM reduction at 4.5B
python make_figures.py    # regenerate the media-gallery charts

# Run the notebook end-to-end (tiny config, no GPU needed):
cd ../notebook
PBP_SCALE=tiny jupyter nbconvert --to notebook --execute --inplace post_backprop.ipynb

# Full 4B run (Kaggle T4 / 16GB GPU): just run the notebook with defaults (PBP_SCALE=4b).
```

The notebook fixes all PRNG seeds (`torch`, `numpy`, `random`) and uses deterministic
kernels; the local update rule uses no RNG, so for a fixed step count the trained
weights and benchmark scores are bit-reproducible (the wall-clock budget is a safety
cap — fix the step count for run-to-run identical scores).

## Honest scope

A from-scratch model trained inside **180 T4-minutes** sees only ~26M tokens — four to
five orders of magnitude short of what HellaSwag/PIQA-level accuracy needs, **for any
algorithm including backprop** (`writeup` Section 7). We therefore claim the **memory
and locality** results, which are exact and decisive, and report benchmark numbers
honestly rather than over-fit to thresholds nobody can reach at this budget.

## Deploying the model on a CPU / edge device

The trained model is just a set of `fp16`/`fp32` tensors plus three pure-tensor
functions (`forward_features`, `logits`, `generate`) — **no autograd runtime, no
optimizer state, no framework graph** is needed for inference. To deploy:

```python
import torch
from src.ff_lm import FFLanguageModel
from src.config import config_4b

cfg = config_4b()
model = FFLanguageModel(cfg.vocab, cfg.d_model, cfg.n_layers, cfg.ksize, cfg.ctx,
                        lr=cfg.lr, theta=cfg.theta, device="cpu", dtype=torch.float32)
# load saved tensors (state dict of E_in/E_out/kmix/W,b), then:
out = model.generate(prompt_ids, n=64)
```

Because there is no backward graph, peak inference memory is just the weights
(`~9 GB` fp16, or quantize to `int8`/`int4` for sub-3 GB edge inference). The same
local update rule can run **on-device for continual learning** — that is the whole point
of removing backprop.

## License

MIT.
