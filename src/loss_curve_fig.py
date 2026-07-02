"""Train the local FF-LM on a real English corpus (char-level) and save the
genuine loss/perplexity curve. Small scale (CPU); regenerated at 4B on T4 for the
final submission. Demonstrates real convergence of the zero-gradient objective."""
import os, math, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ff_lm import FFLanguageModel

torch.manual_seed(0)
HERE = os.path.dirname(__file__)
raw = open(os.path.join(HERE, "..", "research", "overview_raw.txt")).read()
text = (raw + "\n") * 60                      # ~1MB real English corpus
chars = sorted(set(text)); V = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
print(f"corpus={len(text)} vocab={V}")

T = 96
def batch(n=48):
    ix = torch.randint(0, len(data) - T - 1, (n,))
    x = torch.stack([data[i:i + T] for i in ix])
    neg = x.clone(); mask = torch.rand_like(x.float()) < 0.3
    neg[mask] = torch.randint(0, V, (int(mask.sum()),))
    return x, neg

m = FFLanguageModel(vocab=V, d_model=192, n_layers=4, ksize=4, ctx=T, lr=0.04, theta=1.0)
print(f"params={m.num_params():,}")

steps, ff_hist, ppl_hist = [], [], []
for s in range(2000):
    x, neg = batch(); d = m.train_step(x, neg)
    if s % 25 == 0:
        steps.append(s); ff_hist.append(d["ff_loss"]); ppl_hist.append(d["ppl"])
    if s % 250 == 0:
        print(f"step {s:4d} ff={d['ff_loss']:.3f} CE={d['ce']:.3f} ppl={d['ppl']:.1f}")

fig, ax1 = plt.subplots(figsize=(8, 5))
ax1.plot(steps, ff_hist, color="#27ae60", lw=2, label="local FF goodness loss")
ax1.set_xlabel("local update step"); ax1.set_ylabel("FF goodness loss", color="#27ae60")
ax1.tick_params(axis="y", labelcolor="#27ae60")
ax2 = ax1.twinx()
ax2.plot(steps, ppl_hist, color="#c0392b", lw=2, label="next-token perplexity")
ax2.set_ylabel("next-token perplexity", color="#c0392b")
ax2.tick_params(axis="y", labelcolor="#c0392b")
ax1.set_title("Zero-gradient convergence: local FF loss & readout perplexity\n"
              "(char-level, real English corpus, autograd OFF)")
ax1.grid(alpha=0.3)
fig.tight_layout()
out = os.path.join(HERE, "..", "assets", "loss_curve.png")
fig.savefig(out, dpi=150)
print("wrote", out, "| final ppl=", round(ppl_hist[-1], 2))
