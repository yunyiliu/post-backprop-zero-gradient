"""Render the REAL 4.5B-model loss curve from loss_hist_long.json (produced by the
full A6000 run). Replaces the small-scale char-level curve as assets/loss_curve.png."""
import os, json, math
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(__file__)
hist_path = os.environ.get("PBP_HIST_FILE", os.path.join(HERE, "..", "assets", "loss_hist_long.json"))
hist = json.load(open(hist_path))
# drop the step-1 warm-up outlier so the steady-state FF dynamics are visible
hist = [h for h in hist if h["step"] > 1] or hist
steps = [h["step"] for h in hist]
ffl   = [h["ff_loss"] for h in hist]
ppl   = [math.exp(min(h["ce"], 80)) for h in hist]
def _roll(x, k=5):
    out=[];
    for i in range(len(x)):
        a=max(0,i-k+1); out.append(sum(x[a:i+1])/(i-a+1))
    return out

fig, ax1 = plt.subplots(figsize=(8, 5))
ax1.plot(steps, ffl, color="#27ae60", lw=2, label="local FF goodness loss")
ax1.set_xlabel("local update step (4.5B model, single GPU, autograd OFF)")
ax1.set_ylabel("FF goodness loss", color="#27ae60")
ax1.set_ylim(min(ffl)*0.9, max(ffl)*1.05)
ax1.tick_params(axis="y", labelcolor="#27ae60")
ax2 = ax1.twinx()
ax2.plot(steps, ppl, color="#e6a4a0", lw=1, alpha=0.7)
ax2.plot(steps, _roll(ppl), color="#c0392b", lw=2.2, label="next-token perplexity (5-pt mean)")
ax2.set_yscale("log")
ax2.set_ylabel("next-token perplexity (log scale)", color="#c0392b")
ax2.tick_params(axis="y", labelcolor="#c0392b")
ax2.axhline(20, ls="--", color="#7f8c8d", lw=1)
ax2.text(steps[len(steps)//3], 22, "host threshold ppl<20 (unreachable at 26M tokens)",
         color="#7f8c8d", fontsize=8)
ax1.set_title("Zero-gradient convergence of the 4.5B model\n"
              "(real run: local FF loss + readout perplexity, no backprop)")
ax1.grid(alpha=0.3)
fig.tight_layout()
out = os.path.join(HERE, "..", "assets", "loss_curve.png")
fig.savefig(out, dpi=150)
print(f"wrote {out} | {len(hist)} points | ppl {ppl[0]:.0f} -> {min(ppl):.0f}")
