"""Generate media-gallery figures: memory-vs-size chart and architecture diagram.
Loss-curve figure is produced by train_loss_fig() from a real FF run."""
import os, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from config import FFConfig, config_4b
from profiler import analytical_peak

OUT = os.path.join(os.path.dirname(__file__), "..", "assets")
os.makedirs(OUT, exist_ok=True)


def memory_chart():
    sizes = [(1024, 8), (2048, 12), (3072, 24), (4096, 32), (6144, 48), (7680, 68)]
    P, ff_gb, adam_gb = [], [], []
    for d, L in sizes:
        c = FFConfig(vocab=32000, d_model=d, n_layers=L, ctx=256)
        ff, adam, _ = analytical_peak(c)
        P.append(c.param_count() / 1e9); ff_gb.append(ff.gb()); adam_gb.append(adam.gb())

    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.plot(P, adam_gb, "o-", color="#c0392b", lw=2.4, ms=7,
            label="AdamW fp16 baseline (18 B/param)")
    ax.plot(P, ff_gb, "o-", color="#27ae60", lw=2.4, ms=7,
            label="Forward-Forward (ours, 2 B/param)")
    ax.axhline(16, ls="--", color="#2c3e50", lw=1.5)
    ax.text(0.15, 16.6, "T4 VRAM ceiling (16 GB)", color="#2c3e50", fontsize=10)
    # mark 4B
    c4 = config_4b(); ff4, ad4, red4 = analytical_peak(c4); p4 = c4.param_count()/1e9
    ax.annotate(f"{p4:.2f}B: FF {ff4.gb():.1f} GB  (fits)\nAdamW {ad4.gb():.0f} GB  (OOM)\n"
                f"-{red4*100:.0f}% peak VRAM",
                xy=(p4, ff4.gb()), xytext=(2.4, 40),
                arrowprops=dict(arrowstyle="->", color="#555"), fontsize=10,
                bbox=dict(boxstyle="round", fc="#f9f9f9", ec="#bbb"))
    ax.set_xlabel("Model size (billions of parameters)")
    ax.set_ylabel("Peak VRAM (GB)")
    ax.set_title("Peak VRAM: Forward-Forward vs AdamW (micro-batch 4, ctx 256)")
    ax.legend(loc="upper left"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{OUT}/memory_vs_size.png", dpi=150)
    print("wrote memory_vs_size.png")


def architecture_diagram():
    fig, ax = plt.subplots(figsize=(9.5, 6.4)); ax.axis("off")
    ax.set_xlim(0, 10); ax.set_ylim(0, 9)

    def box(x, y, w, h, text, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                     fc=fc, ec="#333", lw=1.4))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9.5)

    def arrow(x1, y1, x2, y2, color="#333"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                     arrowstyle="-|>", mutation_scale=14, color=color, lw=1.6))

    box(0.4, 4, 1.7, 1.0, "tokens\n[B,T]", "#ecf0f1")
    box(2.6, 4, 1.9, 1.0, "E_in lookup\n[B,T,d]", "#d6eaf8")
    arrow(2.1, 4.5, 2.6, 4.5)
    # block
    box(5.0, 5.4, 2.2, 1.0, "causal depthwise\ntoken-mix  k_l", "#d5f5e3")
    box(5.0, 4.0, 2.2, 1.0, "FF channel layer\na = relu(W_l x)", "#d5f5e3")
    box(5.0, 2.6, 2.2, 1.0, "goodness  G=mean(a^2)\nlocal FF loss", "#fcf3cf")
    arrow(4.5, 4.5, 5.0, 5.9); arrow(6.1, 5.4, 6.1, 5.0); arrow(6.1, 4.0, 6.1, 3.6)
    ax.text(6.1, 6.9, "x N layers (local, no graph kept)", ha="center", fontsize=9,
            style="italic", color="#555")
    ax.add_patch(plt.Rectangle((4.8, 2.4), 2.6, 4.3, fill=False, ls="--", ec="#27ae60"))
    # local update feedback
    arrow(5.0, 3.1, 4.0, 3.1, color="#e67e22")
    ax.text(4.5, 3.35, "ΔW_l (closed form,\nlocal only)", ha="center", fontsize=8,
            color="#e67e22")
    # readout
    box(7.8, 4.0, 1.8, 1.0, "readout E_out\nsoftmax CE", "#d6eaf8")
    arrow(7.2, 4.5, 7.8, 4.5)
    box(7.8, 2.4, 1.8, 1.0, "next-token p\n(perplexity)", "#ecf0f1")
    arrow(8.7, 4.0, 8.7, 3.4)
    ax.text(5.0, 8.2, "Zero-Gradient Forward-Forward LM — forward pass + local updates",
            fontsize=12, weight="bold")
    ax.text(5.0, 7.6, "No autograd · no loss.backward() · ∂L_{l+1}/∂W_l = 0 by construction",
            fontsize=9.5, color="#444")
    fig.savefig(f"{OUT}/architecture.png", dpi=150, bbox_inches="tight")
    print("wrote architecture.png")


if __name__ == "__main__":
    memory_chart()
    architecture_diagram()
