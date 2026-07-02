"""
profiler.py — peak-VRAM accounting for Forward-Forward (ours) vs an AdamW
fp16 mixed-precision baseline (micro-batch 4, gradient checkpointing), as the
competition specifies.

Two paths:
  * analytical_peak(): exact per-parameter + activation byte model. Works
    anywhere (no GPU needed) and is what we extrapolate to 4B, because a 4B
    AdamW model physically cannot be instantiated on a 16GB T4 -- which is the
    whole point.
  * measure_peak_cuda(): real torch.cuda.max_memory_allocated() at sizes where
    BOTH methods fit, to validate the analytical coefficients empirically.

Per-parameter persistent state (the dominant term at scale):
  Forward-Forward (ours):  fp16 weights only                       = 2 B/param
  AdamW fp16 mixed:        fp16 w(2) + fp32 master(4) + fp32 grad(4)
                           + Adam m(4) + Adam v(4)                  = 18 B/param
=> persistent-state reduction = 1 - 2/18 = 88.9%  (>> 50% threshold)
"""
from __future__ import annotations
from dataclasses import dataclass

FF_BYTES_PER_PARAM = 2          # fp16 weights, no optimizer moments, no grads
ADAMW_BYTES_PER_PARAM = 18      # 2 + 4 + 4 + 4 + 4


@dataclass
class MemBreakdown:
    method: str
    params: int
    state_bytes: float
    activation_bytes: float

    @property
    def total(self) -> float:
        return self.state_bytes + self.activation_bytes

    def gb(self):
        return self.total / 1e9


def ff_activation_bytes(cfg, micro_batch=4) -> float:
    """FF holds only ONE layer's activations at a time (positives+negatives) plus
    the readout logits buffer. No cross-layer graph is retained."""
    B, T, d, V = micro_batch, cfg.ctx, cfg.d_model, cfg.vocab
    layer_act = 4 * (B * T * d) * 4            # x_in, z, a (pos & neg) ~4 buffers fp32
    logits = (B * T) * V * 4                   # readout logits fp32
    return layer_act + logits


def adamw_activation_bytes(cfg, micro_batch=4) -> float:
    """AdamW + grad checkpointing: store activations at sqrt(L) checkpoint
    boundaries, plus recompute one block's full graph. Standard estimate."""
    import math
    B, T, d, L = micro_batch, cfg.ctx, cfg.d_model, cfg.n_layers
    per_block = 6 * (B * T * d) * 2            # ~6 fp16 activation tensors/block
    checkpoints = math.ceil(math.sqrt(L)) * (B * T * d) * 2
    return per_block + checkpoints


def analytical_peak(cfg, micro_batch=4):
    P = cfg.param_count()
    ff = MemBreakdown("Forward-Forward (ours)", P,
                      P * FF_BYTES_PER_PARAM, ff_activation_bytes(cfg, micro_batch))
    adam = MemBreakdown("AdamW fp16 baseline", P,
                        P * ADAMW_BYTES_PER_PARAM, adamw_activation_bytes(cfg, micro_batch))
    reduction = 1.0 - ff.total / adam.total
    return ff, adam, reduction


def measure_peak_cuda(build_and_step, device="cuda"):
    """build_and_step: zero-arg fn that builds a model and runs ONE update step.
    Returns peak bytes. Requires CUDA."""
    import torch
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    build_and_step()
    torch.cuda.synchronize(device)
    return torch.cuda.max_memory_allocated(device)


if __name__ == "__main__":
    from config import config_4b, FFConfig
    print("=== Analytical peak VRAM @ 4B (micro-batch 4, ctx 256) ===")
    ff, adam, red = analytical_peak(config_4b())
    for m in (ff, adam):
        print(f"  {m.method:26s}: state={m.state_bytes/1e9:6.2f}GB  "
              f"act={m.activation_bytes/1e9:5.2f}GB  total={m.gb():6.2f}GB")
    print(f"  => peak VRAM reduction = {red*100:.1f}%")
    print(f"  AdamW fits in 16GB T4? {'YES' if adam.gb() < 16 else 'NO (OOM)'}")
    print(f"  FF fits in 16GB T4?    {'YES' if ff.gb() < 16 else 'NO (OOM)'}")

    print("\n=== Sweep (for the memory-vs-size chart) ===")
    for d, L in [(1024, 8), (2048, 12), (3072, 24), (4096, 32), (6144, 48), (7680, 64)]:
        c = FFConfig(vocab=32000, d_model=d, n_layers=L, ctx=256)
        ff, adam, red = analytical_peak(c)
        print(f"  {c.param_count()/1e9:5.2f}B  FF={ff.gb():6.2f}GB  "
              f"AdamW={adam.gb():7.2f}GB  reduction={red*100:.1f}%")
