"""
ff_core.py — Forward-Forward local learning primitives with HAND-DERIVED
weight updates. No torch.autograd, no loss.backward(), no optimizers.

Every weight update for layer l is a closed-form function of ONLY:
  - the (detached) input to layer l,  x = h_{l-1}
  - layer l's own pre/post activations
  - a scalar local-loss derivative dL_l / dG_l
It NEVER uses an error signal back-propagated from layer l+1, so
    d L_{l+1} / d W_l = 0   by construction.

The math (proved in the writeup):
  Layer:     z = x W^T + b        (x: [B, d_in], W: [d_out, d_in])
             a = relu(z)          ([B, d_out])
  Goodness:  G = mean_j a_j^2     (per example, scalar)  -> [B]
  FF loss:   positive examples should have G > theta, negatives G < theta.
             L = softplus(-(G_pos - theta)) + softplus(+(G_neg - theta))
             (softplus(u) = log(1+e^u), so this is logistic on the margin.)
  d L / d G  = -sigmoid(theta - G_pos) for positives   = sigmoid(G_pos-theta)-1
             = +sigmoid(G_neg - theta) for negatives
  d G / d a  = (2/d_out) a
  d a / d z  = 1[z > 0]
  d z / d W  = x ,   d z / d b = 1
  =>  dL/dz = (dL/dG) * (2/d_out) * a * 1[z>0]          ([B, d_out], call it 'delta')
      dL/dW = delta^T @ x   (sum over batch)             ([d_out, d_in])
      dL/db = sum_B delta                                 ([d_out])

All of the above is plain tensor algebra; we compute it explicitly. There is
no computational graph and no reverse-mode AD.
"""
from __future__ import annotations
import math
import torch

torch.autograd.set_grad_enabled(False)  # belt-and-suspenders: AD globally OFF


def layernorm_rows(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Length-normalize each row so goodness cannot trivially leak through depth
    (Hinton 2022, sec 3). Returns x scaled to unit RMS per row."""
    rms = x.pow(2).mean(dim=-1, keepdim=True).add(eps).sqrt()
    return x / rms


class FFLinearLayer:
    """One Forward-Forward trained layer: z = x W^T + b ; a = relu(z).

    Holds plain (requires_grad=False) tensors and updates them with a
    manually-derived local rule. Optionally keeps an EMA second-moment scaler
    (an RMSProp-style *local* preconditioner that we also derive by hand; it is
    NOT a standard optimizer object and uses no autograd)."""

    def __init__(self, d_in: int, d_out: int, theta: float = 2.0,
                 lr: float = 0.03, device="cpu", dtype=torch.float32,
                 seed: int | None = None, precondition: bool = True):
        g = torch.Generator(device="cpu")
        if seed is not None:
            g.manual_seed(seed)
        # He/Kaiming random init from a verifiable seed (zero pretrained weights).
        std = math.sqrt(2.0 / d_in)
        self.W = (torch.randn(d_out, d_in, generator=g) * std).to(device=device, dtype=dtype)
        self.b = torch.zeros(d_out, device=device, dtype=dtype)
        self.theta = theta
        self.lr = lr
        self.d_out = d_out
        self.precondition = precondition
        # local preconditioner state (hand-rolled, optional)
        self.vW = torch.zeros_like(self.W)
        self.vb = torch.zeros_like(self.b)
        self.beta = 0.9
        self.eps = 1e-8

    def num_params(self) -> int:
        return self.W.numel() + self.b.numel()

    def forward(self, x: torch.Tensor, normalize_in: bool = True):
        """Return (a, cache). cache holds detached tensors for the local update."""
        x_in = layernorm_rows(x) if normalize_in else x
        z = x_in @ self.W.t() + self.b
        a = torch.relu(z)
        cache = (x_in, z, a)
        return a, cache

    @staticmethod
    def goodness(a: torch.Tensor) -> torch.Tensor:
        """Per-example goodness G = mean_j a_j^2  -> shape [B]."""
        return a.pow(2).mean(dim=-1)

    def local_loss(self, a_pos: torch.Tensor, a_neg: torch.Tensor):
        """FF logistic loss + its derivative wrt goodness. Pure tensor algebra."""
        Gp = self.goodness(a_pos)
        Gn = self.goodness(a_neg)
        # softplus margins
        Lp = torch.nn.functional.softplus(-(Gp - self.theta))
        Ln = torch.nn.functional.softplus(+(Gn - self.theta))
        loss = (Lp + Ln).mean()
        # dL/dG (closed form)
        dGp = torch.sigmoid(Gp - self.theta) - 1.0   # [B]
        dGn = torch.sigmoid(Gn - self.theta)          # [B]
        return loss, (Gp, Gn, dGp, dGn)

    def _grad_from_cache(self, cache, dG: torch.Tensor):
        """Manual dL/dW, dL/db for one (pos or neg) pass. dG: [B]."""
        x_in, z, a = cache
        B = a.shape[0]
        # dL/da = dG * (2/d_out) * a   ; broadcast dG over feature dim
        dLda = (dG.unsqueeze(1) * (2.0 / self.d_out)) * a
        # through relu
        delta = dLda * (z > 0).to(a.dtype)            # [B, d_out]
        dW = delta.t() @ x_in / B                      # [d_out, d_in]
        db = delta.mean(dim=0)                         # [d_out]
        return dW, db

    def update(self, cache_pos, cache_neg, dGp, dGn):
        """Apply one manual local gradient step. Returns grad-norm for logging."""
        dWp, dbp = self._grad_from_cache(cache_pos, dGp)
        dWn, dbn = self._grad_from_cache(cache_neg, dGn)
        dW = dWp + dWn
        db = dbp + dbn
        if self.precondition:
            # hand-rolled RMSProp-style local scaling (no autograd, no optimizer obj)
            self.vW.mul_(self.beta).add_(dW.pow(2), alpha=1 - self.beta)
            self.vb.mul_(self.beta).add_(db.pow(2), alpha=1 - self.beta)
            stepW = dW / (self.vW.sqrt() + self.eps)
            stepb = db / (self.vb.sqrt() + self.eps)
        else:
            stepW, stepb = dW, db
        self.W.add_(stepW, alpha=-self.lr)
        self.b.add_(stepb, alpha=-self.lr)
        return float(dW.norm())
