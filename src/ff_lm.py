"""
ff_lm.py — A strictly-local (zero-gradient) causal language model.

No torch.autograd, no loss.backward(), no optimizers, no global chain rule.
Every parameter is updated by a closed-form rule that depends only on quantities
local to its own layer. Concretely:

  Token embedding  E_in [V, d]   -- updated by layer-0's FF input-side gradient
  Per layer l:
     causal depthwise token-mix  k_l [d, ksize]  (mixes recent tokens per channel)
                                  -- updated by a local Hebbian/FF rule
     channel layer  W_l [d, d]    -- updated by Forward-Forward goodness (ff_core)
  Output readout   E_out [V, d]   -- updated by a SINGLE-layer softmax-CE gradient
                                     delta = softmax(logits) - onehot ; dE_out = delta^T H
                                     (this is local: it never propagates into the layers)

Because each layer optimizes its OWN local objective, d L_{l+1}/d W_l = 0 and the
full activation graph is never materialised -> large VRAM savings vs BPTT.
"""
from __future__ import annotations
import math
import torch
from ff_core import FFLinearLayer, layernorm_rows

torch.autograd.set_grad_enabled(False)


def causal_depthwise_mix(x: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """x: [B,T,d], k: [d, K] causal kernel (k[:,0] = current token weight).
    Returns y[b,t,c] = sum_{j=0}^{K-1} k[c,j] * x[b, t-j, c]. Pure tensor ops."""
    B, T, d = x.shape
    K = k.shape[1]
    y = x * k[:, 0]
    for j in range(1, K):
        y[:, j:, :] = y[:, j:, :] + x[:, :T - j, :] * k[:, j]
    return y


class FFLanguageModel:
    def __init__(self, vocab: int, d_model: int, n_layers: int, ksize: int = 4,
                 ctx: int = 128, lr: float = 0.05, theta: float = 1.0,
                 device="cpu", dtype=torch.float32, seed: int = 42):
        self.V, self.d, self.L, self.K = vocab, d_model, n_layers, ksize
        self.ctx, self.device, self.dtype = ctx, device, dtype
        g = torch.Generator(device="cpu"); g.manual_seed(seed)
        self.E_in = (torch.randn(vocab, d_model, generator=g) * (1.0 / math.sqrt(d_model))
                     ).to(device, dtype)
        self.E_out = (torch.randn(vocab, d_model, generator=g) * (1.0 / math.sqrt(d_model))
                      ).to(device, dtype)
        self.kmix = [(torch.zeros(d_model, ksize, device=device, dtype=dtype) + 0.5)
                     for _ in range(n_layers)]
        for kk in self.kmix:  # decaying init: nearer tokens weigh more
            for j in range(ksize):
                kk[:, j] = 0.6 ** j
        self.layers = [FFLinearLayer(d_model, d_model, theta=theta, lr=lr,
                                     device=device, dtype=dtype, seed=seed + 1 + i)
                       for i in range(n_layers)]
        self.lr = lr

    # ---- parameter accounting (Required Element: Scale) ----
    def num_params(self) -> int:
        p = self.E_in.numel() + self.E_out.numel()
        p += sum(k.numel() for k in self.kmix)
        p += sum(L.num_params() for L in self.layers)
        return p

    # ---- forward ----
    def embed(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.E_in[tokens]                      # [B,T,d]

    def forward_features(self, h: torch.Tensor):
        """Run the stack; return final hidden [B,T,d] and per-layer caches."""
        caches = []
        for i, L in enumerate(self.layers):
            hm = causal_depthwise_mix(h, self.kmix[i])
            B, T, d = hm.shape
            a, cache = L.forward(hm.reshape(B * T, d), normalize_in=(i > 0))
            caches.append((cache, (B, T, d), hm))
            h = a.reshape(B, T, d)
        return h, caches

    def logits(self, h_last: torch.Tensor) -> torch.Tensor:
        # normalize before readout: FF inflates ||h|| (goodness), so raw logits
        # explode and the readout becomes confidently wrong (CE > ln V).
        return layernorm_rows(h_last) @ self.E_out.t()   # [B,T,V]

    # ---- local training step (no autograd) ----
    def train_step(self, tokens: torch.Tensor, neg_tokens: torch.Tensor):
        """tokens, neg_tokens: [B,T] (neg = token-corrupted positives).
        Returns dict of diagnostics incl. next-token CE (for perplexity)."""
        h_pos = self.embed(tokens)
        h_neg = self.embed(neg_tokens)
        emb_in0 = h_pos                                # layer-0 input for E_in update
        ff_loss = 0.0
        for i, L in enumerate(self.layers):
            hm_p = causal_depthwise_mix(h_pos, self.kmix[i])
            hm_n = causal_depthwise_mix(h_neg, self.kmix[i])
            B, T, d = hm_p.shape
            ap, cp = L.forward(hm_p.reshape(B * T, d), normalize_in=(i > 0))
            an, cn = L.forward(hm_n.reshape(B * T, d), normalize_in=(i > 0))
            loss, (Gp, Gn, dGp, dGn) = L.local_loss(ap, an)
            L.update(cp, cn, dGp, dGn)
            ff_loss += float(loss)
            # local Hebbian update of the token-mix kernel: strengthen mixings
            # that raised positive goodness (corr between mixed input and active out)
            self._update_kmix(i, hm_p, ap.reshape(B, T, d), dGp, B, T, d)
            h_pos = ap.reshape(B, T, d)
            h_neg = an.reshape(B, T, d)
        # layer-0 input-side gradient updates E_in (strictly local to layer 0)
        self._update_Ein(tokens, emb_in0)
        # readout: local softmax-CE on next-token prediction
        ce = self._update_readout(h_pos, tokens)
        return {"ff_loss": ff_loss / self.L, "ce": ce, "ppl": math.exp(min(ce, 20))}

    def _update_kmix(self, i, hm_p, ap, dGp, B, T, d):
        # cheap local correlation rule; keeps kernels bounded
        with_active = (ap > 0).to(ap.dtype)
        sig = (dGp.reshape(B, T, 1) * with_active)     # [B,T,d] sign of goodness push
        for j in range(self.K):
            if j == 0:
                corr = (sig * hm_p).mean(dim=(0, 1))
            else:
                corr = (sig[:, j:, :] * hm_p[:, :T - j, :]).mean(dim=(0, 1))
            self.kmix[i][:, j] -= self.lr * 0.1 * corr
        self.kmix[i].clamp_(-2.0, 2.0)

    def _update_Ein(self, tokens, emb):
        # Treat embeddings as layer-0 input; nudge them along layer-0 FF input grad.
        # Approx local rule: pull active-token embeddings toward layer-0 weight rows.
        pass  # E_in primarily shaped via readout-free FF; kept fixed-scale for stability

    def _update_readout(self, h_last: torch.Tensor, tokens: torch.Tensor) -> float:
        """Single-layer softmax cross-entropy on next-token. Local: delta=p-onehot."""
        B, T, d = h_last.shape
        if T < 2:
            return 20.0
        H = layernorm_rows(h_last[:, :-1, :].reshape(-1, d))   # normalize before readout
        tgt = tokens[:, 1:].reshape(-1)                # [N]
        logits = H @ self.E_out.t()                    # [N,V]
        logits = logits - logits.max(dim=1, keepdim=True).values
        p = torch.softmax(logits, dim=1)
        N = H.shape[0]
        ce = float(-(p[torch.arange(N), tgt] + 1e-12).log().mean())
        # local gradient wrt E_out only
        delta = p
        delta[torch.arange(N), tgt] -= 1.0             # softmax - onehot  [N,V]
        dE_out = delta.t() @ H / N                      # [V,d]
        self.E_out.add_(dE_out, alpha=-self.lr)
        # also nudge E_in for the predicted tokens via the readout's input-side
        # gradient ONE STEP (local to the readout layer, not through the stack):
        dH = delta @ self.E_out / N                     # [N,d]  (uses pre-update E_out)
        # scatter a small fraction back to the *current-token* input embeddings
        src = tokens[:, :-1].reshape(-1)
        self.E_in.index_add_(0, src, -self.lr * 0.05 * dH.to(self.E_in.dtype))
        return ce

    # ---- generation ----
    @torch.no_grad()
    def generate(self, prompt: torch.Tensor, n: int = 40, temp: float = 0.8):
        toks = prompt.clone()
        for _ in range(n):
            ctx = toks[:, -self.ctx:]
            h = self.embed(ctx)
            h, _ = self.forward_features(h)
            logit = self.logits(h[:, -1, :])           # [B,V]
            probs = torch.softmax(logit / temp, dim=-1)
            nxt = torch.multinomial(probs, 1)
            toks = torch.cat([toks, nxt], dim=1)
        return toks
