"""Smoke test: a stack of FF layers learns to separate pos/neg goodness using
ONLY hand-derived local updates. Asserts autograd is off and weights move.

Task: pos and neg vectors are BOTH unit-norm (so raw length is uninformative);
they differ only in WHICH subspace their energy lives in. FF must learn a W that
projects onto the positive subspace -> higher goodness for positives.
"""
import torch
from ff_core import FFLinearLayer

torch.manual_seed(0)
assert not torch.is_grad_enabled(), "autograd must be globally disabled"

D = 64
K = 8
# Two fixed orthogonal-ish subspaces.
torch.manual_seed(1)
Upos = torch.randn(D, K); Upos /= Upos.norm(dim=0, keepdim=True)
Uneg = torch.randn(D, K); Uneg /= Uneg.norm(dim=0, keepdim=True)

def make_batch(n=256):
    cp = torch.randn(n, K); xp = cp @ Upos.t()
    cn = torch.randn(n, K); xn = cn @ Uneg.t()
    xp = xp / xp.norm(dim=1, keepdim=True)   # unit norm -> length uninformative
    xn = xn / xn.norm(dim=1, keepdim=True)
    return xp, xn

# Layer 0 sees raw (already unit-norm) input; deeper layers re-normalize.
layers = [FFLinearLayer(D, D, seed=i, lr=0.05, theta=0.5) for i in range(3)]
W0 = layers[0].W.clone()

def run_stack(hp, hn):
    for i, L in enumerate(layers):
        hp, _ = L.forward(hp, normalize_in=(i > 0))
        hn, _ = L.forward(hn, normalize_in=(i > 0))
    return hp, hn

for step in range(600):
    pos, neg = make_batch()
    hp, hn = pos, neg
    total = 0.0
    for i, L in enumerate(layers):
        ap, cp = L.forward(hp, normalize_in=(i > 0))
        an, cn = L.forward(hn, normalize_in=(i > 0))
        loss, (Gp, Gn, dGp, dGn) = L.local_loss(ap, an)
        L.update(cp, cn, dGp, dGn)
        total += float(loss)
        hp, hn = ap, an
    if step % 150 == 0 or step == 599:
        pos, neg = make_batch(512)
        hp, hn = run_stack(pos, neg)
        Gp = FFLinearLayer.goodness(hp).mean().item()
        Gn = FFLinearLayer.goodness(hn).mean().item()
        print(f"step {step:4d}  loss/layer={total/len(layers):.4f}  "
              f"G_pos={Gp:.4f}  G_neg={Gn:.4f}  sep={Gp-Gn:+.4f}")

moved = (layers[0].W - W0).abs().mean().item()
print(f"\nweights moved (mean |dW|)={moved:.5f}")
assert moved > 1e-4, "weights did not update"
pos, neg = make_batch(2048)
hp, hn = run_stack(pos, neg)
Gp = FFLinearLayer.goodness(hp); Gn = FFLinearLayer.goodness(hn)
sep = (Gp.mean() - Gn.mean()).item()
# classification accuracy by thresholding goodness at midpoint
thr = 0.5 * (Gp.mean() + Gn.mean())
acc = ((Gp > thr).float().mean() + (Gn < thr).float().mean()).item() / 2
print(f"final goodness separation = {sep:+.4f}   pos/neg acc = {acc*100:.1f}%")
assert sep > 0.02 and acc > 0.7, "FF failed to separate pos/neg"
print("\nSMOKE PASS: local FF updates learn with autograd OFF.")
