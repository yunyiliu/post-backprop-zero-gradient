"""Tiny end-to-end test of FFLanguageModel on real text (char-level).
Confirms next-token CE / perplexity falls using only local zero-grad updates."""
import math, torch
from ff_lm import FFLanguageModel

assert not torch.is_grad_enabled()
torch.manual_seed(0)

text = (open(__file__).read() + " ") * 12          # use this source file as corpus
chars = sorted(set(text)); V = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
print(f"corpus chars={len(text)} vocab={V}")

T = 64
def batch(n=32):
    ix = torch.randint(0, len(data) - T - 1, (n,))
    x = torch.stack([data[i:i + T] for i in ix])
    # negatives: corrupt 30% of positions with random tokens
    neg = x.clone()
    mask = torch.rand_like(x.float()) < 0.3
    neg[mask] = torch.randint(0, V, (int(mask.sum()),))
    return x, neg

m = FFLanguageModel(vocab=V, d_model=128, n_layers=3, ksize=4, ctx=T, lr=0.05, theta=1.0)
print(f"params={m.num_params():,}")

for step in range(800):
    x, neg = batch()
    d = m.train_step(x, neg)
    if step % 100 == 0 or step == 799:
        print(f"step {step:4d}  ff_loss={d['ff_loss']:.3f}  CE={d['ce']:.3f}  ppl={d['ppl']:.2f}")

# generation sanity
prompt = torch.tensor([[stoi[c] for c in "def "]], dtype=torch.long)
out = m.generate(prompt, n=60, temp=0.7)[0].tolist()
gen = "".join(chars[i] for i in out)
print("SAMPLE:", repr(gen))
print("\nLM SMOKE done (autograd OFF throughout).")
