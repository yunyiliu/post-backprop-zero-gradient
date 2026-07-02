"""Verify the benchmark harness runs end-to-end on the tiny char-level model."""
import torch
from ff_lm import FFLanguageModel
import benchmarks as B

torch.manual_seed(0)
text = (open("ff_lm.py").read()) * 4
chars = sorted(set(text)); V = len(chars)
stoi = {c: i for i, c in enumerate(chars)}; itos = {i: c for c, i in stoi.items()}
encode = lambda s: [stoi.get(c, 0) for c in s]
decode = lambda ids: "".join(itos.get(i, "?") for i in ids)
data1d = torch.tensor(encode(text), dtype=torch.long)

T = 64
def batch(n=32):
    ix = torch.randint(0, len(data1d) - T - 1, (n,))
    x = torch.stack([data1d[i:i + T] for i in ix])
    neg = x.clone(); mask = torch.rand_like(x.float()) < 0.3
    neg[mask] = torch.randint(0, V, (int(mask.sum()),))
    return x, neg

m = FFLanguageModel(vocab=V, d_model=96, n_layers=2, ksize=4, ctx=T, lr=0.05)
for _ in range(300):
    x, neg = batch(); m.train_step(x, neg)

data = {
    "wikitext": data1d[:1500],
    "hellaswag": [{"context": "def forward", "endings": ["(self, x):", "qzx 99 !!"], "label": 0}],
    "piqa": [{"context": "import", "endings": [" torch", " zzqp"], "label": 0}],
    "mtbench": ["def ", "class "],
}
res = B.run_all(m, encode, decode, data)
for k, v in res.items():
    print(f"  {k:20s} = {v:.3f}")
print("BENCH SMOKE OK")
