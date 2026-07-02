"""Model configs. config_4b() instantiates >= 4,000,000,000 trainable params
(Required Element: Scale) while fitting in a 16GB T4 in fp16."""
from dataclasses import dataclass


@dataclass
class FFConfig:
    vocab: int = 32000
    d_model: int = 7680
    n_layers: int = 68    # layers alone (L*d^2) >= 4B, so scale holds for ANY vocab
    ksize: int = 4
    ctx: int = 256
    lr: float = 0.03
    theta: float = 1.0

    def param_count(self) -> int:
        V, d, L, K = self.vocab, self.d_model, self.n_layers, self.ksize
        emb = 2 * V * d                       # E_in + E_out
        kmix = L * d * K
        layers = L * (d * d + d)              # W [d,d] + bias
        return emb + kmix + layers

    def weight_bytes_fp16(self) -> float:
        return self.param_count() * 2

    def __str__(self):
        p = self.param_count()
        return (f"FFConfig(d={self.d_model}, L={self.n_layers}, V={self.vocab}, "
                f"ctx={self.ctx}) -> {p:,} params ({p/1e9:.3f}B), "
                f"{self.weight_bytes_fp16()/1e9:.2f} GB fp16 weights")


def config_4b() -> FFConfig:
    cfg = FFConfig(vocab=32000, d_model=7680, n_layers=68, ksize=4, ctx=256)
    assert cfg.param_count() >= 4_000_000_000, cfg.param_count()
    return cfg


def config_tiny() -> FFConfig:
    return FFConfig(vocab=512, d_model=128, n_layers=3, ksize=4, ctx=64, lr=0.05)


if __name__ == "__main__":
    print(config_tiny())
    print(config_4b())
