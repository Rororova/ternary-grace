"""How many vocabulary rows survive a guaranteed error bound, per head-compression format?

For a quantized row e~ with group scale s_g (round-to-nearest), |e - e~| <= s_g/2 per element, so for input x:
    |logit - approx| <= sum_g (s_g / 2) * ||x_g||_1      (worst case, no assumptions)
Candidates = rows whose (approx + bound) >= max over rows of (approx - bound). Rescoring only these in bf16
gives exactly the argmax of the full-precision head.
"""
import sys, torch
sys.path.insert(0, "ref"); import ref
W = ref.Weights("models/bitnet-2b4t")
from tokenizers import Tokenizer
tok = Tokenizer.from_file("models/bitnet-2b4t/tokenizer.json")
text = open(__file__).read()[:1500] + " The capital of France is Paris. In 1492 Columbus sailed the ocean blue. def f(x): return x*2"
ids = torch.tensor(tok.encode(text).ids[:160], device="cuda")
# capture final normed hidden states
c = W.cfg; xs = {}
orig = ref.rmsnorm
def hook(x, w, eps):
    y = orig(x, w, eps)
    if w is W["model.norm.weight"]: xs["x"] = y
    return y
ref.rmsnorm = hook
with torch.no_grad(): ref.forward(W, ids)
X = xs["x"]                                    # [T, D]
E = W["model.embed_tokens.weight"]             # [V, D] fp32 copy of bf16
exact = X @ E.T
top = exact.argmax(-1)
for bits, G in [(8, 2560), (8, 128), (8, 32), (4, 128), (4, 64), (4, 32)]:
    qmax = 2 ** (bits - 1) - 1
    Eg = E.view(E.shape[0], -1, G)
    s = Eg.abs().amax(-1, keepdim=True).clamp(min=1e-12) / qmax
    Eq = (Eg / s).round().clamp(-qmax - 1, qmax) * s
    approx = X @ Eq.view_as(E).T
    xg = X.view(X.shape[0], -1, G).abs().sum(-1)               # [T, ngroups]  ||x_g||_1
    bound = (s.squeeze(-1) / 2) @ xg.T                          # [V, T]
    bound = bound.T * 1.0001 + 1e-4                             # small margin for fp32 summation
    lo = (approx - bound).amax(-1, keepdim=True)
    cand = (approx + bound >= lo).sum(-1).float()
    actual = (approx - exact).abs().amax(-1)
    ok = (approx.argmax(-1) == top).float().mean()
    bytes_ = E.numel() * bits / 8 + E.shape[0] * (2560 // G) * 2
    print(f"int{bits} group {G:4d}: {bytes_/1e6:6.0f} MB | candidates median {cand.median():7.0f} p90 {cand.quantile(.9):7.0f} max {cand.max():7.0f}"
          f" | worst-case bound {bound.mean():.3f} vs real max err {actual.mean():.3f} | argmax already right {ok:.3f}")
