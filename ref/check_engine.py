"""Compare engine logits (tg logits mode) with ref.py at every position: top-1 agreement and logit error."""
import subprocess, sys, tempfile, numpy as np, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); import ref
from tokenizers import Tokenizer
md, tg_bin, tgf = sys.argv[1], sys.argv[2], sys.argv[3]
text = sys.argv[4] if len(sys.argv) > 4 else ("The history of the Roman Empire spans many centuries. It began when Augustus became the first emperor "
        "in 27 BC, and in the West it ended in 476 AD. def fib(n):\n    if n < 2:\n        return n\n    return")
ids = Tokenizer.from_file(f"{md}/tokenizer.json").encode(text).ids
out = str(Path(tempfile.mkdtemp()) / "tg_logits.f32")
subprocess.run([tg_bin, tgf, "logits", out, *map(str, ids)], check=True, capture_output=True)
le = torch.from_numpy(np.fromfile(out, np.float32).reshape(len(ids), -1))
W = ref.Weights(md)
with torch.no_grad(): lr = ref.forward(W, torch.tensor(ids, device="cuda")).cpu()
agree = (le.argmax(-1) == lr.argmax(-1)).float()
print(f"tokens {len(ids)}  top-1 agreement engine vs ref: {agree.mean():.3f}  (mismatch at {agree.eq(0).nonzero().flatten().tolist()})")
print(f"max |logit diff| {(le-lr).abs().max():.4f}  mean {(le-lr).abs().mean():.5f}  logit std {lr.std():.2f}")
