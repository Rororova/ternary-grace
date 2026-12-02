"""Cross-check ref.py against Hugging Face transformers' BitNet model: per-position logit diff and top-1 agreement."""
import sys, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, str(Path(__file__).parent)); import ref
md = sys.argv[1]
text = ("The history of the Roman Empire spans many centuries. It began when Augustus became the first emperor "
        "in 27 BC, and in the West it ended in 476 AD. def fib(n):\n    if n < 2:\n        return n\n    return")
tok = AutoTokenizer.from_pretrained(md)
ids = tok(text, return_tensors="pt").input_ids.cuda()
hf = AutoModelForCausalLM.from_pretrained(md, torch_dtype=torch.bfloat16).cuda().eval()
with torch.no_grad(): lh = hf(ids).logits[0].float()
del hf; torch.cuda.empty_cache()
W = ref.Weights(md)
with torch.no_grad(): lr = ref.forward(W, ids[0])
agree = (lh.argmax(-1) == lr.argmax(-1)).float().mean().item()
print(f"tokens {ids.shape[1]}  top-1 agreement HF vs ref: {agree:.3f}")
print(f"max |logit diff| {(lh-lr).abs().max():.3f}   mean {(lh-lr).abs().mean():.4f}   logit std {lr.std():.2f}")
print("HF  greedy-next:", repr(tok.decode(lh[-1].argmax())), " ref:", repr(tok.decode(lr[-1].argmax())))
