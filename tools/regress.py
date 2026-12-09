"""Compare two engine builds token by token, and report their speed.

    python tools/regress.py MODEL_DIR MODEL.tg OLD_BIN NEW_BIN [N]

A binary may be written BIN@FILE.tg to run it on another model file (e.g. the base-3 conversion), and prefixed
with sgen: to use speculative decoding (e.g. sgen:engine/tg@models/bitnet-2b4t-b3.tg).

Runs `gen N` on a fixed set of prompts with both binaries. Identical ids mean the new build computes the same
thing; a change that is meant to be bit-identical (same arithmetic in the same order) must show no divergence.
For changes that alter rounding on purpose, use ref/check_engine.py instead: the target there is the reference.
"""
import re
import subprocess
import sys

from tokenizers import Tokenizer

PROMPTS = [
    "The capital of France is",
    "def quicksort(arr):\n    \"\"\"Sort a list.\"\"\"\n",
    "Once upon a time, in a village at the edge of a great forest,",
    "The three laws of thermodynamics are",
    "Q: What is 17 * 23?\nA:",
]


def run(binary, tgf, n, ids):
    mode = "gen"
    if binary.startswith("sgen:"):
        mode, binary = "sgen", binary[5:]
    if "@" in binary:
        binary, tgf = binary.split("@", 1)
    out = subprocess.run([binary, tgf, mode, str(n), *map(str, ids)], check=True, capture_output=True, text=True).stdout
    toks = [int(t) for t in re.search(r"ids:(.*)", out).group(1).split()]
    tps = float(re.search(r"([\d.]+) tok/s\s*$", out.strip()).group(1))
    spec = re.search(r"([\d.]+) tokens/step", out)
    if spec:
        print(f"    ({spec.group(1)} tokens per step)", end="")
    return toks, tps


def main(md, tgf, old, new, n=256):
    tok = Tokenizer.from_file(f"{md}/tokenizer.json")
    same = 0
    for p in PROMPTS:
        ids = [128000] + tok.encode(p, add_special_tokens=False).ids
        a, ta = run(old, tgf, n, ids)
        b, tb = run(new, tgf, n, ids)
        div = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        same += div is None
        status = "identical" if div is None else f"diverges at token {div}"
        print(f"{p[:40]!r:44} old {ta:6.1f} tok/s  new {tb:6.1f} tok/s  {status}")
    print(f"{same}/{len(PROMPTS)} prompts identical over {n} tokens")


if __name__ == "__main__":
    main(*sys.argv[1:5], *(int(a) for a in sys.argv[5:6]))
