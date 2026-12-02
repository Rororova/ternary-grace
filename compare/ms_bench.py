"""Run microsoft/BitNet's own GPU pipeline (gpu/generate.py FastGen) on the ternary-grace test prompt.
Reports their Stats phases (wall clock, includes their per-token Python loop) and a pure CUDA-graph replay rate."""
import os, sys, time, torch
sys.argv = sys.argv[:1]
sys.path.insert(0, os.getcwd())
import generate as G
N = int(os.environ.get("MS_GEN", "128"))
prompt = [128000, 791, 6864, 315, 9822, 374]
torch.cuda.set_device(0)
g = G.FastGen.build("./checkpoints/", G.GenArgs(prompt_length=len(prompt), gen_length=N), "cuda:0")
g.tokenizer.eot_id = getattr(g.tokenizer, "eot_id", 128009)  # their generate_all expects it; plain Tokenizer lacks it
for rep in range(2):
    stats, out = g.generate_all([prompt], use_cuda_graphs=True, use_sampling=False)
print("text:", repr(g.tokenizer.decode(out[0])[:200]))
for ph in stats.phases: print(ph.show())
# pure decode-graph replay, same shapes, kv length held mid-sequence
tok = torch.tensor([12366], dtype=torch.int, device="cuda"); kv = torch.tensor([len(prompt) + N // 2], dtype=torch.int32, device="cuda")
for _ in range(20): g._generate_compile_model(tok, kv)
a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
a.record()
for _ in range(200): g._generate_compile_model(tok, kv)
b.record(); torch.cuda.synchronize()
ms = a.elapsed_time(b) / 200
print(f"graph replay only: {ms:.3f} ms/token, {1000/ms:.1f} tok/s")
