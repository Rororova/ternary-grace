# Commands run by bench/clean_session.sh (cwd = repo root). Example: ours vs Microsoft's GPU pipeline.
OUT=$1; P="128000 791 6864 315 9822 374"; ROOT=$(pwd)
for r in 1 2 3; do echo "== ternary-grace gen 128 (run $r)"; engine/tg models/bitnet-2b4t.tg gen 128 $P | tail -1; done
echo "== kernel bench vs Microsoft W2A8"; engine/kbench
for r in 1 2; do echo "== Microsoft GPU pipeline gen 128 (run $r)"
  (cd compare/BitNet/gpu && PYTHONPATH=$ROOT/compare/xf_shim $ROOT/compare/venv-ms/bin/python $ROOT/compare/ms_bench.py 2>&1 | grep -E "\[decode\]|graph replay"); done
echo "== done $(date -u +%T)"
