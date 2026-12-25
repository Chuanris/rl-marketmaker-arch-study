#!/usr/bin/env bash
# Training for DESIGN_robust.md. Usage: PY=python bash run_robust.sh
cd "$(dirname "$0")"; mkdir -p out; export PY=${PY:-python} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONWARNINGS=ignore
for s in ${SEEDS:-0 1 2 3 4 5}; do echo "rob_mix_s$s --env mix --seeds $s --arms MLP:base:0,GRU:base:0,TempT:base:0,GRU:fix:0.15,GRU:adapt:0.3 --iters 200 --eps 129 --eval 3984"; done |
  xargs -P "${JOBS:-6}" -L 1 sh -c 'n=$1; shift; "$PY" train_robust.py --out out/$n "$@" > out/$n.log 2>&1 || echo "FAILED $n"' _
