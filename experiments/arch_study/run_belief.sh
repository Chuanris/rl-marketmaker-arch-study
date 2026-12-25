#!/usr/bin/env bash
# Experiment in DESIGN_belief.md. Usage: PY=python bash run_belief.sh
cd "$(dirname "$0")"; mkdir -p out; export PY=${PY:-python} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONWARNINGS=ignore
G=GRU:base:0,GRU:aux:0,GRU:fix:0.05,GRU:fix:0.15,GRU:fix:0.4,GRU:adapt:0.1,GRU:adapt:0.3,GRU:adapt:0.8
W=TempT:base:0,TempT:fix:0.15,TempT:adapt:0.3
{ for s in 6 7 8 9 10 11; do echo "bel_mix_s$s --env mix --seeds $s --arms $G --iters 200 --eps 129 --eval 3984"; done
  for s in 6 7 8 9 10 11; do echo "bel_strategic_s$s --env strategic --seeds $s --arms $G --iters 160 --eps 128 --eval 2000"; done
  for s in 6 7 8 9 10 11; do echo "belT_mix_s$s --env mix --seeds $s --arms $W --iters 200 --eps 129 --eval 3984"; done
} | xargs -P "${JOBS:-6}" -L 1 sh -c 'n=$1; shift; "$PY" train_belief.py --out out/$n "$@" > out/$n.log 2>&1 || echo "FAILED $n"' _
