#!/usr/bin/env bash
# Experiment in DESIGN_long.md. Run it again after an interruption: finished jobs are skipped, others continue from their last checkpoint.
# Usage: PY=python bash run_long.sh
cd "$(dirname "$0")"; mkdir -p out; export PY=${PY:-python} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONWARNINGS=ignore
{ for s in 12 13 14 15 16 17; do echo "long1_mix_s$s --seed $s --arms TempT --iters 200"; done
  for s in 12 13 14 15 16 17; do echo "long10_mix_s$s --seed $s --arms MLP,GRU,TempT --iters 2000"; done
} | xargs -P "${JOBS:-6}" -L 1 sh -c 'n=$1; shift; [ -f out/$n.npz ] || "$PY" train_long.py --out out/$n "$@" >> out/$n.log 2>&1 || echo "FAILED $n"' _
