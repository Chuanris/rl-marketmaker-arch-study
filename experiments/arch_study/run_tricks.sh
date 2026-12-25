#!/usr/bin/env bash
# Experiment in DESIGN_tricks.md. Usage: PY=python bash run_tricks.sh
cd "$(dirname "$0")"; mkdir -p out; export PY=${PY:-python} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONWARNINGS=ignore
for s in ${SEEDS:-12 13 14 15 16 17}; do echo "tricks_mix_s$s --seed $s --arms MLP:now,MLP:lam,MLP:grow,MLP:both,GRU:now,GRU:lam,GRU:grow,GRU:both"; done |
  xargs -P "${JOBS:-6}" -L 1 sh -c 'n=$1; shift; "$PY" train_tricks.py --out out/$n "$@" > out/$n.log 2>&1 || echo "FAILED $n"' _
