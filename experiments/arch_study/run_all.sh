#!/usr/bin/env bash
# Re-train everything (about 8 h on 8 cores, 6 processes). Overwrites out/. Usage: PY=python bash run_all.sh
cd "$(dirname "$0")"; PY=${PY:-python}; mkdir -p out
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONWARNINGS=ignore PY
t() { echo "$1 --out out/$2 ${*:3}"; }
ALL=MLP,MLPBig,PoolT,LevelT,LevelNoAtt,GRU; B="--iters 160 --eps 128 --eval 2000"
{
for e in strategic noise flow; do
  t train.py main_${e}_a --env $e --seeds 0,1,2 --models $ALL $B
  t train.py main_${e}_b --env $e --seeds 3,4,5 --models $ALL $B
done
for e in noise flow; do
  t train.py orig_$e --env $e --seeds 0,1,2,3,4,5 --models MLP,PoolT --mode orig --obs orig $B
  t train.py mem_$e --env $e --seeds 0,1,2,3,4,5 --models TempT $B
done
t train.py mem_strategic_a --env strategic --seeds 0,1,2 --models TempT,MLPHist $B
t train.py mem_strategic_b --env strategic --seeds 3,4,5 --models TempT,MLPHist $B
t train_nodrift.py nodrift_strategic_a --env strategic --seeds 0,1,2 --models MLP,GRU $B
t train_nodrift.py nodrift_strategic_b --env strategic --seeds 3,4,5 --models MLP,GRU $B
for g in "0,1 a" "2,3 b" "4,5 c"; do set -- $g
  t train.py orig_strategic_$2 --env strategic --seeds $1 --models MLP,PoolT --mode orig --obs orig $B
  t train.py pen_strategic_$2 --env strategic --seeds $1 --models MLP,GRU --pen 0.05,0.15 $B
  t train.py long_strategic_$2 --env strategic --seeds $1 --models MLP,GRU,TempT --iters 320 --eps 128 --eval 2000
  t train_oracle.py oracle_strategic_$2 --env strategic --seeds $1 --models MLP $B
done
for s in 0 1 2 3 4 5; do t train_mix.py mix_mix_s$s --env mix --seeds $s --models MLP,EMA,GRU,TempT,MLPHist --iters 200 --eps 129 --eval 3984; done
} | xargs -P "${JOBS:-6}" -L 1 sh -c 'log=$(echo "$*" | sed "s/.*--out \([^ ]*\).*/\1.log/"); "$PY" "$@" > "$log" 2>&1 || echo "FAILED $*"' _
bash run_belief.sh; bash run_robust.sh; bash run_tricks.sh
"$PY" stress.py; "$PY" rule_trend.py; "$PY" rule_stress.py; "$PY" why_random.py > out/why_random.txt
"$PY" compare.py; "$PY" make_flowchart.py
