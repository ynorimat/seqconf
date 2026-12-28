#!/bin/bash
# Comparison with the intervals of G-Net (Appendix C.9). bash run_neural.sh WORK [REPS]     (REPS: 50 in the paper; about 1 CPU-minute per repetition and setting)
# The trained networks of the paper are in nets/ and are used as they are; RETRAIN=1 trains them again.
set -e
H=$(cd "$(dirname "$0")" && pwd); mkdir -p "${1:?folder for the intermediate files}"; W=$(cd "$1" && pwd); R=${2:-50}; PY=${PYTHON:-python3}
gcc -O2 -ffp-contract=off -w -o "$W/sim" "$H/seqconf_main_v8.c" -lm
dump() { mkdir -p "$W/$1"; MU_MODE=dumpfull MU_DIR="$W/$1" REP_START=0 REP_END=$2 "$W/sim" 100 "${@:3}" > /dev/null; }     # patients of repetitions 0 .. REPS-1
A="10 15 0 15"; B="20 1 1 15"
if [ "$RETRAIN" = 1 ]; then
  dump train_A 1 10000 $A none 5 6.5 1 3801 0.01 0 10; dump train_B 1 10000 $B none 5 0.03 1 3811 0.03 1 10; $PY "$H/run_gnet.py" train "$W"
else cp "$H"/nets/*.pt "$W/"; fi
for t in none radio1; do
  dump eval_A_$t $R 5000 $A $t 5 6.5 1 2701 0.01 0 10000; dump eval_B_$t $R 10000 $B $t 5 0.03 1 2702 0.03 1 10000
  for p in A B; do $PY "$H/run_gnet.py" eval "$W" "$W/out" $p $t 0 $R; done
done
cd "$W/out"; $PY -c "import glob, pandas as pd; pd.concat([pd.read_csv(f) for f in sorted(glob.glob('gnet_*_r*.csv'))]).sort_values(['policy','target','rep','variant','K','method']).to_csv('gnet_raw.csv', index=False)"
$PY "$H/summarise.py" gnet_raw.csv; $PY "$H/overlap_check.py" "$W" overlap.csv; $PY "$H/rare_check.py" "$W" gnet_raw.csv rare_check.csv $R
