#!/bin/bash
# Table 6: C port against the Python original. PY_SIM: path to src/data/cancer_sim/cancer_simulation.py of the public
# Causal Transformer code.
set -e
cd "$(dirname "$0")"
mkdir -p ../bin ../out/validation
gcc -O2 -ffp-contract=off -o ../bin/sim_check ../src/sim_check.c -lm
for g in 0 2 10; do
  ../bin/sim_check 20000 $g 15 0 > ../out/validation/c_factual_gamma$g.csv
  python ../validation/py_stats.py ../validation/stubs "$PY_SIM" 20000 $g > ../out/validation/py_factual_gamma$g.csv
done
