#!/bin/bash
# Tumour benchmark: all settings of the paper with the linear point predictor (100 repetitions each).
# usage: bash run_tumour.sh [REP_END] [PARALLEL]     (REP_END < 100 runs only the first repetitions)
# Writes ../out/{raw,summ,log,diag,sd,ba}/<setting>.csv. Every run also produces the rounded-level (*_trunc_g) and
# bound-aware (*_trunc_b) estimators and the diagnostics used in Appendix C; the standard deviations of the sampling
# term (sd/) are analysed for the first 20 repetitions only.
set -e
cd "$(dirname "$0")"
REP_END=${1:-100}; PAR=${2:-2}
mkdir -p ../bin ../out/{raw,summ,log,diag,sd,ba}
gcc -O2 -ffp-contract=off -o ../bin/seqconf_main ../src/seqconf_main.c -lm
# columns: name reps n gamma(kappa) win incl target c0 seed noise policy_mode
cat <<LIST | REP_END=$REP_END xargs -P $PAR -L 1 bash -c 'RAW_OUT=../out/raw/$0.csv DIAG_OUT=../out/diag/$0.csv SD_OUT=../out/sd/$0.csv BA_OUT=../out/ba/$0.csv ../bin/seqconf_main $1 $2 $3 $4 $5 15 $6 5 $7 1 $8 $9 ${10} 10000 > ../out/summ/$0.csv 2> ../out/log/$0.log'
E1_B_none          100 10000 20 1  1 none   0.03  2702 0.03 1
E1_B_radio1        100 10000 20 1  1 radio1 0.03  2702 0.03 1
E1_A_none          100 5000  10 15 0 none   6.5   2701 0.01 0
E1_A_radio1        100 5000  10 15 0 radio1 6.5   2701 0.01 0
E2_B_none_k5       100 10000 5  1  1 none   0.115 2711 0.03 1
E2_B_none_k10      100 10000 10 1  1 none   0.052 2712 0.03 1
E2_B_none_k40      100 10000 40 1  1 none   0.025 2714 0.03 1
E2_B_none_k80      100 10000 80 1  1 none   0.025 2715 0.03 1
E3_B_none_n2000    100 2000  20 1  1 none   0.03  2721 0.03 1
E3_B_none_n5000    100 5000  20 1  1 none   0.03  2722 0.03 1
E3_B_none_n20000   100 20000 20 1  1 none   0.03  2724 0.03 1
LIST
python3 ../src/aggregate.py ../out/raw > ../out/summary.csv
