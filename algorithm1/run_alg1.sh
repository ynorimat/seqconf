#!/bin/bash
# Algorithm 1 exactly as stated (Appendix C.11, Table 23): the four main settings of the tumour benchmark with the random numbers of the published runs.
# usage: bash run_alg1.sh WORK [PARALLEL] [REPS]     (100 repetitions in the paper; about 25 core-minutes)
# Writes WORK/raw (one CSV per setting) and WORK/summary_alg1.csv.
set -e
H=$(cd "$(dirname "$0")" && pwd); mkdir -p "${1:?output folder}"/{parts,raw,log}; W=$(cd "$1" && pwd); PAR=${2:-4}; R=${3:-100}
gcc -O2 -ffp-contract=off -w -o "$W/m10" "$H/seqconf_main_v10.c" -lm
cd "$W"
for i in 0 1 2 3; do
s=$((i*R/4)); e=$(((i+1)*R/4))
[ "$s" -lt "$e" ] || continue
echo "E1_B_none $s $e 10000 20 1 1 none 0.03 2702 0.03 1"
echo "E1_A_none $s $e 5000 10 15 0 none 6.5 2701 0.01 0"
echo "E1_B_radio1 $s $e 10000 20 1 1 radio1 0.03 2702 0.03 1"
echo "E1_A_radio1 $s $e 5000 10 15 0 radio1 6.5 2701 0.01 0"
done | xargs -P "$PAR" -L 1 bash -c 'SKIP_ICE=1 SKIP_BA=1 REP_START=$1 REP_END=$2 RAW_OUT=parts/$0_$1.csv ./m10 100 $3 $4 $5 $6 15 $7 5 $8 1 $9 ${10} ${11} 10000 > log/$0_$1.txt 2> log/$0_$1.log'
for k in E1_A_none E1_A_radio1 E1_B_none E1_B_radio1; do awk 'FNR>1 || NR==1' $(ls parts/${k}_*.csv | sort -t_ -k4 -n) > raw/$k.csv; done
python3 "$H/summarise_alg1.py" raw "$H/../results/tumour/raw" summary_alg1.csv
