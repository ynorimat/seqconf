#!/bin/bash
# The truncation level sqrt(n) (Appendix C.14, Table 29): the four main settings of the tumour benchmark with the random numbers of the published runs.
# usage: bash run_root.sh WORK [PARALLEL]     (100 repetitions; about 25 core-minutes)
# Writes WORK/raw (one CSV per setting, all methods). analysis/make_root_table.py uses the rows kept in results/root_level/raw.
set -e
H=$(cd "$(dirname "$0")" && pwd); mkdir -p "${1:?output folder}"/{parts,raw,log}; W=$(cd "$1" && pwd); PAR=${2:-4}
gcc -O2 -ffp-contract=off -w -o "$W/m11" "$H/seqconf_main_v11.c" -lm
cd "$W"
for i in $(seq 0 19); do s=$((i*5)); e=$((s+5))
echo "E1_B_none $s $e 10000 20 1 1 none 0.03 2702 0.03 1"
echo "E1_A_none $s $e 5000 10 15 0 none 6.5 2701 0.01 0"
echo "E1_B_radio1 $s $e 10000 20 1 1 radio1 0.03 2702 0.03 1"
echo "E1_A_radio1 $s $e 5000 10 15 0 radio1 6.5 2701 0.01 0"
done | xargs -P "$PAR" -L 1 bash -c '[ -f parts/$0_$1.csv ] || { SKIP_ICE=1 SKIP_BA=1 DIAG_OUT=log/diag_$0_$1.csv REP_START=$1 REP_END=$2 RAW_OUT=parts/$0_$1.tmp ./m11 100 $3 $4 $5 $6 15 $7 5 $8 1 $9 ${10} ${11} 10000 > log/$0_$1.txt 2> log/$0_$1.log && mv parts/$0_$1.tmp parts/$0_$1.csv; }'
for k in E1_A_none E1_A_radio1 E1_B_none E1_B_radio1; do awk 'FNR>1 || NR==1' $(ls parts/${k}_*.csv | sort -t_ -k4 -n) > raw/$k.csv; done
python3 - <<'E'
import glob, pandas as pd                                          # rows kept in results/root_level/raw
for f in sorted(glob.glob("raw/*.csv")):
    d = pd.read_csv(f, dtype=str, keep_default_na=False); d = d[d.method.str.contains("_alg1|_root") | (d.method == "oracle")]
    k = f[4:-4]; g = pd.concat([pd.read_csv(x, dtype=str) for x in glob.glob(f"log/diag_{k}_*.csv")])
    d.merge(g[["rep", "K", "trunc", "trunc_g"]], on=["rep", "K"], how="left").to_csv(f"raw/{k}_kept.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
E
