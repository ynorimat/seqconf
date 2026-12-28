#!/bin/bash
# Tumour benchmark with the Causal Transformer as point predictor (Table 11). Needs a GPU and a clone of the public
# Causal Transformer code (we used commit c49a24f with PyTorch 1.10.2, CUDA 11.3); set CT_DIR to the clone.
#   1. bash ../ct/prepare_ct_runs.sh A ; bash ../ct/prepare_ct_runs.sh B       (factual training data and unit files)
#   2. python ../ct/ct_mu.py --run ../ct/ct_runs/A ; python ../ct/ct_mu.py --run ../ct/ct_runs/B
#      log-volume variant: make ../ct/ct_runs/A_log/setting.json a copy of ct_runs/A/setting.json with
#      "outcome_transform": "log" and "data_from": "../A" (same for B), then run ct_mu.py on A_log and B_log
#   3. this script (calibration with the stored predictions)
set -e
cd "$(dirname "$0")"
mkdir -p ../bin ../out/{raw,summ,log}
gcc -O2 -ffp-contract=off -o ../bin/seqconf_main ../src/seqconf_main.c -lm
cat <<LIST | xargs -P 2 -L 1 bash -c 'MU_LABEL=$2 MU_MODE=ext MU_DIR=../ct/ct_runs/$1/mu RAW_OUT=../out/raw/$0.csv ../bin/seqconf_main $3 $4 $5 $6 $7 15 $8 5 $9 1 ${10} ${11} ${12} 10000 > ../out/summ/$0.csv 2> ../out/log/$0.log'
E1_A_none_ct       A     ct    100 5000  10 15 0 none   6.5  2701 0.01 0
E1_A_radio1_ct     A     ct    100 5000  10 15 0 radio1 6.5  2701 0.01 0
E1_B_none_ct       B     ct    100 10000 20 1  1 none   0.03 2702 0.03 1
E1_B_radio1_ct     B     ct    100 10000 20 1  1 radio1 0.03 2702 0.03 1
E1_A_none_ctlog    A_log ctlog 100 5000  10 15 0 none   6.5  2701 0.01 0
E1_A_radio1_ctlog  A_log ctlog 100 5000  10 15 0 radio1 6.5  2701 0.01 0
E1_B_none_ctlog    B_log ctlog 100 10000 20 1  1 none   0.03 2702 0.03 1
E1_B_radio1_ctlog  B_log ctlog 100 10000 20 1  1 radio1 0.03 2702 0.03 1
LIST
