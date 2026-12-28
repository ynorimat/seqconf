#!/bin/bash
# Prepare the Causal Transformer runs (run on the Linux side; the binaries are bitwise reproducible across
# machines, so the cloud calibration regenerates exactly these patients and checks the CRC of each unit file).
# usage: bash prepare_ct_runs.sh <name> [rep_start rep_end]
#   name A: repository policy (mean diameter, gamma 10, window 15), n = 5000
#   name B: growth-triggered policy (kappa 20, c0 0.03, noise 0.03), n = 10000
set -e
cd "$(dirname "$0")"
BIN=${BIN:-../bin}
mkdir -p $BIN
gcc -O2 -ffp-contract=off -o $BIN/seqconf_main ../src/seqconf_main.c -lm
gcc -O2 -ffp-contract=off -o $BIN/ct_trainset ../src/ct_trainset.c -lm
REPS=100; NT=10000; T0=15; KM=5
case "$1" in
  A) mode=0; g=10; w=15; inc=0; c0=6.5;  nz=0.01; n=5000;  sd=2701; tsd=3701 ;;
  B) mode=1; g=20; w=1;  inc=1; c0=0.03; nz=0.03; n=10000; sd=2702; tsd=3711 ;;
  *) echo "unknown setting $1"; exit 1 ;;
esac
d=ct_runs/$1; mkdir -p $d/units
R0=${2:-0}; R1=${3:-$REPS}
if [ ! -f $d/train.bin ]; then
  $BIN/ct_trainset 10000 60 $g $w $inc $c0 $nz $mode $tsd $d/train.bin
  $BIN/ct_trainset 1000 60 $g $w $inc $c0 $nz $mode $((tsd+1)) $d/val.bin
fi
cat > $d/setting.json <<JSON
{"name": "$1", "policy_mode": $mode, "gamma": $g, "win": $w, "incl": $inc, "c0": $c0, "noise": $nz,
 "n": $n, "n_test": $NT, "seed": $sd, "reps": $REPS, "T0": $T0, "Kmax": $KM, "train_seed": $tsd,
 "targets": ["none", "radio1"], "hparams": "1", "ct_seed": 10, "epochs": 150,
 "calibration_cmd": "MU_MODE=ext MU_DIR=<run>/mu ./seqconf_main $REPS $n $g $w $inc $T0 <target> $KM $c0 1 $sd $nz $mode $NT"}
JSON
REP_START=$R0 REP_END=$R1 MU_MODE=dump MU_DIR=$d/units $BIN/seqconf_main $REPS $n $g $w $inc $T0 none $KM $c0 1 $sd $nz $mode $NT 2>> $d/dump.log
ls $d/units | wc -l
