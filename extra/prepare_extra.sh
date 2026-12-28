#!/bin/bash
# Prepares this folder for runner.py (additional experiments X1 and X2, Appendix C.7-C.8): builds the tumour program,
# copies the X1 script and the two cohorts (built as described at the top of icu/scripts/run_icu.sh), and the published
# results used by aggregate.py for its agreement checks.
set -e
cd "$(dirname "$0")"
mkdir -p bin icu refs/icu_confirm refs/tumour
gcc -O2 -ffp-contract=off -o bin/seqconf_main ../tumour/src/seqconf_main.c -lm
cp ../icu/src/pn19_multiverse.py icu/
cp ../icu/data/cohort_L19.npz ../icu/data/cohort_L25.npz icu/
cp ../results/icu/confirm/CF_*.csv refs/icu_confirm/
for f in E1_A_none E1_A_radio1 E1_B_none E1_B_radio1; do cp ../results/tumour/raw/$f.csv refs/tumour/; done
# first two repetitions of the published policy-A run, for the check of the build (ICE estimators skipped)
SKIP_ICE=1 RAW_OUT=refs/tumour/check_E1_A_none_r01_linux.csv REP_START=0 REP_END=2 \
    bin/seqconf_main 100 5000 10 15 0 15 none 5 6.5 1 2701 0.01 0 10000 > /dev/null
echo ready
