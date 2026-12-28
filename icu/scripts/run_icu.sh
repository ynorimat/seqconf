#!/bin/bash
# Semi-synthetic intensive-care benchmark (Table 4 and Appendix C).
# 1. Pack the downloaded training_setA / training_setB folders (PhysioNet/CinC Challenge 2019, CC BY 4.0) in the order
#    used in the paper, and build the two cohorts:
#      python ../src/pack_physionet.py training_setA training_setB ../data/physionet2019_training.psv.gz ../patient_order.txt
#      python ../src/pn19_prep.py ../data/physionet2019_training.psv.gz ../data/cohort_L19.npz --lmax 19
#      python ../src/pn19_prep.py ../data/physionet2019_training.psv.gz ../data/cohort_L25.npz --lmax 25
# 2. bash run_icu.sh [REPS] [PARALLEL]
# pn19_explore.py reproduces the exploratory run; pn19_confirm.py reproduces the pre-specified confirmation
# (pn19_exp_preregistered.py, fixed before it was run; see ../prespec_confirm_20261219_en.md) and adds the rounded and
# bound-aware levels and the diagnostics of Appendix C.
set -e
cd "$(dirname "$0")"
REPS=${1:-50}; PAR=${2:-2}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p ../out/explore ../out/confirm ../out/log
CF="--cohort ../data/cohort_L25.npz --t0 18 --kmax 6 --reps $REPS --n 6000 --n_test 8000 --seed 21 --dgp_seed 11 --f_vars MAP,O2Sat,Creatinine --h1_vars Resp,HR,Glucose --h2_vars Temp,DBP,Platelets"
cat <<LIST | xargs -P $PAR -L 1 bash -c 'if [ "$3" = confirm ]; then python ../src/pn19_confirm.py '"$CF"' --out ../out/confirm/$0.csv --target $1 --gamma $2 > ../out/log/$0.log 2>&1; else python ../src/pn19_explore.py --cohort ../data/cohort_L19.npz --out ../out/explore/$0.csv --reps '"$REPS"' --target $1 --gamma $2 --h2_vars SBP,Resp,O2Sat > ../out/log/$0.log 2>&1; fi'
CF_none_g1     none    1   confirm
CF_none_g2     none    2   confirm
CF_t1first_g1  t1first 1   confirm
CF_t1first_g2  t1first 2   confirm
PN_none_g05    none    0.5 explore
PN_none_g1     none    1   explore
PN_none_g2     none    2   explore
PN_none_g3     none    3   explore
PN_t1first_g1  t1first 1   explore
PN_t1first_g2  t1first 2   explore
LIST
