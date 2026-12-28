#!/bin/bash
# Appendix C.5: COPP following the authors' pipeline. Arguments: reps B0 B1 E0 E1 G DET n
set -e
cd "$(dirname "$0")"
gcc -O3 -march=native -o copp_faithful copp_faithful.c -lm
mkdir -p out
cat <<LIST | xargs -P 2 -L 1 bash -c './copp_faithful $1 $2 $3 $4 $5 $6 $7 $8 > out/$0.csv'
pub_n2000   2000 -0.5 1 -0.5 0.5 0.1 0 2000
pub_n20000  300  -0.5 1 -0.5 0.5 0.1 0 20000
S1_n2000    2000 -0.5 3 -0.5 0.5 0.1 0 2000
S1_n20000   300  -0.5 3 -0.5 0.5 0.1 0 20000
S2_n2000    2000 -0.5 3 -0.5 -3 0.1 0 2000
S2_n20000   300  -0.5 3 -0.5 -3 0.1 0 20000
S3_n2000    2000 -0.5 3 -0.5 0.5 0.5 1 2000
S3_n20000   300  -0.5 3 -0.5 0.5 0.5 1 20000
LIST
