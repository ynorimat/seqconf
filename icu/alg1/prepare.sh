#!/bin/bash
# Puts the files that run_all.py expects next to it. Run once, then: python run_all.py --quick (one repetition) or python run_all.py
cd "$(dirname "$0")" && mkdir -p refs && cp ../src/pack_physionet.py ../src/pn19_prep.py ../patient_order.txt . && cp ../../results/icu/confirm/CF_*.csv refs/ && echo ready
