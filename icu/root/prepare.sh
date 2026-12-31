#!/bin/bash
# Puts the files that run_all.py expects next to it. Run once, then: python run_all.py --quick (one repetition) or python run_all.py
# refs/: the rows of the published run that this program also writes (the other methods of that run are left out).
cd "$(dirname "$0")" && mkdir -p refs && cp ../src/pack_physionet.py ../src/pn19_prep.py ../patient_order.txt . && python3 - <<'E' && echo ready
import gzip
new = {l.split(",")[15] for l in gzip.open("../../results/icu/root/CF_none_g1.csv.gz", "rt")}                        # column 16 = method
for k in ("CF_none_g1", "CF_none_g2", "CF_t1first_g1", "CF_t1first_g2"):
    with gzip.open(f"../../results/icu/alg1/{k}.csv.gz", "rt") as a, gzip.open(f"refs/{k}.csv.gz", "wt") as b: b.writelines(l for l in a if l.split(",")[15] in new)
E
