"""
pack_physionet.py -- pack the PhysioNet/CinC Challenge 2019 training data into the single file read by pn19_prep.py.
Download training_setA and training_setB (one pipe-separated file per patient, e.g. p000001.psv) from
https://physionet.org/content/challenge-2019/ (CC BY 4.0), then run
    python pack_physionet.py training_setA training_setB physionet2019_training.psv.gz [patient_order.txt]
Output: header "set|pid|<columns of the original files>", one row per patient-hour, pid = the six digits of the file
name. With patient_order.txt (lines "A|000001", ...) the patients are written in that order, which is the order of the
file used in the paper; pn19_prep.py keeps the order of first appearance, so the order fixes the random splits. The
uncompressed content then has SHA-256 f53c8a79c3dc2f84483d9baf25c28f568eab0831a7f3d8ab04cbacc923aee7bc. Without it,
set A then set B in increasing file-name order is used.
"""
import glob
import gzip
import os
import sys

dir_a, dir_b, out = sys.argv[1:4]
dirs = {'A': dir_a, 'B': dir_b}
if len(sys.argv) > 4:
    order = [ln.strip().split('|') for ln in open(sys.argv[4]) if ln.strip()]
else:
    order = [(tag, os.path.basename(fn)[1:7]) for tag in ('A', 'B') for fn in sorted(glob.glob(os.path.join(dirs[tag], 'p*.psv')))]
header = None
with gzip.open(out, 'wt', newline='') as fo:
    for tag, pid in order:
        fn = os.path.join(dirs[tag], f'p{pid}.psv')
        with open(fn) as fi:
            lines = fi.read().splitlines()
        if header is None:
            header = lines[0]
            fo.write('set|pid|' + header + '\n')
        elif lines[0] != header:
            sys.exit(f'unexpected header in {fn}')
        for ln in lines[1:]:
            fo.write(f'{tag}|{pid}|{ln}\n')
