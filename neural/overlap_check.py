"""overlap_check.py WORK OUT.csv -- share of calibration patients whose true probability of the planned first treatment is below 1% and 0.1%
(post hoc, to explain where the calibration fails)."""
import glob, sys
import numpy as np, pandas as pd
import calib
rows = []
for p in "AB":
    for t in ("none", "radio1"):
        for f in sorted(glob.glob(f"{sys.argv[1]}/eval_{p}_{t}/full_r*.bin")):
            u, h = calib.read_full(f); a = calib.target_actions(h["target"], h["KM"])[0]; c = u["cal"]
            pi = (c["pc"][:, 0] if a & 1 else 1 - c["pc"][:, 0]) * (c["pr"][:, 0] if a >> 1 else 1 - c["pr"][:, 0])
            rows.append(dict(policy=p, target=t, rep=h["rep"], below_1pct=np.mean(pi < .01), below_01pct=np.mean(pi < .001)))
pd.DataFrame(rows).to_csv(sys.argv[2], index=False)
