"""make_rscp_table.py SUMMARY.csv OUT -- appendix table and numbers of the comparison with RSCP (results/rscp/summary_rscp.csv).
Writes OUT/tab_app_rscp.tex and OUT/rscp_facts.tex."""
import math, sys
import pandas as pd
T = pd.read_csv(sys.argv[1]); out = sys.argv[2]
X = T.set_index(["setting", "model", "weights", "method", "K"])
SET = [("E1_A_none", "Policy A, no treatment"), ("E1_A_radio1", "Policy A, radiotherapy first"), ("E1_B_none", "Policy B, no treatment"), ("E1_B_radio1", "Policy B, radiotherapy first")]
f3 = lambda x: f"{x:.3f}"[1:] if round(x, 3) < 1 else "1.00"
g = lambda s, m, K, col, mod="hist", w="est": X.loc[(s, mod, w, m, K), col]
Ks = lambda s: [K for K in range(1, 6) if (s, "hist", "est", "ours", K) in X.index]
L = []
for s, lab in SET:
    L.append(f"\\multicolumn{{14}}{{l}}{{\\emph{{{lab}}}}}\\\\")
    for K in Ks(s):
        r = [str(K), f"{g(s, 'ours', K, 'ess_true'):.0f}"] + [f3(g(s, m, K, "coverage")) for m in ("ours", "rsp", "rscp", "rscp_trunc")]
        r += [f"{100 * g(s, m, K, 'whole'):.0f}" for m in ("ours", "rsp", "rscp", "rscp_trunc")]
        r += [f"{g(s, m, K, 'ratio'):.2f}" if g(s, m, K, "whole") <= .5 else "--" for m in ("ours", "rsp", "rscp", "rscp_trunc")]
        L.append(" & ".join(r) + "\\\\")
open(f"{out}/tab_app_rscp.tex", "w").write("\n".join(L) + "\n")
F = {}
A, B = ("E1_A_none", "E1_A_radio1"), ("E1_B_none", "E1_B_radio1")
def rng(name, S, m, col, fmt="{:.3f}", Kr=range(1, 6), **k):
    v = [g(s, m, K, col, **k) for s in S for K in Ks(s) if K in Kr]
    F[name + "Min"], F[name + "Max"] = fmt.format(min(v)), fmt.format(max(v))
for n, m in (("Ours", "ours"), ("Rscp", "rscp"), ("Trunc", "rscp_trunc"), ("Rsp", "rsp")):
    rng(f"rsA{n}", A, m, "coverage"); rng(f"rsAn{n}", A[:1], m, "coverage"); rng(f"rsAr{n}", A[1:], m, "coverage")
    rng(f"rsAw{n}", A, m, "ratio", "{:.2f}"); rng(f"rsBn{n}", B[:1], m, "coverage"); rng(f"rsBr{n}", B[1:], m, "coverage")
    rng(f"rsBnBad{n}", B[:1], m, "coverage", mod="sim")
    for s, q in (("E1_B_none", "Bn"), ("E1_B_radio1", "Br"), ("E1_A_none", "An"), ("E1_A_radio1", "Ar")):
        for K in Ks(s):
            w = "One Two Three Four Five".split()[K - 1]
            F[f"rs{q}{n}Whole{w}"] = f"{100 * g(s, m, K, 'whole'):.0f}"; F[f"rs{q}{n}Cov{w}"] = f"{g(s, m, K, 'coverage'):.3f}"
            F[f"rs{q}Bad{n}Whole{w}"] = f"{100 * g(s, m, K, 'whole', mod='sim'):.0f}"; F[f"rs{q}Bad{n}Cov{w}"] = f"{g(s, m, K, 'coverage', mod='sim'):.3f}"
cells = [(s, K) for s, _ in SET for K in Ks(s)]
F["rsCells"] = str(len(cells))
for n, m in (("Ours", "ours"), ("Rscp", "rscp"), ("Trunc", "rscp_trunc")):      # reporting rule: within 0.02 of 0.90 and at most 5% whole lines
    F[f"rsGood{n}"] = str(sum(abs(g(s, m, K, "coverage") - .9) <= .02 and g(s, m, K, "whole") <= .05 for s, K in cells))
F["rsRspGap"] = f"{max(abs(g(s, 'rsp', K, 'coverage') - g(s, 'ours_untrunc', K, 'coverage')) for s, K in cells):.3f}"
F["rsRspOurs"] = f"{max(g(s, 'ours', K, 'coverage') - g(s, 'rsp', K, 'coverage') for s, K in cells):.3f}"
F["rsMaxSE"] = f"{math.ceil(1000 * max(g(s, m, K, 'se') for s, K in cells for m in ('ours', 'rsp', 'rscp', 'rscp_trunc')) - 1e-9) / 1000:.3f}"   # rounded up
F["rsGoodRsp"] = str(sum(abs(g(s, "rsp", K, "coverage") - .9) <= .02 and g(s, "rsp", K, "whole") <= .05 for s, K in cells))
F["rsTrueMin"] = f"{min(X.loc[(s, 'hist', 'true', 'rscp', K), 'coverage'] for s, K in cells):.3f}"
for K, w in ((2, "Two"), (5, "Five")):
    F[f"rsBnB{w}"] = f"{g('E1_B_none', 'rscp', K, 'B_median'):.0f}"            # median of the largest weight
F["rsAwRscpPct"] = f"{100 * (max(g(s, 'rscp', K, 'ratio') for s in A for K in Ks(s)) - 1):.0f}"
F["rsAwTruncPct"] = f"{100 * (max(g(s, 'rscp_trunc', K, 'ratio') for s in A for K in Ks(s)) - 1):.0f}"
KEEP = """rsGoodRsp rsRspOurs rsCells rsGoodOurs rsGoodRscp rsGoodTrunc rsRspGap rsMaxSE rsTrueMin rsARscpMin rsARscpMax rsAwRscpPct rsATruncMin rsATruncMax rsAwTruncPct
 rsBnRscpWholeOne rsBnRscpWholeTwo rsBnRscpWholeThree rsBnTruncWholeFour rsBnTruncWholeFive rsBnBTwo rsBnBFive rsBrTruncCovOne rsBrOursCovOne rsBrRscpWholeOne
 rsBnOursMin rsBnOursMax rsBnBadOursMin rsBnBadOursMax rsBnBadTruncMin rsBnBadTruncMax rsBnBadTruncWholeFour rsBnBadTruncWholeFive""".split()
open(f"{out}/rscp_facts.tex", "w").write("".join(f"\\newcommand{{\\{k}}}{{{F[k]}}}\n" for k in KEEP))
