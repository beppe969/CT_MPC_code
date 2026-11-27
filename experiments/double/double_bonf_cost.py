"""Double integrator at rho=0.85: closed-loop cost of the separate-budget design with least convex sections
(Table II, row "Separate budgets, convex"), paired with the box closed before calibration.
Usage: python double_bonf_cost.py"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import numpy as np
from scipy import stats
import study as st
from exact_convex_closure import maximal_terminal, terminal_verification, controller_with_supports
H, N = st.H, st.N
def supports(seed, dirs):
    out = np.empty((H, len(dirs))); best = None
    for t in range(H):
        Lt = np.abs(dirs) @ seed[t]
        best = Lt if best is None else np.maximum(Lt, best + np.abs(dirs @ st.POWER[t]) @ seed[0])
        out[t] = best
    return out
def run(ctrl):
    out = []
    for rep in range(st.NROLL):
        x = np.array([4.8, .3]); w = st.disturbances(1, st.T, .85, 9000 + rep)[0]; c = 0.; ok = True
        for k in range(st.T):
            v = ctrl.solve(x)
            if v is None: ok = False; break
            c += x[0]**2 + .2*x[1]**2 + .05*v*v; x = st.A @ x + st.B * v + w[k]; ok &= not st.complete_risk(x, v)
        out.append(c if ok else np.nan)
    return np.array(out)
rho = .85
E, C = [st.errors(st.disturbances(k, H, rho, s + int(100 * rho))) for k, s in ((N, 50), (N, 100))]
b = st.rank(np.abs(C), N - 2); cb = st.close(b)
xs = supports(b, st.FSTATE); us = supports(b, np.stack((st.K, -st.K)))
hD = lambda dirs: np.abs(dirs @ st.POWER[-1]) @ b[0]
f, rhs = maximal_terminal(st, xs[-1], xs[-2], us[-2], hD)
bonf = run(controller_with_supports(st, cb, xs, us, f, rhs))
a = st.rank(np.abs(E), int(np.ceil((N + 1) * .75))) + 1e-12; c = st.close(a); q = st.rank(st.boxscore(C, c), N - 100)
pre = run(st.Controller(q * c))
d = bonf - pre; d = d[~np.isnan(d)]
h = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
print('bonf convex mean', np.nanmean(bonf), 'completed', np.sum(~np.isnan(bonf)), 'pre mean', np.nanmean(pre), 'diff', d.mean(), d.mean() - h, d.mean() + h)
import csv
with open(st.ROOT / 'double_bonf_cost.csv', 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['rho', 'design', 'completed', 'mean_cost', 'box_before_mean_cost', 'paired_delta', 'ci_low', 'ci_high'])
    w.writerow([rho, 'separate_budgets_convex', int(np.sum(~np.isnan(bonf))), np.nanmean(bonf), np.nanmean(pre), d.mean(), d.mean() - h, d.mean() + h])
