"""Double integrator: Bonferroni-type design re-certified by the several-threshold boundary
(Appendix B): 30 time-coordinate scores |E_{t,d}|, 2 discards each, boundary <= 90 <= 101,
so the certified risk is at most eps_{2500,90}(0.05) <= eps_{2500,101}(0.05)."""
import sys, math, csv
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import numpy as np
from scipy import stats
import study as st
from exact_convex_closure import maximal_terminal, terminal_verification, controller_with_supports
H, N = st.H, st.N
R_H = 2
def supports(seed, dirs):
    out = np.empty((H, len(dirs))); best = None
    for t in range(H):
        Lt = np.abs(dirs) @ seed[t]
        best = Lt if best is None else np.maximum(Lt, best + np.abs(dirs @ st.POWER[t]) @ seed[0])
        out[t] = best
    return out
rows = []
for rho in st.RHO:
    C, V = [st.errors(st.disturbances(k, H, rho, seed + int(100 * rho))) for k, seed in ((N, 100), (st.NTEST, 200))]
    b = st.rank(np.abs(C), N - R_H)
    cb = st.close(b)
    ev = np.abs(V) > b
    cnt = ev.reshape(len(V), -1).sum(1)
    chk = st.verify(cb)
    xs = supports(b, st.FSTATE); us = supports(b, np.stack((st.K, -st.K)))
    hD = lambda dirs: np.abs(dirs @ st.POWER[-1]) @ b[0]
    f, rhs = maximal_terminal(st, xs[-1], xs[-2], us[-2], hD)
    res = terminal_verification(st, f, rhs, xs, us, hD)
    cvx_ok = res is not None and res <= 1e-8 and st.U - us[:-1].max() > 0
    grid_box = int(sum(st.Controller(cb).solve(x) is not None for x in st.GRID)) if chk['admissible'] else 0
    grid_cvx = int(sum(controller_with_supports(st, cb, xs, us, f, rhs).solve(x) is not None for x in st.GRID)) if cvx_ok else 0
    rows.append(dict(rho=rho, discards_per_score=R_H, boundary_bound=30 * (R_H + 1),
                     certified_risk=stats.beta.ppf(.95, 30 * (R_H + 1), N - 30 * (R_H + 1) + 1),
                     raw_width=b.sum(), raw_escape=float(np.mean(cnt > 0)), raw_slack=st.U - np.max(b[:-1] @ np.abs(st.K)),
                     closed_width=cb.sum(), closed_escape=float(np.mean(st.boxscore(V, cb) > 1 + 1e-12)),
                     closed_slack=chk['input_slack'], closed_admissible=bool(chk['admissible']), closed_grid=grid_box,
                     convex_slack=st.U - us[:-1].max(), convex_admissible=bool(cvx_ok), convex_grid=grid_cvx,
                     sum_event_risk=float(ev.mean(0).sum()), extra_violations=float(np.maximum(cnt - 1, 0).mean()),
                     mean_events_per_escape=float(cnt[cnt > 0].mean())))
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
with open(st.ROOT / 'double_bonf_appB.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
