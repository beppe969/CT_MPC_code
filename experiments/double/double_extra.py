"""Double integrator, additional designs for the revised paper (Table II, Figs. 1 and 2).
(a) Least convex shift-compatible enlargement calibrated BEFORE (gauge score) vs AFTER.
(b) Mission calibration versus a union bound over updates (population quantiles).
Usage: python double_extra.py
"""
import sys, math, csv
from pathlib import Path
HERE = Path(__file__).resolve().parent
DBL = HERE
sys.path.insert(0, str(DBL)); sys.path.insert(0, str(HERE.parent))
import numpy as np
from scipy import optimize, stats
import study as st
from exact_convex_closure import maximal_terminal, terminal_verification, controller_with_supports

H, N, R, n = st.H, st.N, st.R, 2
EPS_STAR = stats.beta.ppf(1 - st.BETA, R + 1, N - R)

from gauge_tools import Gauge
sys.path.insert(0, str(HERE))

def supports(seed, dirs):
    """h_{C_t}(g) for t=1..H for box seeds (seed is H x 2, first row = W)."""
    out = np.empty((H, len(dirs))); best = None
    for t in range(H):
        Lt = np.abs(dirs) @ seed[t]
        best = Lt if best is None else np.maximum(Lt, best + np.abs(dirs @ st.POWER[t]) @ seed[0])
        out[t] = best
    return out

def convex_design(seed):
    xs = supports(seed, st.FSTATE); us = supports(seed, np.stack((st.K, -st.K)))
    hD = lambda dirs: np.abs(dirs @ st.POWER[-1]) @ seed[0]
    f, rhs = maximal_terminal(st, xs[-1], xs[-2], us[-2], hD)
    res = terminal_verification(st, f, rhs, xs, us, hD)
    ok = res is not None and res <= 1e-8 and st.U - us[:-1].max() > 0
    width = np.maximum(xs[:, :2], xs[:, 2:]).sum()
    return dict(xs=xs, us=us, f=f, rhs=rhs, ok=ok, width=width, slack=st.U - us[:-1].max())

def rollouts(ctrl):
    costs = []
    for rep in range(st.NROLL):
        x = np.array([4.8, .3]); w = st.disturbances(1, st.T, .85, 9000 + rep)[0]; cost = 0.; ok = True
        for k in range(st.T):
            v = ctrl.solve(x)
            if v is None: ok = False; break
            cost += x[0]**2 + .2*x[1]**2 + .05*v*v
            x = st.A @ x + st.B * v + w[k]
            ok &= not st.complete_risk(x, v)
        costs.append(cost if ok else np.nan)
    return np.array(costs)

rows, mission_rows = [], []
for rho in st.RHO:
    E, C, V = [st.errors(st.disturbances(k, H, rho, seed + int(100 * rho))) for k, seed in ((N, 50), (N, 100), (st.NTEST, 200))]
    a = st.rank(np.abs(E), math.ceil((N + 1) * .75)) + 1e-12
    c = st.close(a)
    q_raw = st.rank(st.boxscore(C, a), N - R); q_pre = st.rank(st.boxscore(C, c), N - R)
    G = Gauge(a, st.POWER)
    q_conv = G.rank_from_top(C, R + 1)
    designs = {'box_after': ('box', st.close(q_raw * a)), 'box_before': ('box', q_pre * c),
               'convex_after': ('cvx', q_raw * a), 'convex_before': ('cvx', q_conv * a)}
    ctrls = {}
    for name, (kind, b) in designs.items():
        if kind == 'box':
            chk = st.verify(b); ok = chk['admissible']
            width, slack = b.sum(), st.U - np.max(b[:-1] @ np.abs(st.K))
            esc = int(np.count_nonzero(st.boxscore(V, b) > 1 + 1e-12))
            ctrl = st.Controller(b) if ok else None
        else:
            d = convex_design(b); ok, width, slack = d['ok'], d['width'], d['slack']
            esc = int(G.escapes(V, b[0, 0] / a[0, 0]).sum())
            ctrl = controller_with_supports(st, st.close(b), d['xs'], d['us'], d['f'], d['rhs']) if ok else None
        grid = int(sum(ctrl.solve(x) is not None for x in st.GRID)) if ok else 0
        ctrls[name] = ctrl
        rows.append(dict(rho=rho, design=name, admissible=ok, coord_width=width, input_slack=slack,
                         escapes=esc, test_n=len(V), grid=grid, q_raw=q_raw, q_pre=q_pre, q_conv=q_conv))
        print(rows[-1], flush=True)
    if rho == .85:
        base = rollouts(ctrls['box_before'])
        for name, ctrl in ctrls.items():
            if ctrl is None: continue
            cst = base if name == 'box_before' else rollouts(ctrl)
            d = cst - base; d = d[~np.isnan(d)]
            half = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if np.ptp(d) > 0 else 0.
            for r_ in rows:
                if r_['rho'] == rho and r_['design'] == name:
                    r_.update(mean_cost=np.nanmean(cst), completed=int((~np.isnan(cst)).sum()),
                              delta_vs_box_before=d.mean(), ci_low=d.mean() - half, ci_high=d.mean() + half)
    # (b) mission vs union bound, template c, population quantiles
    w = np.concatenate([st.disturbances(1000, st.T + H - 1, rho, 7700 + j) for j in range(20)])
    win = np.zeros((len(w), st.T)); e = np.zeros((len(w), st.T, 2))
    for j in range(H):
        e = e @ st.AK.T + w[:, j:j + st.T]
        win = np.maximum(win, np.max(np.abs(e) / c[j], axis=2))
    M = win.max(1); allwin = win.ravel()
    qS = np.quantile(allwin, 1 - EPS_STAR); qU = np.quantile(allwin, 1 - EPS_STAR / st.T)
    qM = np.quantile(M, 1 - EPS_STAR)
    mission_rows.append(dict(rho=rho, eps=EPS_STAR, T=st.T, q_window=qS, q_mission=qM, q_union=qU,
                             width_window=qS * c.sum(), width_mission=qM * c.sum(), width_union=qU * c.sum(),
                             p_window_exceeds_qM=np.mean(allwin > qM)))
    print(mission_rows[-1], flush=True)
for fname, rr in (('double_convex_before.csv', rows), ('double_mission_vs_union.csv', mission_rows)):
    keys = list(rr[0]) + sorted({k for r_ in rr for k in r_} - set(rr[0]))
    with open(st.ROOT / fname, 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=keys); wr.writeheader(); wr.writerows(rr)
