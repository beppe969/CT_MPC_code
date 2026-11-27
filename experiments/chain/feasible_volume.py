"""Feasible initial states over the full state box and constraint-induced cost (chain).

Rebuilds the designs of run_chain.py from the recorded seeds, adds the modular
(Bonferroni) baseline and the exact convex enlargement of Theorem 17, and
 - tests initial-state feasibility on 3000 uniform states in the state box,
   the same states for every design;
 - runs the 40 recorded 20-update missions for each admissible design and
   reports the cost in excess of the unconstrained LQ feedback u=Kx on the
   same disturbances (that feedback violates the constraints).
Run `python feasible_volume.py` in this directory (about three minutes).
Writes feasible_volume.csv, feasible_pairs.csv and excess_cost.csv.
"""
import csv, math
import numpy as np
from scipy import stats
import run_chain as rc

H, K, POW, EYE = rc.H, rc.K, rc.POW, np.eye(6)
N_PTS = 3000

def supp_box(c, G):
    return np.abs(G) @ c

def supp_ell(cov_t, q, G):
    return q * np.sqrt(np.einsum('ki,ij,kj->k', G, cov_t, G))

def convex_closure(supp_L, supp_W, G):
    """Margins h_{C_t}(g), t=1..H, of the least compatible enlargement (Theorem 17)."""
    out, best = np.empty((H, len(G))), None
    for t in range(1, H + 1):
        Lt = supp_L(t, G)
        best = Lt if best is None else np.maximum(Lt, best + supp_W(G @ POW[t - 1]))
        out[t - 1] = best
    return out

def convex_terminal(sx, su, supp_W):
    tail = POW[H - 1]
    rx = np.minimum(rc.XMAX - sx[H], rc.XMAX - sx[H - 1] - supp_W(EYE @ tail))
    ru = rc.UMAX - su[H - 1] - supp_W(K @ tail)
    offset = supp_W(rc.D @ rc.F @ tail)
    radius = min(np.min(rx / rc.SUPX), np.min(ru / rc.SUPU))
    resid = max(np.max(radius * rc.SUPX - rx), np.max(radius * rc.SUPU - ru),
                np.max(radius * (rc.SUPF - 1) + offset))
    return radius, bool(radius > 0 and resid <= 1e-8 and np.all(sx < rc.XMAX) and np.all(su[:H] < rc.UMAX))

def margin_sum(sx, su):
    return (sx[1:H + 1] / rc.XMAX).sum() + (su[1:H] / rc.UMAX).sum()

def convex_from_boxes(boxes):
    sL = lambda t, G: supp_box(boxes[t - 1], G)
    sW = lambda G: supp_box(boxes[0], G)
    sx = np.vstack([np.zeros(6), convex_closure(sL, sW, EYE)])
    su = np.vstack([np.zeros(2), convex_closure(sL, sW, K)])
    r, ok = convex_terminal(sx, su, sW)
    return sx, su, r, ok

def box_design(b):
    sx, su = rc.withzero(b), rc.withzero(b @ abs(K).T)
    r, ok, *_ = rc.terminal(sx, su, b[0])
    return sx, su, r, ok

def main():
    vol_rows, pair_rows, cost_rows = [], [], []
    for i, rho in enumerate(rc.RHOS):
        seed = 82640 + i
        ts = np.random.SeedSequence(seed).spawn(1)[0]
        fs = np.random.SeedSequence(971486 + seed - 82640).spawn(3)
        rngs = [np.random.default_rng(c) for c in [ts, *fs]]
        tune, cal, test = [rc.residual(rc.draw(n, rc.L, rho, r))
                           for n, r in zip((rc.N_TUNE, rc.N_CAL, rc.N_TEST), rngs[:3])]
        trials = rc.draw(rc.N_RUN, rc.T, rho, rngs[3])
        at, ac, ae = map(np.abs, (tune[:, :H], cal[:, :H], test[:, :H]))
        raw = np.quantile(at, .75, 0)
        D = {}   # name -> (sx, su, radius, admissible, indirect, escape fraction)
        qraw = rc.orderstat(rc.boxscore(ac, raw), rc.RANK)
        a = qraw * raw
        esc_raw = float(np.mean(rc.boxscore(ae, a) > 1))
        D['post'] = (*box_design(rc.close(a)), False, esc_raw if False else float(np.mean(rc.boxscore(ae, rc.close(a)) > 1)))
        c = rc.close(raw); qc = rc.orderstat(rc.boxscore(ac, c), rc.RANK)
        D['pre'] = (*box_design(qc * c), False, float(np.mean(rc.boxscore(ae, qc * c) > 1)))
        fitted, _ = rc.fit(at, raw); qf = rc.orderstat(rc.boxscore(ac, fitted), rc.RANK)
        D['fit'] = (*box_design(qf * fitted), False, float(np.mean(rc.boxscore(ae, qf * fitted) > 1)))
        D['convex_raw'] = (*convex_from_boxes(a), False, esc_raw)
        # modular allocation: two-sided per-coordinate, per-step thresholds at level eps/(6H)
        rank = min(rc.N_CAL, math.ceil((rc.N_CAL + 1) * (1 - .05 / (6 * H))))
        bon = np.sort(ac, axis=0)[rank - 1]
        esc_bon = float(np.mean(np.any(ae > bon, axis=(1, 2))))
        D['bonferroni_closed'] = (*box_design(rc.close(bon)), False, float(np.mean(rc.boxscore(ae, rc.close(bon)) > 1)))
        D['bonferroni_convex'] = (*convex_from_boxes(bon), False, esc_bon)
        cov = rc.covariance(tune); qe = rc.orderstat(rc.ellscore(cal, cov), rc.RANK)
        bx, bu = rc.ellmargins(cov, qe); sx, su = rc.withzero(bx), rc.withzero(bu)
        r, ok, *_ = rc.terminal(sx, su, None)
        D['indirect'] = (sx, su, r, ok, True, float(np.mean(rc.ellscore(test, cov) > qe)))
        # feasibility on common uniform states
        pts = np.random.default_rng(4242 + i).uniform(-1, 1, (N_PTS, 6)) * rc.XMAX
        opt, feas = rc.Optimizer(), {}
        for name, (sx, su, r, ok, ind, esc) in D.items():
            res = np.full(N_PTS, np.nan)
            if ok:
                for j, x in enumerate(pts):
                    try:
                        res[j] = opt.solve(x, sx, su, r, 0)[0] is not None
                    except RuntimeError:
                        pass
            else:
                res[:] = 0.
            feas[name] = res
            good = ~np.isnan(res)
            vol_rows.append(dict(rho=rho, method=name, admissible=ok, normalized_margin=margin_sum(sx, su),
                                 minimum_input_slack=float(np.min(rc.UMAX - su[1:H])), escape=esc,
                                 feasible_fraction=float(np.mean(res[good])), solver_errors=int((~good).sum())))
        for x in ['post', 'indirect', 'bonferroni_convex', 'convex_raw', 'fit']:
            m = ~np.isnan(feas['pre']) & ~np.isnan(feas[x])
            pair_rows.append(dict(rho=rho, a='pre', b=x, a_only=int(((feas['pre'] == 1) & (feas[x] == 0))[m].sum()),
                                  b_only=int(((feas['pre'] == 0) & (feas[x] == 1))[m].sum()),
                                  both=int(((feas['pre'] == 1) & (feas[x] == 1))[m].sum()), n=int(m.sum())))
        # missions: cost in excess of unconstrained LQ feedback
        lq = []
        for w in trials:
            x = rc.X0.copy(); cst = 0.
            for k in range(rc.T):
                u = K @ x; cst += x @ rc.Q @ x + u @ rc.R @ u; x = rc.A @ x + rc.B @ u + w[k]
            lq.append(cst)
        lq = np.array(lq)
        rc.GRID.clear(); rc.RUNS.clear()
        rc.grid_and_rollouts(rho, [(n, d[0], d[1], d[2], d[4]) for n, d in D.items() if d[3]], trials)
        base = {r['episode']: r['cost'] - lq[r['episode']] for r in rc.RUNS if r['method'] == 'pre' and r['completed']}
        for name in [n for n, d in D.items() if d[3]]:
            rows = [r for r in rc.RUNS if r['method'] == name]
            ex = {r['episode']: r['cost'] - lq[r['episode']] for r in rows if r['completed']}
            diff = np.array([ex[e] - base[e] for e in ex if e in base])
            ci = stats.t.ppf(.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 and diff.std() > 0 else 0.
            cost_rows.append(dict(rho=rho, method=name, completed=len(ex),
                                  violations=sum(r['any_observed_violation'] for r in rows),
                                  mean_cost=float(np.mean([r['cost'] for r in rows if r['completed']])),
                                  lq_cost=float(lq.mean()), mean_excess=float(np.mean(list(ex.values()))),
                                  excess_minus_pre=float(diff.mean()), ci_low=float(diff.mean() - ci), ci_high=float(diff.mean() + ci)))
        print('Completed', rho, flush=True)

    for name, rows in [('feasible_volume.csv', vol_rows), ('feasible_pairs.csv', pair_rows), ('excess_cost.csv', cost_rows)]:
        with open(rc.ROOT / name, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)


if __name__ == '__main__':
    main()
