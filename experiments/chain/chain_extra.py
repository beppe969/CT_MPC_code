"""Additional chain designs for the revised paper (Table III).

1. modular_fair: six coordinate scores with 15 discards each. The union of the six
   scalar boundaries has at most 6*16 = 96 <= 101 elements, so the bounded-boundary
   certificate gives the same risk limit and confidence as the collective design.
2. convex_pre: score each calibration path by the gauge of the least convex
   shift-compatible enlargement C(a) of the tuning template a, calibrate one scale q,
   and use q*C(a) = C(q*a).
Samples, grid points and missions reuse the seeds of matched_chain.py.
Usage: python chain_extra.py RHO_INDEX
"""
import sys, csv, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import numpy as np
from scipy import optimize, sparse, stats
import run_chain as rc
from feasible_volume import N_PTS, box_design, convex_from_boxes, margin_sum
from matched_chain import installed_convex_escapes, grid_member, lq_costs, box_escapes

N, n, H = rc.N_CAL, 6, rc.H
R_FAIR = 15

from gauge_tools import Gauge

def main(idx):
    rho = rc.RHOS[idx]
    tuning_seed = np.random.SeedSequence(82640 + idx).spawn(1)[0]
    final = np.random.SeedSequence(971486 + idx).spawn(3)
    rngs = [np.random.default_rng(s) for s in [tuning_seed, *final]]
    draws = [rc.draw(k, rc.L, rho, r) for k, r in zip((rc.N_TUNE, rc.N_CAL, rc.N_TEST), rngs)]
    tune, cal, test = [rc.residual(w) for w in draws]
    trials = rc.draw(rc.N_RUN, rc.T, rho, rngs[3])
    at, ac = np.abs(tune[:, :H]), np.abs(cal[:, :H])
    paths = test[:, :H]
    raw = np.quantile(at, 0.75, axis=0)
    shape = rc.close(raw)
    q_pre = rc.orderstat(rc.boxscore(ac, shape), rc.RANK)
    q_raw = rc.orderstat(rc.boxscore(ac, raw), rc.RANK)
    t0 = time.perf_counter()
    G = Gauge(raw, rc.POW)
    q_conv = G.rank_from_top(cal[:, :H], N - rc.RANK + 1)
    print("gauge done", G.n_exact, G.lps, flush=True)
    cand, lps = np.array([G.n_exact]), G.n_exact
    t_gauge = time.perf_counter() - t0
    print(f'rho {rho}: q_raw {q_raw:.4f} q_pre(box) {q_pre:.4f} q_conv {q_conv:.4f} '
          f'candidates {cand.sum()} LPs {lps} time {t_gauge:.1f}s', flush=True)
    # fair modular levels
    rank_fair = N - R_FAIR
    levels = np.partition(np.max(ac / shape, axis=1), rank_fair - 1, axis=0)[rank_fair - 1]
    modular = shape * levels
    designs = {}
    def add(name, geo, esc, lp=0):
        designs[name] = (geo, esc, lp)
    add('pre', box_design(q_pre * shape), box_escapes(paths, q_pre * shape))
    for name, seed in [('convex_raw', q_raw * raw), ('convex_pre', q_conv * raw), ('modular_fair_convex', modular)]:
        geo = convex_from_boxes(seed)
        esc, lp = installed_convex_escapes(paths, seed, geo[0], geo[1])
        add(name, geo, esc, lp)
    add('modular_fair_box', box_design(rc.close(modular)), box_escapes(paths, rc.close(modular)))
    for name, ((sx, su, r, ok), esc, lp) in designs.items():
        print(name, 'M', round(margin_sum(sx, su), 3), 'slack', round(np.min(rc.UMAX - su[1:H]), 4),
              'ok', ok, 'esc', int(esc.sum()), flush=True)
    pts = np.random.default_rng(4242 + idx).uniform(-1, 1, (N_PTS, n)) * rc.XMAX
    opt = rc.Optimizer()
    member = {}
    for name, ((sx, su, r, ok), _, _) in designs.items():
        member[name] = np.array([grid_member(opt, x, sx, su, r) for x in pts]) if ok else np.zeros(N_PTS, bool)
        print('grid', name, int(member[name].sum()), flush=True)
    rc.RUNS.clear(); rc.GRID.clear()
    ctrls = [(nm, g[0], g[1], g[2], False) for nm, (g, _, _) in designs.items() if g[3]]
    rc.grid_and_rollouts(rho, ctrls, trials, check_slice=False)
    lq = lq_costs(trials)
    cost = {}
    for row in rc.RUNS:
        if row['completed']:
            cost.setdefault(row['method'], {})[row['episode']] = row['cost']
    out = []
    for name, ((sx, su, r, ok), esc, lp) in designs.items():
        c = cost.get(name, {})
        ids = sorted(c)
        common = [e for e in ids if e in cost.get('pre', {})]
        d = np.array([c[e] - cost['pre'][e] for e in common])
        half = stats.t.ppf(.975, len(d) - 1) * stats.sem(d) if len(d) > 1 and np.ptp(d) > 0 else 0.0
        out.append(dict(rho=rho, method=name, admissible=ok, M=margin_sum(sx, su),
                        min_input_slack=np.min(rc.UMAX - su[1:H]), escapes=int(esc.sum()), n_test=len(esc),
                        grid=int(member[name].sum()), grid_both_pre=int((member[name] & member['pre']).sum()),
                        completed=len(ids),
                        violations=sum(v['any_observed_violation'] for v in rc.RUNS if v['method'] == name),
                        mean_excess=np.mean([c[e] - lq[e] for e in ids]) if ids else '',
                        delta_vs_pre=d.mean() if len(d) else '', ci_low=d.mean() - half if len(d) else '',
                        ci_high=d.mean() + half if len(d) else '',
                        q_raw=q_raw, q_pre=q_pre, q_conv=q_conv, gauge_lps=lps, gauge_seconds=t_gauge,
                        modular_levels=' '.join(f'{v:.4f}' for v in levels)))
    with open(rc.ROOT / f'chain_extra_{idx}.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    np.save(rc.ROOT / f'chain_extra_grid_{idx}.npy', np.vstack([member[k] for k in designs]))

if __name__ == '__main__':
    main(int(sys.argv[1]))
