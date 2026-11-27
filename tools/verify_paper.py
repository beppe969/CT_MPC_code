"""Check every number reported in Section VIII of the revised paper against the result files.

Each check recomputes a reported quantity from the CSV files and compares it with the
value printed in the paper, to the precision printed there.

Usage: python tools/verify_paper.py [--source reference|outputs]
Exit status 0 if all checks pass.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RESULTS = []
TIMING = []          # timing checks; machine dependent, so only informative for a new run


def check(where, what, value, printed, decimals=None, scale=1.0):
    """Pass if value*scale rounds to the printed number (printed may be a float or a bool)."""
    if isinstance(printed, bool):
        ok = bool(value) == printed
        shown = str(bool(value))
    else:
        v = value * scale
        if decimals is None:
            decimals = max(0, len(str(printed).split('.')[1])) if '.' in str(printed) else 0
        shown = f'{v:.{decimals}f}'
        ok = abs(v - printed) <= 0.5 * 10 ** (-decimals) + 1e-9
    RESULTS.append((where, what, shown, str(printed), ok))


def check_true(where, what, condition, detail=''):
    RESULTS.append((where, what, detail, 'holds', bool(condition)))


def timing(fn, *a, **k):
    """Run a check on a measured time and mark it as machine dependent."""
    n = len(RESULTS)
    fn(*a, **k)
    TIMING.extend(range(n, len(RESULTS)))


def paired_ci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))
    return x.mean(), x.mean() - h, x.mean() + h


def double(src):
    d = src / 'double'
    g = pd.read_csv(d / 'geometry.csv')
    on = pd.read_csv(d / 'online_summary.csv').set_index('method')
    cv = pd.read_csv(d / 'double_convex_before.csv')
    bf = pd.read_csv(d / 'double_bonf_appB.csv').set_index('rho')
    ec = pd.read_csv(d / 'exact_convex_closure.csv').set_index('rho')
    et = pd.read_csv(d / 'convex_escape_test.csv').set_index('rho')
    ccl = pd.read_csv(d / 'convex_closed_loop.csv')
    ms = pd.read_csv(d / 'missions.csv').set_index('method')
    mu = pd.read_csv(d / 'double_mission_vs_union.csv').set_index('rho')
    ro = pd.read_csv(d / 'rollouts.csv')

    def geo(method, geometry, rho=0.85):
        return g[(g.method == method) & (g.geometry == geometry) & np.isclose(g.rho, rho)].iloc[0]

    eps = stats.beta.ppf(0.95, 101, 2400)
    check('VIII-A', 'certified risk eps_{2500,101}(0.05) [%]', eps, 4.71, scale=100)
    check('VIII-A', 'separate budgets certified risk [%]', bf.loc[0.85, 'certified_risk'], 4.23, scale=100)

    T = 'Table II'
    rows = {
        'box closed after': (geo('post', 'implemented'), 'post', 15.20, 0.293, 1.50, 407, 56.67),
        'box closed before': (geo('pre', 'implemented'), 'pre', 11.83, 0.494, 4.26, 411, 56.49),
        'ellipsoid closed box': (geo('ell_pac', 'implemented'), 'ell_pac', 19.02, 0.066, 0.55, 399, 58.49),
    }
    for name, (r, m, w, sp, es, gr, co) in rows.items():
        check(T, f'{name}: width', r.width, w)
        check(T, f'{name}: spare input', r.input_slack, sp)
        check(T, f'{name}: escapes [%]', r.risk, es, scale=100)
        check(T, f'{name}: grid', on.loc[m, 'grid'], gr)
        check(T, f'{name}: cost', on.loc[m, 'mean_complete_cost'], co)
    c = cv[(np.isclose(cv.rho, 0.85)) & (cv.design == 'convex_before')].iloc[0]
    check(T, 'collective convex before: width', c.coord_width, 12.18)
    check(T, 'collective convex before: spare input', c.input_slack, 0.761)
    check(T, 'collective convex before: escapes [%]', c.escapes / c.test_n, 3.98, scale=100)
    check(T, 'collective convex before: grid', c.grid, 411)
    check(T, 'collective convex before: cost', c.mean_cost, 56.49)
    check(T, 'ellipsoid convex: width', ec.loc[0.85, 'convex_coordinate_halfwidth_sum'], 18.66)
    check(T, 'ellipsoid convex: spare input', ec.loc[0.85, 'convex_slack'], 0.610)
    check(T, 'ellipsoid convex: escapes [%]', et.loc[0.85, 'convex_risk'], 0.82, scale=100)
    check(T, 'ellipsoid convex: grid', ec.loc[0.85, 'convex_grid_count'], 405)
    cc = ccl[(np.isclose(ccl.rho, 0.85))]
    conv_cost = cc[cc.method.str.contains('convex')].cost.mean() if 'cost' in cc else np.nan
    check(T, 'ellipsoid convex: cost', conv_cost, 56.57)
    b = bf.loc[0.85]
    check(T, 'separate budgets: width', b.closed_width, 24.04)
    check(T, 'separate budgets closed: spare input', b.closed_slack, -0.227)
    check(T, 'separate budgets: escapes [%]', b.closed_escape, 0.23, scale=100)
    check(T, 'separate budgets closed: grid', b.closed_grid, 0)
    check(T, 'separate budgets convex: spare input', b.convex_slack, 0.303)
    check(T, 'separate budgets convex: grid', b.convex_grid, 395)
    if (d / 'double_bonf_cost.csv').exists():
        bc = pd.read_csv(d / 'double_bonf_cost.csv').iloc[0]
        check(T, 'separate budgets convex: cost', bc.mean_cost, 57.27)
    else:
        RESULTS.append((T, 'separate budgets convex: cost', 'missing double_bonf_cost.csv', '57.27', False))
    e = geo('envelope', 'implemented')
    check(T, 'sample envelope: width', e.width, 26.19)
    check(T, 'sample envelope: spare input', e.input_slack, -0.361)
    check(T, 'sample envelope: escapes [%]', e.risk, 0.16, scale=100)

    S = 'VIII-B'
    raw = geo('post', 'raw')
    check(S, 'raw collective box at rho=0.85: width', raw.width, 9.97)
    check(S, 'raw collective box at rho=0.85: escapes [%]', raw.risk, 3.88, scale=100)
    rhos = sorted(g.rho.unique())
    red = [1 - geo('pre', 'implemented', r).width / geo('post', 'implemented', r).width for r in rhos]
    check(S, 'width reduction, closing before vs after: min [%]', min(red), 19, scale=100)
    check(S, 'width reduction, closing before vs after: max [%]', max(red), 31, scale=100)
    check_true(S, 'box closed before: escapes below 4.71% at all rho',
               all(geo('pre', 'implemented', r).risk < eps for r in rhos))
    lost = (bf.extra_violations / bf.sum_event_risk)
    check(S, 'share of summed event risk lost at rho=0 [%]', lost.loc[0.0], 52, scale=100)
    check(S, 'share of summed event risk lost at rho=0.95 [%]', lost.loc[0.95], 91, scale=100)
    check(S, 'events violated per escaping trajectory at rho=0.95', bf.loc[0.95, 'mean_events_per_escape'], 10.9)
    ex = [geo('ell_pac', 'exact_ellipsoid', r).risk for r in rhos]
    check(S, 'exact ellipsoids: min escapes [%]', min(ex), 3.7, scale=100)
    check(S, 'exact ellipsoids: max escapes [%]', max(ex), 4.6, scale=100)
    check_true(S, 'closed separate budgets: no admissible input at any rho', (bf.closed_slack < 0).all())
    check_true(S, 'closed envelope: no admissible input at any rho',
               all(geo('envelope', 'implemented', r).input_slack < 0 for r in rhos))
    ell = {r: geo('ell_pac', 'implemented', r).input_slack for r in rhos}
    check_true(S, 'closed ellipsoid boxes: no admissible input exactly for rho <= 0.6',
               all((ell[r] < 0) == (r <= 0.6) for r in rhos))
    check(S, 'separate-budget convex sections: escapes at rho=0.85 [%] (Fig. 1 caption)', b.closed_escape, 0.23, scale=100)

    S = 'VIII-C'
    check_true(S, 'all admissible designs completed all 80 missions',
               (on.fail_or_viol == 0).all() and (on.replicates == 80).all())
    check(S, 'one-sided 95% upper limit on failure rate [%]', 1 - 0.05 ** (1 / 80), 3.7, scale=100)
    check(S, 'cost saving, closing before vs after', on.loc['post', 'paired_mean'], 0.18)
    check(S, 'cost saving CI low', on.loc['post', 'paired_lo'], 0.15)
    check(S, 'cost saving CI high', on.loc['post', 'paired_hi'], 0.21)
    check(S, 'extra grid states, closing before vs after', on.loc['pre', 'grid'] - on.loc['post', 'grid'], 4)
    check_true(S, 'union bound 35*eps > 1', 35 * eps > 1, f'{35 * eps:.2f}')
    check(S, 'one-window scale (box closed before)', geo('pre', 'implemented').scale, 2.27)
    m = ms.loc['mission_fit']
    check(S, 'mission scale', m.scale, 3.25)
    check(S, 'mission width', m.width, 16.91)
    check(S, 'mission escapes [%]', m.risk, 4.12, scale=100)
    check(S, 'mission escapes CI low [%]', m.risk_lo, 3.84, scale=100)
    check(S, 'mission escapes CI high [%]', m.risk_hi, 4.40, scale=100)
    a = ms.loc['applied_mission']
    check(S, 'applied-disturbance score: width', a.width, 16.85)
    check(S, 'applied-disturbance score: escapes [%]', a.risk, 4.18, scale=100)
    sav = 1 - mu.q_mission / mu.q_union
    check(S, 'mission saving over union bound at rho=0 [%]', sav.loc[0.0], 9, scale=100)
    check(S, 'mission saving over union bound at rho=0.95 [%]', sav.loc[0.95], 43, scale=100)
    check_true(S, 'mission never worse than union bound', (sav >= 0).all())
    check(S, 'indirect controller: mission escapes [%]', ms.loc['native_pac', 'risk'], 4.07, scale=100)
    check(S, 'measured-state mission design: grid', on.loc['mission_fit', 'grid'], 407)
    check(S, 'indirect controller: grid', on.loc['native_pac', 'grid'], 395)
    check(S, 'measured-state mission design: cost', on.loc['mission_fit', 'mean_complete_cost'], 57.17)
    check(S, 'indirect controller: cost', on.loc['native_pac', 'mean_complete_cost'], 59.39)
    check(S, 'indirect controller, 8 sampled sequences: cost', on.loc['native_pac_8', 'mean_complete_cost'], 58.83)
    piv = ro.pivot(index='rep', columns='method', values='cost')
    for other, (mean, lo, hi) in (('native_pac', (2.22, 2.12, 2.31)), ('native_pac_8', (1.66, 1.59, 1.73))):
        mm, ll, hh = paired_ci(piv[other] - piv['mission_fit'])
        check(S, f'paired saving vs {other}', mm, mean)
        check(S, f'paired saving vs {other}: CI low', ll, lo)
        check(S, f'paired saving vs {other}: CI high', hh, hi)
    off = pd.read_csv(d / 'offline_ms.csv')
    o = off[np.isclose(off.rho, 0.85)].groupby(['method', 'stage']).ms.median()
    offline = o.loc[('shared', 'tuning')] + sum(o.loc[('pre', s)] for s in ('closure', 'score', 'rank'))
    timing(check_true, S, 'fit, close, score and rank below 0.7 ms (rho=0.85, medians)', offline < 0.7, f'{offline:.2f} ms')
    timing(check_true, S, 'terminal verification about 40 ms (rho=0.85, median)',
               25 < o.loc[('pre', 'terminal_verification')] < 50, f"{o.loc[('pre', 'terminal_verification')]:.1f} ms")
    sv = pd.read_csv(d / 'solves.csv')
    timing(check, S, 'online linear program, median [ms]', sv[sv.method.isin(['pre', 'mission_fit'])].ms.median(), 2.6)


def chain(src):
    c = src / 'chain'
    s = pd.read_csv(c / 'v5_chain_summary.csv')
    ex = pd.concat([pd.read_csv(c / f'chain_extra_{i}.csv') for i in (0, 1)])
    des = pd.read_csv(c / 'designs.csv')
    rk = pd.read_csv(c / 'risk_check.csv')

    def row(rho, method):
        src_ = ex if method in ('convex_pre', 'modular_fair_box', 'modular_fair_convex') else s
        r = src_[(np.isclose(src_.rho, rho)) & (src_.method == method)].iloc[0]
        marg = r['M'] if 'M' in r else r['normalized_margin']
        slack = r['min_input_slack'] if 'min_input_slack' in r else r['minimum_input_slack']
        esc = (r['escapes'] if 'escapes' in r else r['installed_escapes']) / 5000
        grid = r['grid'] if 'grid' in r else r['grid_feasible']
        return dict(admissible=bool(r['admissible']), marg=marg, slack=slack, esc=esc, vol=grid / 3000,
                    cost=r['mean_excess'])

    T = 'Table III'
    table = {  # design: method, [(rho, Marg, Spare, Vol%, Cost, Esc%)]
        'box closed after': ('post', [(0.0, 117.4, None, 0.0, None, 0.28), (0.85, 93.4, 0.24, 63.4, 0.325, 0.86)]),
        'box closed before': ('pre', [(0.0, 71.5, 0.61, 66.4, 0.290, 3.52), (0.85, 65.4, 0.71, 66.8, 0.307, 5.08)]),
        'convex after': ('convex_raw', [(0.0, 72.1, 1.15, 62.3, 0.319, 0.38), (0.85, 57.5, 1.28, 64.8, 0.325, 0.96)]),
        'convex before': ('convex_pre', [(0.0, 47.7, 1.37, 66.7, 0.293, 3.72), (0.85, 40.9, 1.43, 67.2, 0.307, 5.00)]),
        'modular box': ('modular_fair_box', [(0.0, 95.1, 0.21, 63.3, 0.307, 1.24), (0.85, 85.5, 0.37, 64.4, 0.321, 1.36)]),
        'modular convex': ('modular_fair_convex', [(0.0, 94.1, 0.24, 63.3, 0.307, 1.24), (0.85, 85.1, 0.38, 64.4, 0.321, 1.36)]),
    }
    for name, (m, vals) in table.items():
        for rho, marg, sp, vol, co, es in vals:
            r = row(rho, m)
            tag = f'{name}, rho={rho}'
            check(T, f'{tag}: Marg.', r['marg'], marg)
            if sp is None:
                check_true(T, f'{tag}: no admissible input', r['slack'] < 0, f"{r['slack']:.3f}")
            else:
                check(T, f'{tag}: Spare', r['slack'], sp)
            check(T, f'{tag}: Vol. [%]', r['vol'], vol, scale=100)
            if co is not None:
                check(T, f'{tag}: Cost', r['cost'], co)
            check(T, f'{tag}: Esc. [%]', r['esc'], es, scale=100)

    S = 'VIII-D'
    pre = {r: row(r, 'pre') for r in (0.0, 0.85)}
    mod = {r: row(r, 'modular_fair_box') for r in (0.0, 0.85)}
    cvx = {r: row(r, 'convex_pre') for r in (0.0, 0.85)}
    mr = [1 - pre[r]['marg'] / mod[r]['marg'] for r in pre]
    check(S, 'reserves smaller than modular: min [%]', min(mr), 23, scale=100)
    check(S, 'reserves smaller than modular: max [%]', max(mr), 25, scale=100)
    vv = [100 * (pre[r]['vol'] - mod[r]['vol']) for r in pre]
    check(S, 'more feasible initial states than modular: min [points]', min(vv), 2.4)
    check(S, 'more feasible initial states than modular: max [points]', max(vv), 3.2)
    cc = [1 - pre[r]['cost'] / mod[r]['cost'] for r in pre]
    check(S, 'excess cost lower than modular: min [%]', min(cc), 4.5, scale=100)
    check(S, 'excess cost lower than modular: max [%]', max(cc), 5.6, scale=100)
    cr = [1 - cvx[r]['marg'] / pre[r]['marg'] for r in pre]
    check(S, 'convex before vs best box, reserves: min [%]', min(cr), 33, scale=100)
    check(S, 'convex before vs best box, reserves: max [%]', max(cr), 38, scale=100)
    ratio = [cvx[r]['slack'] / pre[r]['slack'] for r in pre]
    check_true(S, 'convex before: about twice the spare input of the best box', all(1.8 < x < 2.4 for x in ratio),
               ', '.join(f'{x:.2f}' for x in ratio))
    check(S, 'extra feasible states, convex before vs box before, rho=0', round(3000 * (cvx[0.0]['vol'] - pre[0.0]['vol'])), 7)
    check(S, 'extra feasible states, convex before vs box before, rho=0.85', round(3000 * (cvx[0.85]['vol'] - pre[0.85]['vol'])), 13)
    check_true(S, 'box closed after leaves no input at rho=0; box closed before leaves at least 0.61',
               row(0.0, 'post')['slack'] < 0 and round(pre[0.0]['slack'], 2) == 0.61)
    se = math.sqrt(0.05 * 0.95 / 5000)
    check(S, 'standard error of a 5000-path escape frequency [points]', se, 0.3, scale=100)
    q = rk.set_index(['rho', 'quantity', 'method'])
    r = q.loc[(0.85, 'risk_of_reported_design', 'pre')]
    check(S, 'box closed before, 400,000 paths: risk [%]', r.value, 4.41, scale=100)
    check(S, 'box closed before, 400,000 paths: CI low [%]', r.ci_low, 4.35, scale=100)
    check(S, 'box closed before, 400,000 paths: CI high [%]', r.ci_high, 4.48, scale=100)
    for rho, (v, lo, hi) in ((0.0, (5.1, 3.8, 6.7)), (0.85, (5.9, 4.5, 7.5))):
        r = q.loc[(rho, 'fraction_exceeding_limit', 'pre')]
        check(S, f'recalibrations exceeding eps*, rho={rho} [%]', r.value, v, scale=100)
        check(S, f'recalibrations exceeding eps*, rho={rho}: CI low [%]', r.ci_low, lo, scale=100)
        check(S, f'recalibrations exceeding eps*, rho={rho}: CI high [%]', r.ci_high, hi, scale=100)
    # missions
    mp = row(0.85, 'mission_pre')
    ind0, ind = row(0.0, 'indirect'), row(0.85, 'indirect')
    check_true(S, 'measured-state mission tube exhausts the input at rho=0', row(0.0, 'mission_pre')['slack'] < 0)
    check(S, 'indirect controller, rho=0: feasible states [%]', ind0['vol'], 65.7, scale=100)
    check(S, 'measured-state mission design, rho=0.85: feasible states [%]', mp['vol'], 63.8, scale=100)
    check(S, 'indirect controller, rho=0.85: feasible states [%]', ind['vol'], 64.5, scale=100)
    check(S, 'measured-state mission design: excess cost', mp['cost'], 0.322)
    check(S, 'indirect controller: excess cost', ind['cost'], 0.337)
    ir = s[(np.isclose(s.rho, 0.85)) & (s.method == 'indirect')].iloc[0]
    check(S, 'paired saving vs indirect', ir.delta_cost, 0.015)
    check(S, 'paired saving vs indirect: CI low', ir.paired_ci_low, 0.013)
    check(S, 'paired saving vs indirect: CI high', ir.paired_ci_high, 0.017)
    check(S, 'measured-state mission escapes [%]', mp['esc'], 3.9, scale=100)
    di = des[(np.isclose(des.rho, 0.85)) & (des.method == 'indirect')].iloc[0]
    check(S, 'indirect controller mission escapes [%]', di.escape, 4.7, scale=100)
    check_true(S, 'no constraint violations in any mission', (s.violations == 0).all() and (ex.get('violations', pd.Series([0])).fillna(0) == 0).all())
    # timing
    t = pd.read_csv(c / 'timing_summary.csv')
    t85 = t[np.isclose(t.rho, 0.85)].set_index(['method', 'operation']).ms_median
    off = t85.loc[('shared', 'tuning_scale')] + sum(t85.loc[('pre', op)] for op in ('closure', 'score', 'rank', 'terminal'))
    timing(check_true, S, 'offline steps below 5 ms (rho=0.85, medians)', off < 5, f'{off:.2f} ms')
    con = t[(t.method == 'pre') & (t.operation == 'online_constrained')]
    check_true(S, 'online QP needed at 160 of 800 updates', (con.n == 160).all()
               and (t[(t.method == 'pre') & (t.operation == 'online_all')].n == 800).all())
    timing(check, S, 'online QP median [ms]', con[np.isclose(con.rho, 0.85)].ms_median.iloc[0], 5.0)
    g = ex.groupby('rho')[['gauge_lps', 'gauge_seconds']].first()
    check(S, 'trajectories scored exactly near the threshold, rho=0', g.loc[0.0, 'gauge_lps'], 759)
    check(S, 'trajectories scored exactly near the threshold, rho=0.85', g.loc[0.85, 'gauge_lps'], 570)
    timing(check, S, 'exact scoring time, rho=0 [s]', g.loc[0.0, 'gauge_seconds'], 121, decimals=0)
    timing(check, S, 'exact scoring time, rho=0.85 [s]', g.loc[0.85, 'gauge_seconds'], 140, decimals=0)
    for i, n in ((0, 8932), (1, 10136)):
        log = c / f'chain_extra_{i}_log.txt'
        if log.exists():
            first = log.read_text().split('\n')[0].split()
            check(S, f'small linear programs, rho index {i}', float(first[-1]), n)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', default='reference')
    ap.add_argument('--quiet', action='store_true', help='print failures only')
    args = ap.parse_args()
    src = ROOT / args.source
    double(src)
    chain(src)
    width = max(len(w) for _, w, *_ in RESULTS)
    new_run = args.source != 'reference'
    fails = timing_off = 0
    for i, (sec, what, got, printed, ok) in enumerate(RESULTS):
        tag = 'ok  ' if ok else 'FAIL'
        if not ok and new_run and i in TIMING:
            tag, ok = 'time', True
            timing_off += 1
        fails += not ok
        if tag == 'ok  ' and args.quiet:
            continue
        print(f"{tag} {sec:10s} {what:{width}s} {got:>14s}  paper: {printed}")
    print(f'\n{len(RESULTS) - fails} of {len(RESULTS)} checks pass ({args.source}).')
    if timing_off:
        print(f'{timing_off} timing(s) differ from the paper; timings depend on the machine and are not counted as failures.')
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
