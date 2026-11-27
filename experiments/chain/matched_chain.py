"""Confidence-matched six-coordinate modular benchmark and measured-state mission control.

Run with python matched_chain.py. The v5_chain_* files
store results of the full six-dimensional grid, installed-vs-seed escape tests
and common 20-update missions. Saved per-state and per-mission rows support
independent checks of paired comparisons.
"""

import argparse
from functools import lru_cache
from warnings import catch_warnings, filterwarnings

import numpy as np
from scipy import optimize, sparse, stats

import run_chain as rc
from feasible_volume import N_PTS, box_design, convex_from_boxes, margin_sum

N_GROUPS = len(rc.XMAX)
CONFIDENCE_FAILURE = 0.05
RISK_LIMIT = stats.beta.ppf(1 - CONFIDENCE_FAILURE, rc.N_CAL - rc.RANK + 1, rc.RANK)


def modular_rank():
    risk_per_axis = RISK_LIMIT / N_GROUPS
    beta_per_axis = CONFIDENCE_FAILURE / N_GROUPS
    discards = int(stats.binom.ppf(beta_per_axis, rc.N_CAL, risk_per_axis)) - 1
    assert stats.binom.cdf(discards, rc.N_CAL, risk_per_axis) <= beta_per_axis
    assert stats.binom.cdf(discards + 1, rc.N_CAL, risk_per_axis) > beta_per_axis
    return rc.N_CAL - discards


def box_escapes(paths, halfwidths):
    return np.any(np.abs(paths) > halfwidths, axis=(1, 2))


def installed_convex_escapes(paths, seed, sx, su):
    """Classify exits of the least convex tube, independent of the MPC QP.

    C_t is the convex hull over j<=t of L_j plus sum_{j<=i<t} F^i L_1.
    At mixing weights lambda_j this hull is one zonotope. The coefficient
    of each generator of L_j is bounded by lambda_j, and that of each
    generator of F^i L_1 by the sum of lambda_j over j<=i. The linear
    feasibility test below is therefore an exact extended formulation.
    """
    n = len(rc.XMAX)

    @lru_cache(maxsize=None)
    def formulation(t):
        axes = [np.diag(seed[j]) for j in range(t)]
        axes += [rc.POW[i] @ np.diag(seed[0]) for i in range(1, t)]
        # A generator's coefficient may range from -mass to +mass.
        weights = np.vstack([np.eye(t), np.tril(np.ones((t - 1, t)))])
        mass = sparse.csr_matrix(np.repeat(weights, n, axis=0))
        identity = sparse.eye(mass.shape[0])
        A_ub = sparse.vstack(
            [sparse.hstack([-mass, identity]), sparse.hstack([-mass, -identity])], format='csr'
        )
        A_eq = sparse.csr_matrix(
            np.block(
                [
                    [np.ones((1, t)), np.zeros((1, mass.shape[0]))],
                    [np.zeros((n, t)), np.column_stack(axes)],
                ]
            )
        )
        bounds = [(0.0, 1.0)] * t + [(-1.0, 1.0)] * mass.shape[0]
        return np.zeros(t + mass.shape[0]), A_ub, np.zeros(A_ub.shape[0]), A_eq, bounds

    # Seed membership proves inclusion; a known violated support proves exclusion.
    outside_seed = np.any(np.abs(paths) > seed, axis=2)
    outside = np.any(np.abs(paths) > sx[1:] + 1e-9, axis=(1, 2))
    outside |= np.any(np.abs(paths @ rc.K.T) > su[1:] + 1e-9, axis=(1, 2))
    checked = 0
    for ep in np.flatnonzero(np.any(outside_seed, axis=1) & ~outside):
        for j in np.flatnonzero(outside_seed[ep]):
            c, Aub, bub, Aeq, bounds = formulation(int(j) + 1)
            beq = np.r_[1.0, paths[ep, j]]
            with catch_warnings():
                filterwarnings(
                    'ignore',
                    message='Unrecognized options detected.*threads',
                    category=optimize.OptimizeWarning,
                )
                lp = optimize.linprog(
                    c,
                    A_ub=Aub,
                    b_ub=bub,
                    A_eq=Aeq,
                    b_eq=beq,
                    bounds=bounds,
                    method='highs',
                    options={
                        'primal_feasibility_tolerance': 1e-9,
                        'dual_feasibility_tolerance': 1e-9,
                        'threads': 1,
                    },
                )
            checked += 1
            if lp.status == 2:
                outside[ep] = True
                break
            if not lp.success or np.max(np.abs(Aeq @ lp.x - beq)) > 5e-8:
                raise RuntimeError(f'Inconclusive convex membership at episode {ep}, step {j+1}')
    assert np.all(~outside | np.any(outside_seed, axis=1))
    return outside, checked


def reset_window_scores(absolute_errors, shape):
    # On reset k, the t-step error is e_(k+t) - F^t e_k.
    scores = rc.boxscore(np.abs(absolute_errors[:, : rc.H]), shape)
    for k in range(1, rc.T):
        initial = absolute_errors[:, k - 1]
        offset = np.einsum('tij,nj->nti', rc.POW[1 : rc.H + 1], initial, optimize=True)
        reset = absolute_errors[:, k : k + rc.H] - offset
        scores = np.maximum(scores, rc.boxscore(np.abs(reset), shape))
    return scores


def build_designs(i, rho):
    tuning_seed = np.random.SeedSequence(82640 + i).spawn(1)[0]
    final = np.random.SeedSequence(971486 + i).spawn(3)
    rngs = [np.random.default_rng(s) for s in [tuning_seed, *final]]
    draws = [rc.draw(n, rc.L, rho, r) for n, r in zip((rc.N_TUNE, rc.N_CAL, rc.N_TEST), rngs)]
    tune, cal, test = [rc.residual(w) for w in draws]
    trials = rc.draw(rc.N_RUN, rc.T, rho, rngs[3])
    h = rc.H
    at, ac = np.abs(tune[:, :h]), np.abs(cal[:, :h])
    paths = test[:, :h]
    raw = np.quantile(at, 0.75, axis=0)
    qraw = rc.orderstat(rc.boxscore(ac, raw), rc.RANK)
    raw_scaled = qraw * raw
    shape = rc.close(raw)
    q = rc.orderstat(rc.boxscore(ac, shape), rc.RANK)
    pre = q * shape
    fit, _ = rc.fit(at, raw)
    fit *= rc.orderstat(rc.boxscore(ac, fit), rc.RANK)
    rank = modular_rank()
    levels = np.partition(np.max(ac / shape, axis=1), rank - 1, axis=0)[rank - 1]
    modular = shape * levels
    # First-step mission test needs only 20 disturbances from each 59-step record.
    mission_scores = np.max(np.abs(draws[1][:, : rc.T]) / shape[0], axis=(1, 2))
    qm = rc.orderstat(mission_scores, rc.RANK)
    mission = qm * shape
    qfull = rc.orderstat(reset_window_scores(cal, shape), rc.RANK)
    assert qfull >= qm - 1e-10
    full_esc = reset_window_scores(test, shape) > qfull
    mission_esc = np.any(np.abs(draws[2][:, : rc.T]) > mission[0], axis=(1, 2))
    cov = rc.covariance(tune)
    qi = rc.orderstat(rc.ellscore(cal, cov), rc.RANK)
    bx, bu = rc.ellmargins(cov, qi)
    sx, su = rc.withzero(bx), rc.withzero(bu)
    r, ok, *_ = rc.terminal(sx, su, None)
    ell_esc = rc.ellscore(test, cov) > qi
    # Geometry tuple holds state margins, input margins, terminal dilation, admissibility.
    designs = {}

    def add(name, geometry, seed_esc, final_esc, scope, lps=0, indirect=False):
        designs[name] = (geometry, seed_esc, final_esc, scope, lps, indirect)

    def add_box(name, template, seed):
        add(
            name,
            box_design(template),
            box_escapes(paths, seed),
            box_escapes(paths, template),
            '40-step error path',
        )

    def add_convex(name, seed):
        geo = convex_from_boxes(seed)
        esc, lps = installed_convex_escapes(paths, seed, geo[0], geo[1])
        add(name, geo, box_escapes(paths, seed), esc, '40-step error path', lps)

    add_box('pre', pre, pre)
    add_box('post', rc.close(raw_scaled), raw_scaled)
    add_box('fit', fit, fit)
    add_convex('convex_raw', raw_scaled)
    add_box('modular_box', rc.close(modular), modular)
    add_convex('modular_convex', modular)
    add(
        'mission_pre',
        box_design(mission),
        mission_esc,
        mission_esc,
        '20 applied first-step disturbances',
    )
    add(
        'mission_full',
        box_design(qfull * shape),
        full_esc,
        full_esc,
        '20 reset windows of 40 errors',
    )
    add(
        'indirect',
        (sx, su, r, ok),
        ell_esc,
        ell_esc,
        '59-step propagated error path',
        indirect=True,
    )
    return designs, trials, levels, qm, qfull


def lq_costs(trials):
    out = []
    for w in trials:
        x, total, violates = rc.X0.copy(), 0.0, False
        for wk in w:
            u = rc.K @ x
            total += x @ rc.Q @ x + u @ rc.R @ u
            violates |= np.any(np.abs(u) > rc.UMAX)
            x = rc.A @ x + rc.B @ u + wk
            violates |= np.any(np.abs(x) > rc.XMAX)
        assert violates
        out.append(total)
    return np.asarray(out)


def grid_member(opt, x, sx, su, radius):
    try:
        return opt.solve(x, sx, su, radius, feasibility_only=True)[0] is not None
    except (RuntimeError, ValueError):
        # An independent, uncondensed state/input transcription avoids ambiguous
        # simplex statuses near the boundary. Initial state is fixed as a bound.
        n, m = rc.B.shape
        h = rc.H
        x_dyn = sparse.kron(sparse.eye(h, h + 1, k=1), sparse.eye(n)) - sparse.kron(
            sparse.eye(h, h + 1), rc.A
        )
        Aeq = sparse.hstack([x_dyn, -sparse.kron(sparse.eye(h), rc.B)], format='csr')
        Aub = sparse.hstack(
            [sparse.csr_matrix((len(rc.D), h * n)), rc.D, sparse.csr_matrix((len(rc.D), h * m))],
            format='csr',
        )
        xx = np.vstack([rc.XMAX - sx[:h], np.full(n, np.inf)])
        limits = np.r_[xx.ravel(), (rc.UMAX - su[:h]).ravel()]
        bounds = np.column_stack([-limits, limits])
        if np.any(np.abs(x) > limits[:n] + 1e-10):
            return False
        bounds[:n] = x[:, None]
        with catch_warnings():
            filterwarnings(
                'ignore',
                message='Unrecognized options detected.*threads',
                category=optimize.OptimizeWarning,
            )
            lp = optimize.linprog(
                np.zeros(len(limits)),
                A_ub=Aub,
                b_ub=np.full(len(rc.D), radius),
                A_eq=Aeq,
                b_eq=np.zeros(h * n),
                bounds=bounds,
                method='highs-ipm',
                options={'threads': 1},
            )
        if lp.status == 2:
            return False
        if (
            not lp.success
            or np.max(np.abs(Aeq @ lp.x)) > 2e-6
            or np.max(Aub @ lp.x - radius) > 2e-6
        ):
            raise RuntimeError(f'Could not classify point {x}: {lp.message}')
        return True


def run(i, rho):
    designs, trials, levels, qm, qfull = build_designs(i, rho)
    print(
        'rho',
        rho,
        'modular rank',
        modular_rank(),
        'axis scales',
        levels,
        'mission scale',
        qm,
        'full-window scale',
        qfull,
        flush=True,
    )
    for name, ((sx, su, r, ok), seed_esc, esc, _, solves, _) in designs.items():
        print(
            name,
            'M',
            round(margin_sum(sx, su), 3),
            'slack',
            round(np.min(rc.UMAX - su[1 : rc.H]), 4),
            'admissible',
            ok,
            'seed, installed',
            int(seed_esc.sum()),
            int(esc.sum()),
            'LPs',
            solves,
            flush=True,
        )
    pts = np.random.default_rng(4242 + i).uniform(-1, 1, (N_PTS, len(rc.XMAX))) * rc.XMAX
    opt = rc.Optimizer()
    memberships = {}
    for name, (geometry, *_) in designs.items():
        sx, su, r, ok = geometry
        if ok:
            memberships[name] = np.array([grid_member(opt, x, sx, su, r) for x in pts])
        else:
            # The only failures in this experiment have an empty tightened input set.
            assert np.any(su[: rc.H] > rc.UMAX)
            memberships[name] = np.zeros(N_PTS, dtype=bool)
        print('grid', rho, name, int(memberships[name].sum()), flush=True)
    rc.GRID.clear()
    rc.RUNS.clear()
    controllers = [
        (name, sx, su, r, indirect)
        for name, ((sx, su, r, ok), _, _, _, _, indirect) in designs.items()
        if ok
    ]
    rc.grid_and_rollouts(rho, controllers, trials, check_slice=False)
    lq = lq_costs(trials)
    costs = {}
    for row in rc.RUNS:
        if row['completed']:
            costs.setdefault(row['method'], {})[row['episode']] = row['cost']
    summary = []
    for name, ((sx, su, r, ok), seed_esc, esc, scope, lps, indirect) in designs.items():
        ids = list(costs.get(name, {}))
        rows = [v for v in rc.RUNS if v['method'] == name]
        vals = np.array([costs[name][ep] for ep in ids])
        ref = 'mission_full' if name == 'indirect' else 'pre'
        common = [ep for ep in ids if ep in costs.get(ref, {})]
        delta = np.array([costs[name][ep] - costs[ref][ep] for ep in common])
        half = stats.t.ppf(0.975, len(delta) - 1) * stats.sem(delta) if len(delta) > 1 else np.nan
        summary.append(
            dict(
                rho=rho,
                method=name,
                admissible=ok,
                normalized_margin=margin_sum(sx, su),
                minimum_input_slack=np.min(rc.UMAX - su[1 : rc.H]),
                terminal_radius=r,
                n_test=len(esc),
                seed_escapes=int(seed_esc.sum()),
                installed_escapes=int(esc.sum()),
                escape_event=scope,
                exact_membership_lps=lps,
                grid_feasible=int(memberships[name].sum()),
                n_grid=N_PTS,
                n_trials=len(rows),
                completed=len(ids),
                violations=sum(v['any_observed_violation'] for v in rows),
                final_reset_checked=sum(v['final_reset_feasible'] != '' for v in rows),
                final_reset_feasible=sum(v['final_reset_feasible'] == 1 for v in rows),
                mean_cost=vals.mean() if ids else '',
                lq_cost=lq.mean(),
                mean_excess=np.mean(vals - lq[ids]) if ids else '',
                comparison=ref,
                n_pairs=len(common),
                delta_cost=delta.mean() if common else '',
                paired_ci_low=delta.mean() - half if common else '',
                paired_ci_high=delta.mean() + half if common else '',
            )
        )
    grids = [
        dict(rho=rho, point=j, **{n: int(f[j]) for n, f in memberships.items()})
        for j in range(N_PTS)
    ]
    runs = [dict(row, lq_cost=lq[row['episode']]) for row in rc.RUNS]
    pairs = []
    for ref in ['pre', 'mission_pre', 'mission_full']:
        for name, flags in memberships.items():
            f = memberships[ref]
            pairs.append(
                dict(
                    rho=rho,
                    reference=ref,
                    method=name,
                    ref_only=int((f & ~flags).sum()),
                    method_only=int((flags & ~f).sum()),
                    both=int((flags & f).sum()),
                    n=N_PTS,
                )
            )
    metadata = [
        dict(
            rho=rho,
            coordinate=j + 1,
            rank=modular_rank(),
            scale=v,
            epsilon=RISK_LIMIT / N_GROUPS,
            beta=CONFIDENCE_FAILURE / N_GROUPS,
            mission_first_scale=qm,
            mission_full_scale=qfull,
        )
        for j, v in enumerate(levels)
    ]
    return dict(summary=summary, pairs=pairs, grid=grids, rollouts=runs, calibration=metadata)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--rho-index',
        type=int,
        choices=[0, 1],
        default=None,
        help='Run a single setting and append its index to output filenames',
    )
    args = parser.parse_args()
    indices = range(len(rc.RHOS)) if args.rho_index is None else [args.rho_index]
    suffix = '' if args.rho_index is None else f'_{args.rho_index}'
    all_rows = {}
    for index in indices:
        for key, rows in run(index, rc.RHOS[index]).items():
            all_rows.setdefault(key, []).extend(rows)
    for key, rows in all_rows.items():
        rc.writecsv(f'v5_chain_{key}{suffix}.csv', rows)
