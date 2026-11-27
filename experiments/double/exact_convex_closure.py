"""Exact convex closure of the archived confidence-ranked double-integrator ellipsoids.

Uses study.py in this folder (or the path given as first argument). No random
samples beyond the original tuning and calibration episodes are used. Writes
per-dependence geometry and feasibility results to outputs/double/.
"""
import argparse
import csv
import importlib.util
import os
from pathlib import Path

import numpy as np


OUT = Path(os.environ.get("CTMPC_OUT", Path(__file__).resolve().parents[2] / "outputs")) / "double"
OUT.mkdir(parents=True, exist_ok=True)


def load_benchmark(path):
    spec = importlib.util.spec_from_file_location("double_benchmark", path)
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    return study


def save_rows(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def maximal_terminal(study, h_last_state, h_prev_state, h_prev_input, h_displacement):
    """Exact terminal set for the nilpotent terminal feedback, given support values."""
    sf, uf = study.FSTATE, study.FINPUT
    xbound = np.tile(study.X, 2)
    base_state = xbound - np.maximum(h_last_state, h_prev_state + h_displacement(sf))
    base_input = study.U - h_prev_input - h_displacement(uf)
    base = np.r_[base_state, base_input]
    normals = np.vstack((study.FBASE, study.FBASE @ study.AF))
    rhs = np.r_[base, base - h_displacement(study.FBASE @ study.AF)]
    assert np.max(abs(study.AF @ study.AF)) < 1e-14
    return normals, rhs


def terminal_verification(study, f, rhs, state_supp, input_supp, h_displacement):
    bounds = [(None, None)] * 2
    if not study.lp([0., 0.], A_ub=f, b_ub=rhs, bounds=bounds).success:
        return None
    def h_terminal(dirs):
        vals = [study.lp(-row, A_ub=f, b_ub=rhs, bounds=bounds) for row in dirs]
        assert all(s.success for s in vals)
        return np.array([-s.fun for s in vals])
    sf, uf = study.FSTATE, study.FINPUT
    xbound = np.tile(study.X, 2)
    residuals = (h_terminal(sf) + state_supp[-1] - xbound,
                 h_terminal(sf) + h_displacement(sf) + state_supp[-2] - xbound,
                 h_terminal(uf) + h_displacement(uf) + input_supp[-2] - study.U,
                 h_terminal(f @ study.AF) + h_displacement(f @ study.AF) - rhs)
    return float(max(np.max(r) for r in residuals))


def controller_with_supports(study, box, state_supp, input_supp, f, rhs):
    """Use the archived measured-state LP with exact asymmetric row margins."""
    controller = study.Controller(box)
    expected_f, _, _ = study.terminal(box)
    assert np.array_equal(expected_f, f)
    controller.xs[1:] = state_supp
    controller.us[1:] = input_supp
    controller.g = rhs
    return controller


def grid_membership(study, box, state_supp, input_supp, f, rhs):
    controller = controller_with_supports(study, box, state_supp, input_supp, f, rhs)
    return np.array([controller.solve(x) is not None for x in study.GRID])


def calibrated_margins(study, rho):
    tuning, calibration = [
        study.errors(study.disturbances(study.N, study.H, rho, seed + int(100*rho)))
        for seed in (50, 100)]
    mu, cov, inv = study.ell_fit(tuning)
    rank = study.rank(study.ellscore(calibration, mu, inv), study.N - study.R)
    # In study.py rank is the square root of the squared-distance rank.
    zero_score = study.ellscore(np.zeros_like(mu)[None, :, :], mu, inv)[0]
    assert zero_score < rank
    def seed_support(stage, dirs):
        radial = np.sqrt(np.einsum("fi,ij,fj->f", dirs, cov[stage], dirs))
        return dirs @ mu[stage] + rank * radial
    def convex_supports(dirs):
        raw = np.stack([seed_support(t, dirs) for t in range(study.H)])
        closed = raw.copy()
        increments = [np.zeros(len(dirs))]
        for j in range(1, study.H):
            step = seed_support(0, dirs @ study.POWER[j])
            increments.append(step)
            closed[j] = np.maximum(raw[j], closed[j-1] + step)
        # Independent check using the closed-form maximum over seed times.
        prefix = np.cumsum(increments, axis=0)
        unrolled = np.stack([np.max(raw[:j+1] - prefix[:j+1], axis=0) + prefix[j]
                             for j in range(study.H)])
        np.testing.assert_allclose(closed, unrolled, atol=2e-14)
        return closed
    def h_displacement(dirs):
        return seed_support(0, dirs @ study.POWER[-1])
    box_source = abs(mu) + rank * np.sqrt(np.diagonal(cov, axis1=1, axis2=2))
    box = study.close(box_source)
    box_state = np.column_stack((box, box))
    box_input = np.repeat((box @ abs(study.K))[:, None], 2, axis=1)
    state_supp = convex_supports(study.FSTATE)
    input_supp = convex_supports(np.stack((study.K, -study.K)))
    assert np.all(state_supp <= box_state + 1e-12)
    assert np.all(input_supp <= box_input + 1e-12)
    return box, box_state, box_input, state_supp, input_supp, h_displacement, rank, zero_score


def assess(study, rho):
    (box, box_state, box_input, state_supp, input_supp,
     h_displacement, rank, zero_score) = calibrated_margins(study, rho)
    box_slack = study.U - np.max(box_input[:-1])
    slack = study.U - np.max(input_supp[:-1])
    f, rhs = maximal_terminal(study, state_supp[-1], state_supp[-2],
                              input_supp[-2], h_displacement)
    residual = terminal_verification(study, f, rhs, state_supp, input_supp, h_displacement)
    box_res = study.verify(box)
    assert slack > 0 and residual is not None and residual <= 1e-8
    exact_grid = grid_membership(study, box, state_supp, input_supp, f, rhs)
    record = dict(rho=rho, radius=rank, origin_score=zero_score,
                  box_slack=box_slack, convex_slack=slack,
                  convex_coordinate_halfwidth_sum=np.maximum(state_supp[:, :2], state_supp[:, 2:]).sum(),
                  box_terminal_and_stage_pass=box_res['admissible'],
                  convex_terminal_max_residual=residual,
                  convex_grid_count=int(exact_grid.sum()),
                  box_grid_count=0, convex_common_terminal_grid_count='')
    points = []
    if box_res['admissible']:
        bf, bg, _ = study.terminal(box)
        shared_res = terminal_verification(study, bf, bg, state_supp, input_supp,
                                           h_displacement)
        assert shared_res is not None and shared_res <= 1e-8
        box_grid = grid_membership(study, box, box_state, box_input, bf, bg)
        shared_grid = grid_membership(study, box, state_supp, input_supp, bf, bg)
        assert np.all(~box_grid | shared_grid) and np.all(~shared_grid | exact_grid)
        record.update(box_grid_count=int(box_grid.sum()),
                      convex_common_terminal_grid_count=int(shared_grid.sum()))
        for x, b, c, t in zip(study.GRID, box_grid, shared_grid, exact_grid):
            points.append(dict(rho=rho, position=x[0], velocity=x[1], box=int(b),
                               convex_common_terminal=int(c), convex_own_terminal=int(t)))
    return record, points


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study_py', nargs='?', type=Path, default=here / 'study.py')
    args = parser.parse_args()
    study = load_benchmark(args.study_py)
    rows, points = [], []
    for rho in study.RHO:
        record, grid = assess(study, rho)
        print(record, flush=True)
        rows.append(record)
        points += grid
    save_rows(OUT / 'exact_convex_closure.csv', rows)
    save_rows(OUT / 'exact_convex_grid.csv', points)


if __name__ == '__main__':
    main()
