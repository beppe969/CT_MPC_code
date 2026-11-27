"""Measure exact convex-hull escape counts on the archived independent test set.

Uses study.py and exact_convex_closure.py in this folder. For each ambiguous path, refine
an inner and an outer polygon until the two membership decisions agree.
"""
import argparse
import os
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from exact_convex_closure import load_benchmark, save_rows


OUT = Path(os.environ.get("CTMPC_OUT", Path(__file__).resolve().parents[2] / "outputs")) / "double"
OUT.mkdir(parents=True, exist_ok=True)


def polygon_side(points, vertices):
    hull = ConvexHull(vertices)
    v = vertices[hull.vertices]
    vangles = np.arctan2(v[:, 1], v[:, 0])
    order = np.argsort(vangles)
    v, vangles = v[order], vangles[order]
    angles = np.arctan2(points[:, 1], points[:, 0])
    left = np.searchsorted(vangles, angles, side="right") - 1
    right = (left + 1) % len(v)
    edges, offsets = v[right] - v[left], points - v[left]
    # Signed distance to the edge hit by the ray from zero through each point.
    return (edges[:, 0] * offsets[:, 1] - edges[:, 1] * offsets[:, 0]) / np.linalg.norm(edges, axis=1)


def section_polygons(power, mu, cov, rank, count):
    angles = np.arange(count) * (2*np.pi/count)
    dirs = np.column_stack((np.cos(angles), np.sin(angles)))
    pairs = np.stack((dirs, np.roll(dirs, -1, axis=0)), axis=1)
    def extreme(t, normal):
        mapped = normal @ cov[t]
        radii = np.sqrt(np.einsum('ij,ij->i', normal, mapped))
        scaled = np.divide(mapped, radii[:, None], out=np.zeros_like(mapped), where=radii[:, None] > 0)
        return mu[t] + rank * scaled
    first = extreme(0, dirs)
    witness = first.copy()
    for j in range(len(mu)):
        if j:
            initial = extreme(j, dirs)
            propagated = witness + extreme(0, dirs @ power[j]) @ power[j].T
            take_raw = np.einsum('ij,ij->i', initial - propagated, dirs) >= 0
            witness = np.where(take_raw[:, None], initial, propagated)
        supports = np.einsum('ij,ij->i', witness, dirs)
        values = np.column_stack((supports, np.roll(supports, -1)))
        outer = np.linalg.solve(pairs, values[..., None])[..., 0]
        yield witness, outer


def bracket(test, power, mu, cov, rank, count):
    inside_inner = np.ones(len(test), dtype=bool)
    inside_outer = np.ones(len(test), dtype=bool)
    for j, (witness, outer) in enumerate(section_polygons(power, mu, cov, rank, count)):
        inside_inner &= polygon_side(test[:, j], witness) > 1e-10
        inside_outer &= polygon_side(test[:, j], outer) >= -1e-10
    assert np.all(~inside_inner | inside_outer)
    return inside_inner, inside_outer


def calculate(study, rho):
    tuning, calibration, tests = [
        study.errors(study.disturbances(n, study.H, rho, seed + int(100*rho)))
        for n, seed in ((study.N, 50), (study.N, 100), (study.NTEST, 200))]
    mu, cov, inv = study.ell_fit(tuning)
    rank = study.rank(study.ellscore(calibration, mu, inv), study.N - study.R)
    origin_score = study.ellscore(np.zeros_like(mu)[None], mu, inv)[0]
    assert origin_score < rank
    raw = np.count_nonzero(study.ellscore(tests, mu, inv) > rank)
    box = study.close(abs(mu) + rank * np.sqrt(np.diagonal(cov, axis1=1, axis2=2)))
    box_count = np.count_nonzero(study.boxscore(tests, box) > 1 + 1e-12)
    unresolved = np.arange(study.NTEST)
    escapes = 0
    for grid in (64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384):
        inside, within_outer = bracket(tests[unresolved], study.POWER, mu, cov, rank, grid)
        escapes += np.count_nonzero(~within_outer)
        unresolved = unresolved[~inside & within_outer]
        if len(unresolved) == 0:
            break
    assert len(unresolved) == 0
    assert box_count <= escapes <= raw
    lo, hi = study.cp_interval(escapes, study.NTEST)
    # Average area lies between the areas of the inscribed/circumscribed polygons.
    for grid_area in (128, 256, 512, 1024, 2048, 4096, 8192):
        brackets = [[ConvexHull(w).volume, ConvexHull(o).volume]
                    for w, o in section_polygons(study.POWER, mu, cov, rank, grid_area)]
        area_lo, area_hi = np.mean(brackets, axis=0)
        if round(float(area_lo), 3) == round(float(area_hi), 3):
            break
    assert round(float(area_lo), 3) == round(float(area_hi), 3)
    return dict(rho=rho, confidence_rank=study.N-study.R, test_size=len(tests),
                raw_escapes=raw, convex_escapes=escapes, closed_box_escapes=box_count,
                convex_risk=escapes/len(tests), risk_lower=lo, risk_upper=hi,
                max_directions=grid, unclassified=len(unresolved),
                area_lower=area_lo, area_upper=area_hi, area_directions=grid_area)


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study_py', type=Path, nargs='?', default=here / 'study.py')
    study = load_benchmark(parser.parse_args().study_py)
    rows = []
    for rho in study.RHO:
        row = calculate(study, rho)
        print(row, flush=True)
        rows.append(row)
    save_rows(OUT / 'convex_escape_test.csv', rows)


if __name__ == '__main__':
    main()
