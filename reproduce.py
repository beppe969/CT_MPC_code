"""Reproduce the numerical study of "Collective Tube MPC With Distribution-Free Joint Safety Certificates".

Subcommands
  check     verify the SHA-256 checksums of the recorded results, figures and code (MANIFEST.sha256)
  verify    check every number reported in Section VIII against the result files
  figures   redraw Figures 1 and 2 from the result files
  run       rerun the experiments; results are written to outputs/ (reference/ is never touched)
  compare   compare outputs/ with reference/, file by file
  all       run, compare, verify and figures on the new results

Examples
  python reproduce.py check
  python reproduce.py verify                      # recorded results
  python reproduce.py run --part double           # about 15 minutes
  python reproduce.py run --part chain            # about 25 minutes
  python reproduce.py compare
  python reproduce.py verify --source outputs
"""
import argparse
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXP = ROOT / 'experiments'

STEPS = {
    'double': [
        ('study.py', [], 'Table II box, ellipsoid and envelope designs; closed loop; missions; indirect controller'),
        ('exact_convex_closure.py', [], 'least convex sections of the ellipsoid design'),
        ('convex_escape_test.py', [], 'escape frequencies of those sections'),
        ('convex_closed_loop.py', [], 'closed-loop cost of those sections'),
        ('double_extra.py', [], 'collective least convex sections before calibration; mission versus union bound (Fig. 2)'),
        ('double_bonf_appB.py', [], 'separate budgets certified through Appendix B'),
        ('double_bonf_cost.py', [], 'closed-loop cost of the separate-budget convex design'),
    ],
    'chain': [
        ('run_chain.py', [], 'designs, calibration, timings'),
        ('feasible_volume.py', [], 'feasible initial states and excess cost (original comparison)'),
        ('risk_check.py', [], 'risk on 400,000 paths and 1000 recalibrations'),
        ('matched_chain.py', [], 'Table III designs, feasible states, missions, indirect controller'),
        ('chain_extra.py', ['0'], 'modular baseline and least convex sections before calibration, rho=0'),
        ('chain_extra.py', ['1'], 'modular baseline and least convex sections before calibration, rho=0.85'),
    ],
}

# Files whose content depends on the machine (timings) are compared loosely.
TIMING = {'offline_ms.csv', 'solves.csv', 'timings.csv', 'timing_summary.csv', 'settings.json'}
TIMING_COLS = {'ms', 'ms_median', 'ms_q25', 'ms_q75', 'gauge_seconds', 'seconds', 'time_s'}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def tracked_files():
    for top in ('reference', 'figures', 'experiments', 'tools'):
        for p in sorted((ROOT / top).rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:
                yield p.relative_to(ROOT).as_posix()
    yield 'reproduce.py'


def cmd_manifest(_):
    lines = [f'{sha256(ROOT / f)}  {f}' for f in tracked_files()]
    (ROOT / 'MANIFEST.sha256').write_text('\n'.join(lines) + '\n')
    print(f'wrote MANIFEST.sha256 ({len(lines)} files)')


def cmd_check(_):
    bad = 0
    lines = (ROOT / 'MANIFEST.sha256').read_text().split('\n')
    for line in filter(None, lines):
        digest, name = line.split('  ', 1)
        p = ROOT / name
        if not p.exists():
            print(f'MISSING  {name}'); bad += 1
        elif sha256(p) != digest:
            print(f'CHANGED  {name}'); bad += 1
    n = len([l for l in lines if l])
    print(f'{n - bad} of {n} files match MANIFEST.sha256')
    return 1 if bad else 0


def cmd_run(args):
    out = (ROOT / args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CTMPC_OUT=str(out), PYTHONHASHSEED='0',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    parts = ['double', 'chain'] if args.part == 'all' else [args.part]
    log = out / 'run_log.txt'
    status = 0
    for part in parts:
        for script, extra, purpose in STEPS[part]:
            if args.only and script not in args.only:
                continue
            name = ' '.join([script] + extra)
            print(f'[{part}] {name}: {purpose}', flush=True)
            t0 = time.perf_counter()
            with open(out / f'{part}_{script[:-3]}{"_" + extra[0] if extra else ""}.log', 'w') as fh:
                rc = subprocess.call([sys.executable, script, *extra], cwd=EXP / part, env=env,
                                     stdout=fh, stderr=subprocess.STDOUT)
            dt = time.perf_counter() - t0
            msg = f'[{part}] {name}: {"ok" if rc == 0 else f"FAILED (exit {rc})"} in {dt:.0f} s'
            print(msg, flush=True)
            with open(log, 'a') as fh:
                fh.write(msg + '\n')
            status |= rc != 0
    # chain_extra writes the first line of its log ("gauge done <paths> <LPs>") used by verify
    for i in (0, 1):
        src = out / f'chain_chain_extra_{i}.log'
        if src.exists():
            (out / 'chain' / f'chain_extra_{i}_log.txt').write_text(src.read_text())
    return status


def compare_csv(a, b, rtol):
    import numpy as np
    import pandas as pd
    x, y = pd.read_csv(a), pd.read_csv(b)
    if set(x.columns) != set(y.columns) or len(x) != len(y):
        return False, f'columns or rows differ: {x.shape} vs {y.shape}'
    x = x[list(y.columns)]
    # rows are matched by their identifying columns (text columns and rho), not by position
    keys = [c for c in y.columns if not pd.api.types.is_numeric_dtype(y[c]) or c in ('rho', 'rep', 'k', 'coordinate')]
    keys = [c for c in keys if c in x.columns]
    if keys and not y.duplicated(keys).any() and not x.duplicated(keys).any():
        x = x.sort_values(keys, kind='stable').reset_index(drop=True)
        y = y.sort_values(keys, kind='stable').reset_index(drop=True)
    worst, where = 0.0, ''
    for col in x.columns:
        if col in TIMING_COLS:
            continue
        u, v = x[col], y[col]
        if pd.api.types.is_numeric_dtype(u) and pd.api.types.is_numeric_dtype(v):
            u, v = u.to_numpy(float), v.to_numpy(float)
            both_nan = np.isnan(u) & np.isnan(v)
            d = np.abs(u - v) / np.maximum(1.0, np.abs(v))
            d[both_nan] = 0.0
            if np.isnan(d).any():
                return False, f'{col}: missing values differ'
            if d.max() > worst:
                worst, where = float(d.max()), col
        elif not (u.astype(str) == v.astype(str)).all():
            return False, f'{col}: entries differ'
    return worst <= rtol, (f'max relative difference {worst:.1e} ({where})' if worst else 'identical')


def cmd_compare(args):
    import numpy as np
    out, ref = ROOT / args.output, ROOT / 'reference'
    bad = 0
    for r in sorted(ref.rglob('*')):
        if not r.is_file() or r.suffix not in ('.csv', '.npy', '.npz'):
            continue
        rel = r.relative_to(ref)
        o = out / rel
        if not o.exists():
            if not args.only_existing:
                print(f'MISSING   {rel}'); bad += 1
            continue
        if r.name in TIMING:
            print(f'timing    {rel} (machine dependent, not compared)'); continue
        if r.suffix == '.csv':
            ok, msg = compare_csv(o, r, args.rtol)
        elif r.suffix == '.npy':
            ok = np.array_equal(np.load(o), np.load(r)); msg = 'identical' if ok else 'arrays differ'
        else:
            zo, zr = np.load(o), np.load(r)
            ok = set(zo.files) == set(zr.files) and all(np.allclose(zo[k], zr[k], rtol=args.rtol, atol=1e-12) for k in zr.files)
            msg = 'equal' if ok else 'arrays differ'
        print(f'{"ok  " if ok else "DIFF"}      {rel}: {msg}')
        bad += not ok
    print('\nall result files agree with reference/' if not bad else f'\n{bad} file(s) differ from reference/')
    return 1 if bad else 0


def cmd_verify(args):
    return subprocess.call([sys.executable, str(ROOT / 'tools' / 'verify_paper.py'), '--source', args.source]
                           + (['--quiet'] if args.quiet else []))


def cmd_figures(args):
    return subprocess.call([sys.executable, str(ROOT / 'tools' / 'make_figures.py'), '--source', args.source])


def cmd_all(args):
    status = cmd_run(args)
    status |= cmd_compare(args)
    args.source, args.quiet = args.output, True
    status |= cmd_verify(args)
    status |= cmd_figures(args)
    return status


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('check', help='verify checksums').set_defaults(f=cmd_check)
    sub.add_parser('manifest', help='rewrite MANIFEST.sha256 (maintainers only)').set_defaults(f=cmd_manifest)
    for name, f in (('run', cmd_run), ('all', cmd_all)):
        p = sub.add_parser(name)
        p.add_argument('--part', choices=['double', 'chain', 'all'], default='all')
        p.add_argument('--only', nargs='*', help='run only these scripts, e.g. --only study.py')
        p.add_argument('--output', default='outputs')
        p.add_argument('--rtol', type=float, default=1e-6)
        p.add_argument('--only-existing', action='store_true', help=argparse.SUPPRESS)
        p.set_defaults(f=f)
    p = sub.add_parser('compare'); p.add_argument('--output', default='outputs'); p.add_argument('--rtol', type=float, default=1e-6)
    p.add_argument('--only-existing', action='store_true', help='skip reference files that have not been regenerated')
    p.set_defaults(f=cmd_compare)
    p = sub.add_parser('verify'); p.add_argument('--source', default='reference'); p.add_argument('--quiet', action='store_true')
    p.set_defaults(f=cmd_verify)
    p = sub.add_parser('figures'); p.add_argument('--source', default='reference'); p.set_defaults(f=cmd_figures)
    args = ap.parse_args()
    sys.exit(args.f(args) or 0)


if __name__ == '__main__':
    main()
