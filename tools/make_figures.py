"""Figures 1 and 2 of the revised paper, drawn from the double-integrator CSV files.
Usage: python tools/make_figures.py [--source reference|outputs] [--dest DIR]"""
import argparse
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--source', default='reference', help='folder with double/ results, relative to the repository root')
ap.add_argument('--dest', default=None, help='output folder (default: figures/ for reference, outputs/figures/ otherwise)')
args = ap.parse_args()
EXP = DBL = ROOT / args.source / 'double'
DEST = Path(args.dest) if args.dest else ROOT / ('figures' if args.source == 'reference' else Path(args.source) / 'figures')
DEST.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.spines.top': False, 'axes.spines.right': False})
rho = [0, .3, .6, .85, .95]
g = pd.read_csv(DBL / 'geometry.csv'); cv = pd.read_csv(EXP / 'double_convex_before.csv')
bf = pd.read_csv(EXP / 'double_bonf_appB.csv'); ec = pd.read_csv(DBL / 'exact_convex_closure.csv'); et = pd.read_csv(DBL / 'convex_escape_test.csv')
sel = lambda m, geo, col: g[(g.method == m) & (g.geometry == geo)].sort_values('rho')[col].to_numpy()
cvs = lambda d, col: cv[cv.design == d].sort_values('rho')[col].to_numpy()
slack = {('coll', 'after'): sel('post', 'implemented', 'input_slack'), ('coll', 'before'): sel('pre', 'implemented', 'input_slack'),
         ('coll', 'convex'): cvs('convex_before', 'input_slack'), ('ell', 'box'): sel('ell_pac', 'implemented', 'input_slack'),
         ('ell', 'convex'): ec.sort_values('rho').convex_slack.to_numpy(), ('bonf', 'box'): bf.closed_slack.to_numpy(),
         ('bonf', 'convex'): bf.convex_slack.to_numpy()}
esc = {('coll', 'after'): 100 * sel('post', 'implemented', 'risk'), ('coll', 'before'): 100 * sel('pre', 'implemented', 'risk'),
       ('coll', 'convex'): cvs('convex_before', 'escapes') / 800, ('ell', 'box'): et.closed_box_escapes.to_numpy() / 800,
       ('ell', 'convex'): et.convex_escapes.to_numpy() / 800, ('bonf', 'box'): 100 * bf.closed_escape.to_numpy()}
style = {('coll', 'after'): ('C0', ':', 'o', 'Collective box, closed after calibration'),
         ('coll', 'before'): ('C0', '-', 'o', 'Collective box, closed before calibration'),
         ('coll', 'convex'): ('C0', '--', 's', 'Collective, least convex sections, before'),
         ('ell', 'box'): ('C1', '-', '^', 'Ellipsoid score, closed box'),
         ('ell', 'convex'): ('C1', '--', '^', 'Ellipsoid score, least convex sections'),
         ('bonf', 'box'): ('0.45', '-', 'D', 'Separate budgets, closed box'),
         ('bonf', 'convex'): ('0.45', '--', 'D', 'Separate budgets, least convex sections')}
fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.3))
for k, (c, ls, mk, lab) in style.items():
    ax[0].plot(rho, slack[k], color=c, ls=ls, marker=mk, ms=3.5, lw=1.2, label=lab)
    if k in esc: ax[1].plot(rho, esc[k], color=c, ls=ls, marker=mk, ms=3.5, lw=1.2)
ax[0].axhspan(-0.35, 0, color='0.9', zorder=0); ax[0].text(0.0, -0.05, 'no admissible input below 0', fontsize=6.5, color='0.35', va='center')
ax[0].axhline(0, color='0.5', lw=0.6); ax[0].set_ylim(-0.35, 0.85)
ax[0].set_ylabel('Spare input range'); ax[0].set_xlabel(r'Temporal dependence $\rho$'); ax[0].set_title('(a) Input range left for the plan', fontsize=8)
eps = 4.706
ax[1].axhline(eps, color='k', lw=0.7, ls='-.'); ax[1].text(0.0, eps + 0.15, r'certified risk $\varepsilon_{N,s}(\beta)=4.71\%$', fontsize=7)
ax[1].set_ylabel('Test escapes (%)'); ax[1].set_xlabel(r'Temporal dependence $\rho$'); ax[1].set_title('(b) Escapes from the implemented tube', fontsize=8)
ax[1].set_ylim(0, 5.6)
for a in ax: a.set_xticks(rho); a.set_xticklabels(['0', '.3', '.6', '.85', '.95'])
fig.legend(loc='lower center', ncol=4, fontsize=6.6, frameon=False, bbox_to_anchor=(0.5, -0.03))
fig.tight_layout(rect=(0, 0.13, 1, 1)); fig.savefig(DEST / 'double_sweep_v1.pdf', bbox_inches='tight')
m = pd.read_csv(EXP / 'double_mission_vs_union.csv')
fig, a = plt.subplots(figsize=(3.45, 2.3))
a.plot(rho, m.q_union, color='0.45', ls='--', marker='D', ms=3.5, lw=1.2, label=r'Union bound over $T=35$ updates')
a.plot(rho, m.q_mission, color='C0', marker='o', ms=3.5, lw=1.6, label='Whole mission counted once')
a.plot(rho, m.q_window, color='0.65', marker='s', ms=3, lw=1.0, label='Single prediction window')
for x, u, q in zip(rho, m.q_union, m.q_mission):
    a.annotate(f'$-${100*(1-q/u):.0f}%', (x, u), fontsize=6.5, ha='center', xytext=(0, 6), textcoords='offset points', color='C0')
a.set_xticks(rho); a.set_xticklabels(['0', '.3', '.6', '.85', '.95']); a.set_ylim(0, 7.3)
a.set_xlabel(r'Temporal dependence $\rho$'); a.set_ylabel('Tube scale (multiple of template)')
a.legend(fontsize=6.5, frameon=False, loc='lower left'); fig.tight_layout(); fig.savefig(DEST / 'mission_vs_union.pdf', bbox_inches='tight')
print('ok')
