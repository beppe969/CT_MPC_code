# Collective Tube MPC — reproducibility package

Code and results for the numerical study (Section VIII) of

> G. C. Calafiore, **Collective Tube MPC With Distribution-Free Joint Safety Certificates**, revised manuscript TAC 26-1348 submitted to *IEEE Transactions on Automatic Control*.

The package reproduces every number, table and figure of Section VIII: the double integrator (Fig. 1, Table II, Fig. 2, the mission and indirect-feedback comparisons) and the chain of three masses (Table III, the risk checks, the mission comparison and the timings). It contains the code, the results of the runs reported in the paper, and a checker that compares every number printed in the paper with the result files.

This repository previously held the code for the original submission. That code is kept unchanged in [`original_submission/`](original_submission/) and in commit [`3920b83`](https://github.com/beppe969/CT_MPC_code/tree/3920b835bb397f59cdf3c90aa5ca9b2ff8cfb8b2).

## Quick start

Tested with Python 3.12 on Linux x86-64. From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python reproduce.py check     # checksums of the recorded results and code
python reproduce.py verify    # every number in Section VIII against the recorded results
```

To rerun the experiments (about 10 minutes for the double integrator and 15 minutes for the chain on one core; the two parts can run in parallel):

```bash
python reproduce.py run --part double   # writes outputs/double/
python reproduce.py run --part chain    # writes outputs/chain/
python reproduce.py compare             # outputs/ against reference/, file by file
python reproduce.py verify --source outputs
python reproduce.py figures --source outputs   # writes outputs/figures/
```

`python reproduce.py all` does the four steps in sequence. A single script can be rerun with `--only`, e.g. `python reproduce.py run --part double --only study.py`; later scripts read the files written by earlier ones, so run them in the listed order the first time.

All random draws use fixed seeds, and every linear and quadratic program is solved by HiGHS with one thread, so the reruns reproduce the recorded files exactly apart from timings. `compare` reports timing files as machine dependent and checks all other files to a relative tolerance of 1e-6.

## Where each result comes from

| Paper | Script (in `experiments/`) | Result files (in `reference/`) |
|---|---|---|
| Table II: collective box closed after / before, ellipsoid closed box, sample envelope; raw collective box | `double/study.py` | `double/geometry.csv`, `double/online_summary.csv`, `double/admissibility.csv` |
| Table II: collective least convex sections; Fig. 1 | `double/double_extra.py` | `double/double_convex_before.csv` |
| Table II: ellipsoid score with least convex sections | `double/exact_convex_closure.py`, `double/convex_escape_test.py`, `double/convex_closed_loop.py` | `double/exact_convex_closure.csv`, `double/convex_escape_test.csv`, `double/convex_closed_loop.csv` |
| Table II: separate budgets certified through Appendix B; share of summed risk lost; events per escape | `double/double_bonf_appB.py` | `double/double_bonf_appB.csv` |
| Table II: cost of separate budgets with least convex sections | `double/double_bonf_cost.py` | `double/double_bonf_cost.csv` (see note below) |
| Sec. VIII-C: closed loop, mission certificate, indirect-feedback controller, timings | `double/study.py` | `double/online_summary.csv`, `double/rollouts.csv`, `double/missions.csv`, `double/offline_ms.csv`, `double/solves.csv` |
| Fig. 2: mission versus union bound | `double/double_extra.py` | `double/double_mission_vs_union.csv` |
| Table III: boxes closed after / before, convex after, missions, indirect controller | `chain/matched_chain.py` (uses `run_chain.py`, `feasible_volume.py`) | `chain/v5_chain_summary.csv`, `chain/v5_chain_pairs.csv`, `chain/v5_chain_grid.csv`, `chain/designs.csv` |
| Table III: convex before, modular baseline; exact scoring times | `chain/chain_extra.py 0` and `1` | `chain/chain_extra_{0,1}.csv`, `chain/chain_extra_{0,1}_log.txt` |
| Sec. VIII-D: risk on 400,000 paths, 1000 recalibrations | `chain/risk_check.py` | `chain/risk_check.csv` |
| Sec. VIII-D: offline and online times | `chain/run_chain.py` | `chain/timing_summary.csv`, `chain/timings.csv` |

`tools/verify_paper.py` (run by `reproduce.py verify`) lists each of these numbers with its source and the value printed in the paper. `tools/make_figures.py` draws Figs. 1 and 2 from the CSV files; the versions in the paper are in `figures/`.

## Layout

```
reproduce.py            runner: check, verify, figures, run, compare, all
experiments/
  gauge_tools.py        exact gauge of a convex hull of zonotopes (scores for least convex sections)
  double/               double integrator, Sec. VIII-A to VIII-C
  chain/                chain of three masses, Sec. VIII-D
reference/              results of the runs reported in the paper
figures/                Figs. 1 and 2 as in the paper
tools/                  verify_paper.py, make_figures.py
original_submission/    code of the original submission (unchanged)
MANIFEST.sha256         checksums used by `reproduce.py check`
```

The scripts write to `outputs/` (or to the folder in the environment variable `CTMPC_OUT`) and never modify `reference/`. Each script starts with a short description of what it computes. Some outputs are diagnostics not used in the paper: `double_sweep.pdf` and `input_slack.pdf` (figures of the earlier draft), `feasible_volume.csv`, `excess_cost.csv` and `feasible_pairs.csv` (an earlier version of the chain comparison, kept because `matched_chain.py` reuses its functions), and the `fit` design in several files (a fitted template not reported in the revision).

## Notes

- **Solver version.** The recorded runs used SciPy 1.17.0. On some processors the HiGHS quadratic solver bundled with SciPy 1.17.0 returns solutions of the chain's MPC problem that violate a constraint by about 1e-5, and the chain code then stops at its own feasibility check. SciPy 1.18.1, pinned in `requirements.txt`, does not have this problem and reproduces the recorded files exactly.
- **Figures.** `figures/` holds the PDFs used in the paper, drawn with Matplotlib 3.11. Redrawn with the pinned Matplotlib 3.10.8, the curves and numbers are the same but labels may be placed slightly differently.
- **Timings** in the paper were measured on one thread of an Intel Xeon Platinum 8573C processor (and on a general-purpose machine for the exact scoring of least convex sections). Reruns report the times of your machine.
- **`double_bonf_cost.csv`** is new in this package: for the paper, the script printed these numbers instead of saving them. The file in `reference/` comes from a rerun.
- **Runtime.** Most of the time goes into the least convex sections (`double_extra.py`, about 6 minutes; `chain_extra.py`, about 3 minutes per setting) and the feasibility grids.

## Citation

If you use this code, please cite the paper above. Contact: Giuseppe C. Calafiore, Politecnico di Torino, giuseppe.calafiore@polito.it.

## License

GNU General Public License v3.0, see [`LICENSE`](LICENSE).
