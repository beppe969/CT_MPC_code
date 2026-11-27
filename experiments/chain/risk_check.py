"""Accuracy check for the escape column of the three-mass chain table.

For each dependence level this program rebuilds the tuning and calibration
samples of run_chain.py from the recorded seeds, recomputes the admissible
designs and estimates their escape risk on 400,000 new independent paths.
It then recalibrates the close-before shape on 1,000 independent calibration
samples and records how often the risk exceeds the 95%-confidence limit.
Run `python risk_check.py` in this directory; it writes risk_check.csv.
"""
import csv
import numpy as np
from scipy import stats
import run_chain as rc

N_BIG, BATCH, N_REP, N_REF = 400_000, 10_000, 1000, 200_000
LIMIT = stats.beta.ppf(.95, 101, 2400)
rows = []
for i, rho in enumerate(rc.RHOS):
    seed = 82640 + i
    tuning_seed = np.random.SeedSequence(seed).spawn(1)[0]
    final = np.random.SeedSequence(971486 + seed - 82640).spawn(3)
    rngs = [np.random.default_rng(c) for c in [tuning_seed, *final]]
    tune, cal = [rc.residual(rc.draw(n, rc.L, rho, r))
                 for n, r in zip((rc.N_TUNE, rc.N_CAL), rngs[:2])]
    abs_tune, abs_cal = np.abs(tune[:, :rc.H]), np.abs(cal[:, :rc.H])
    raw = np.quantile(abs_tune, .75, 0)
    pre = rc.close(raw)
    fitted, _ = rc.fit(abs_tune, raw)
    cov = rc.covariance(tune)
    q = {'pre': rc.orderstat(rc.boxscore(abs_cal, pre), rc.RANK),
         'fit': rc.orderstat(rc.boxscore(abs_cal, fitted), rc.RANK),
         'indirect': rc.orderstat(rc.ellscore(cal, cov), rc.RANK)}
    escapes = dict.fromkeys(q, 0)
    rng = np.random.default_rng(500_000 + i)
    for _ in range(N_BIG // BATCH):
        e = rc.residual(rc.draw(BATCH, rc.L, rho, rng))
        a = np.abs(e[:, :rc.H])
        escapes['pre'] += int(np.sum(rc.boxscore(a, pre) > q['pre']))
        escapes['fit'] += int(np.sum(rc.boxscore(a, fitted) > q['fit']))
        escapes['indirect'] += int(np.sum(rc.ellscore(e, cov) > q['indirect']))
    for name, k in escapes.items():
        lo, hi = stats.binomtest(k, N_BIG).proportion_ci(.95)
        rows.append(dict(rho=rho, quantity='risk_of_reported_design', method=name,
                         value=k / N_BIG, ci_low=lo, ci_high=hi, n=N_BIG))
    # Distribution of the risk over independent calibration samples.
    ref = np.sort(rc.boxscore(np.abs(rc.residual(
        rc.draw(N_REF, rc.H, rho, np.random.default_rng(700_000 + i)))), pre))
    risks = []
    for r in range(N_REP):
        c = np.abs(rc.residual(rc.draw(rc.N_CAL, rc.H, rho,
                                       np.random.default_rng(10**6 + 10**4 * i + r))))
        qr = rc.orderstat(rc.boxscore(c, pre), rc.RANK)
        risks.append(1 - np.searchsorted(ref, qr, side='right') / N_REF)
    risks = np.array(risks)
    exceed = int(np.sum(risks > LIMIT))
    lo, hi = stats.binomtest(exceed, N_REP).proportion_ci(.95)
    rows += [dict(rho=rho, quantity='mean_risk_over_recalibrations', method='pre',
                  value=risks.mean(), ci_low='', ci_high='', n=N_REP),
             dict(rho=rho, quantity='fraction_exceeding_limit', method='pre',
                  value=exceed / N_REP, ci_low=lo, ci_high=hi, n=N_REP)]
    print('Completed', rho, flush=True)
with open(rc.ROOT / 'risk_check.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
