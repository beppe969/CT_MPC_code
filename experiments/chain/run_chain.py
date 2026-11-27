"""Regenerate the six-state experiment, including CSVs and the saved geometry.

Run with Python 3.12, numpy, scipy (1.18.1 recommended, see README) and threadpoolctl. The QP uses HiGHS
through SciPy's bundled bindings; an installed highspy package also works.
"""
from __future__ import annotations

import csv
import json
import math
import os
import platform
import time
from pathlib import Path

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np
import scipy
from scipy import linalg, sparse, stats
from threadpoolctl import threadpool_limits

try:
    import highspy as hs
    Highs = hs.Highs
except ImportError:
    import scipy.optimize._highspy._core as hs
    Highs = hs._Highs

OUT = Path(os.environ.get("CTMPC_OUT", Path(__file__).resolve().parents[2] / "outputs")) / "chain"
OUT.mkdir(parents=True, exist_ok=True)
ROOT = OUT
H, T, N_TUNE, N_CAL, N_TEST, N_RUN = 40, 20, 800, 2500, 5000, 40
L = H + T - 1
RANK = N_CAL - 100
CONF_RANK = math.ceil((N_CAL + 1) * .95)
RHOS = (0.0, 0.85)
XMAX = np.array([1.8] * 3 + [1.1] * 3)
UMAX = np.array([1.8, 1.8])
X0 = np.array([1.18, -.40, .52, .52, -.25, .15])
Q = np.diag([1.] * 3 + [.25] * 3)
R = .06 * np.eye(2)
GROWTH = np.array([.003, .0025, .0035, .011, .008, .010])
IDIO = np.array([.0015] * 3 + [.003] * 3)
TIMES = []
SUMMARY, RUNS, GRID, GEOMETRY = [], [], [], {}

def chain():
    # Unit masses coupled to neighbours and clamped walls.
    lap = np.diag([2., 2., 2.]) - np.diag([1., 1.], 1) - np.diag([1., 1.], -1)
    ac = np.block([[np.zeros((3, 3)), np.eye(3)], [-lap, -.40 * lap]])
    bc = np.zeros((6, 2))
    bc[3, 0] = bc[5, 1] = 1.
    aug = np.zeros((8, 8))
    aug[:6, :6], aug[:6, 6:] = ac, bc
    disc = linalg.expm(.20 * aug)
    return disc[:6, :6], disc[:6, 6:]

A, B = chain()
P = linalg.solve_discrete_are(A, B, Q, R)
S = R + B.T @ P @ B
K = -np.linalg.solve(S, B.T @ P @ A)
F = A + B @ K
POW = np.array([np.linalg.matrix_power(F, i) for i in range(L + 1)])

def draw(n, length, rho, rng):
    shared = rng.standard_t(5, (n, 1)) / np.sqrt(5 / 3)
    local = rng.standard_t(5, (n, length)) / np.sqrt(5 / 3)
    shock = np.sqrt(rho) * shared + np.sqrt(1-rho) * local
    w = shock[:, :, None] * GROWTH + rng.normal(size=(n, length, 6)) * IDIO
    return w

def residual(w):
    e = np.empty_like(w)
    past = np.zeros((len(w), 6))
    for t in range(w.shape[1]):
        past = past @ F.T + w[:, t]
        e[:, t] = past
    return e

def record(rho, method, op, milliseconds):
    TIMES.append(dict(rho=rho, method=method, operation=op, milliseconds=milliseconds))

def timed(rho, method, op, func, *args, repeat=5):
    for i in range(repeat):
        start = time.perf_counter()
        result = func(*args)
        record(rho, method, op, 1000 * (time.perf_counter() - start))
    return result

def orderstat(s, rank):
    return np.partition(s, rank - 1)[rank - 1]

def boxscore(abs_paths, scale):
    return (abs_paths / scale).max(axis=(1, 2))

def close(scale):
    out = scale.copy()
    for j in range(1, H):
        out[j] = np.maximum(out[j], out[j-1] + abs(POW[j]) @ out[0])
    return out

def objective(b):
    return (b / XMAX).sum() + (b[:-1] @ abs(K).T / UMAX).sum()

def fit(abs_tune, raw):
    rank = math.ceil(N_TUNE * RANK / N_CAL)
    def evaluation(template):
        closed = close(template)
        q = orderstat(boxscore(abs_tune, closed), rank)
        return q * objective(closed)

    # A tie retains the simpler candidate or the value already in use.
    chosen, choice = raw.copy(), (1., 1.)
    best = evaluation(chosen)
    for stage1 in (.55, .75, 1., 1.35):
        for ratio in (.7, .85, 1., 1.2, 1.45):
            candidate = raw.copy()
            candidate[0] *= stage1
            candidate[:, :3] *= ratio
            loss = evaluation(candidate)
            if loss < best - 1e-10:
                best, chosen, choice = loss, candidate, (stage1, ratio)

    multipliers = np.ones(6)
    for sweep in range(2):
        for axis in range(6):
            anchor = chosen.copy()
            previous = multipliers[axis]
            for factor in (.75, .85, .92, .96, 1.04, 1.09, 1.16, 1.30):
                candidate = anchor.copy()
                candidate[:, axis] *= factor
                loss = evaluation(candidate)
                if loss < best - 1e-10:
                    best, chosen = loss, candidate
                    multipliers[axis] = previous * factor
    return close(chosen), (*choice, *multipliers)

def covariance(tune):
    # Symmetry fixes the centre at zero before calibration.
    return np.einsum('nti,ntj->tij', tune, tune) / len(tune) + 1e-12 * np.eye(6)

def ellscore(e, cov):
    inv = np.linalg.inv(cov)
    return np.sqrt(np.einsum('nti,tij,ntj->nt', e, inv, e, optimize=True).max(axis=1))

def ellmargins(cov, q):
    return (q * np.sqrt(np.diagonal(cov, axis1=1, axis2=2)),
            q * np.sqrt(np.einsum('ki,tij,kj->tk', K, cov, K)))

def shift(b):
    return max((b[j-1] + abs(POW[j]) @ b[0] - b[j]).max() for j in range(1, H))

def volume_radius(b):
    # Geometric mean of the six half widths, averaged over the horizon.
    return np.exp(np.log(b).mean(axis=1)).mean()

# Unit polytope in real modal coordinates, product of intervals and regular
# 24-gons. Supports sum independently over the blocks. Its dilation furnishes
# linear terminal constraints for the quadratic program.
def modal_polytope():
    ev, vec = linalg.eig(F)
    basis, blocks = [], []
    for i, lam in enumerate(ev):
        if abs(lam.imag) < 1e-9:
            basis.append(vec[:, i].real)
            blocks.append((np.array([[1.], [-1.]]), np.array([[1.], [-1.]])))
        elif lam.imag > 0:
            basis.extend([vec[:, i].real, vec[:, i].imag])
            t = 2 * np.pi * np.arange(24)/24
            normals = np.column_stack([np.cos(t), np.sin(t)])
            vertices = np.column_stack([np.cos(t+np.pi/24), np.sin(t+np.pi/24)])/np.cos(np.pi/24)
            blocks.append((normals, vertices))
    basis = np.column_stack(basis)
    normals = linalg.block_diag(*[bl[0] for bl in blocks]) @ np.linalg.inv(basis)
    def support(directions):
        directions = np.atleast_2d(directions) @ basis
        offset = 0
        out = np.zeros(len(directions))
        for _, vertices in blocks:
            n = vertices.shape[1]
            out += (directions[:, offset:offset+n] @ vertices.T).max(axis=1)
            offset += n
        return out
    return normals, support

D, support = modal_polytope()
SUPX, SUPU, SUPF = support(np.eye(6)), support(K), support(D @ F)
assert max(SUPF) < 1

def terminal(sx, su, first=None):
    # sx,su include a row at time zero. For indirect control use the
    # intersection over all absolute-time margins and nominal invariance.
    if first is None:
        rx, ru = XMAX - sx.max(axis=0), UMAX - su.max(axis=0)
        invariance_offset = np.zeros(len(D))
    else:
        tail = POW[H-1]
        rx = np.minimum(XMAX - sx[H], XMAX - sx[H-1] - abs(tail) @ first)
        ru = UMAX - su[H-1] - abs(K @ tail) @ first
        invariance_offset = abs(D @ F @ tail) @ first
    radius = min(np.min(rx/SUPX), np.min(ru/SUPU))
    state = np.max(radius * SUPX - rx)
    input_res = np.max(radius * SUPU - ru)
    invariant = np.max(radius * (SUPF - 1) + invariance_offset)
    valid = (radius > 0 and max(state, input_res, invariant) <= 1e-8
             and np.all(sx < XMAX) and np.all((su if first is None else su[:H]) < UMAX))
    return radius, valid, max(state, input_res, invariant), invariant

# Condense in d_t = v_t - K z_t. With the Riccati terminal weight the quadratic
# objective is sum d_t' S d_t plus a constant. For the indirect controller
# the same Hessian/gradient follows by averaging additive disturbance samples
# in sign pairs (including nonzero measured initial error).
def qp_geometry():
    g, m = [], []
    gx = np.zeros((6, 2*H))
    for t in range(H):
        gu = K @ gx
        gu[:, 2*t:2*t+2] += np.eye(2)
        g.extend([gx.copy(), gu])
        m.extend([POW[t], K @ POW[t]])
        gx = F @ gx
        gx[:, 2*t:2*t+2] += B
    g.append(D @ gx)
    m.append(D @ POW[H])
    return sparse.csc_matrix(np.vstack(g)), np.vstack(m)
G, M = qp_geometry()
HESS = sparse.tril(sparse.kron(sparse.eye(H), 2 * S), format='csc')

class Optimizer:
    def __init__(self):
        self.h = Highs()
        self.h.setOptionValue('output_flag', False)
        self.h.setOptionValue('threads', 1)
        self.h.setOptionValue('primal_feasibility_tolerance', 1e-8)
        self.model = hs.HighsLp()
        self.model.num_col_, self.model.num_row_ = G.shape[1], G.shape[0]
        self.model.col_cost_ = np.zeros(G.shape[1])
        self.model.col_lower_, self.model.col_upper_ = (np.full(G.shape[1], s*1e20) for s in (-1, 1))
        self.model.a_matrix_.format_ = hs.MatrixFormat.kColwise
        self.model.a_matrix_.start_, self.model.a_matrix_.index_, self.model.a_matrix_.value_ = G.indptr, G.indices, G.data
    def solve(self, z, sx, su, r, start=0, *, feasibility_only=False):
        b = np.r_[np.column_stack([XMAX-sx[start:start+H], UMAX-su[start:start+H]]).ravel(),
                  np.full(len(D), r)]
        lower, upper = -b - M@z, b - M@z
        # D already contains opposite terminal rows, so no separate lower bound.
        lower[-len(D):] = -1e20
        if np.all(lower <= 1e-11) and np.all(upper >= -1e-11):
            return K@z, 'unconstrained'
        self.model.row_lower_, self.model.row_upper_ = lower, upper
        status = self.h.passModel(self.model)
        assert status != hs.HighsStatus.kError
        if not feasibility_only:
            status = self.h.passHessian(HESS.shape[0], HESS.nnz, int(hs.HessianFormat.kTriangular), HESS.indptr, HESS.indices, HESS.data)
            assert status != hs.HighsStatus.kError
        self.h.run()
        result = self.h.getModelStatus()
        if result == hs.HighsModelStatus.kInfeasible:
            return None, 'infeasible'
        if result != hs.HighsModelStatus.kOptimal:
            raise RuntimeError(self.h.modelStatusToString(result))
        d = np.array(self.h.getSolution().col_value)
        gd = G@d
        if max(np.max(lower-gd), np.max(gd-upper)) > 2e-6:
            raise ValueError('QP result failed independent feasibility check')
        return K@z + d[:2], 'constrained'

def withzero(a):
    return np.vstack([np.zeros(a.shape[1]), a])

def blank(v):
    return round(float(v), 11) if np.isfinite(v) else ''

def record_design(rho, name, b, u, scoretest, q, first=None,
                  use=True, indirect=False, fit_scale=None, rank=RANK):
    sx, su = withzero(b), withzero(u)
    if use:
        radius, ok, resid, inv = timed(rho, name, 'terminal', terminal, sx, su, first)
    else:
        radius, ok, resid, inv = np.nan, False, np.nan, np.nan
    risk = float(np.mean(scoretest > q))
    lower, upper = stats.binomtest(int((scoretest>q).sum()), len(scoretest)).proportion_ci(.95)
    summ = dict(rho=rho, method=name, length=len(b), rank=rank, q=q, escape=risk,
                n_test=len(scoretest), risk_ci_low=lower, risk_ci_high=upper,
                normalized_margin=objective(b[:H]) if not indirect else ((b[:H]/XMAX).sum()+(u[:H-1]/UMAX).sum()),
                width_sum=b[:H].sum(), geom_halfwidth=volume_radius(b[:H]), minimum_input_slack=np.min(UMAX-u[:H-1]),
                shift_residual='' if indirect else blank(shift(b[:H])),
                terminal_radius=blank(radius),terminal_max_residual=blank(resid),terminal_invariance_residual=blank(inv),
                fitted_first_scale='' if fit_scale is None else fit_scale[0], fitted_position_scale='' if fit_scale is None else fit_scale[1],
                fitted_axis_scales='' if fit_scale is None else ' '.join(f'{v:.6g}' for v in fit_scale[2:]),
                design_status='score_only' if not use else ('admissible' if ok else 'failed'))
    SUMMARY.append(summ)
    key=name+'_'+str(rho).replace('.','_')
    GEOMETRY[key+'_state']=b
    GEOMETRY[key+'_input']=u
    if not ok:
        return None
    return name, sx, su, radius, indirect

def grid_and_rollouts(rho, methods, disturbance, *, check_slice=True):
    optimizer = Optimizer()
    positions = np.linspace(-XMAX[0], XMAX[0], 11) if check_slice else ()
    for name, sx, su, radius, indirect in methods:
        def solve(z, k=0, measure=False):
            start = time.perf_counter()
            result, kind = optimizer.solve(z, sx, su, radius, k if indirect else 0)
            elapsed = 1000*(time.perf_counter()-start)
            if measure:
                record(rho, name, 'online_all', elapsed)
                record(rho, name, 'online_'+kind, elapsed)
            return result
        for p in positions:
            for vel in np.linspace(-XMAX[3], XMAX[3], 11):
                x = np.array([p, 0, 0, vel, 0, 0])
                good = solve(x) is not None
                GRID.append(dict(rho=rho, method=name, p1=p, v1=vel, feasible=int(good)))
        for episode, w in enumerate(disturbance):
            x, z = X0.copy(), X0.copy()
            physical_failure = False
            cost, steps = 0., 0
            for k in range(T):
                if not indirect:
                    z = x
                v = solve(z, k, True)
                if v is None:
                    break
                u = v + K@(x-z)
                cost += x@Q@x + u@R@u
                physical_failure |= bool(np.any(abs(u)>UMAX+1e-7))
                z = A@z+B@v
                x = A@x+B@u+w[k]
                physical_failure |= bool(np.any(abs(x)>XMAX+1e-7))
                steps += 1
            final_reset = ''
            if steps == T and not indirect:
                final_reset = int(solve(x) is not None)
            RUNS.append(dict(rho=rho, method=name, episode=episode,
                        completed=int(steps==T), applied_steps=steps,
                        any_observed_violation=int(physical_failure), final_reset_feasible=final_reset,
                        cost=cost if steps==T else ''))

def run(rho, seed):
    tuning_seed = np.random.SeedSequence(seed).spawn(1)[0]
    final_seeds = np.random.SeedSequence(971486 + seed - 82640).spawn(3)
    rngs = [np.random.default_rng(child) for child in [tuning_seed, *final_seeds]]
    tune, cal, test = [residual(draw(n, L, rho, rng)) for n, rng in zip((N_TUNE,N_CAL,N_TEST),rngs[:3])]
    trials = draw(N_RUN,T,rho,rngs[3])
    abs_tune, abs_cal, abs_test = map(np.abs,(tune[:,:H],cal[:,:H],test[:,:H]))
    raw = timed(rho, 'shared', 'tuning_scale', np.quantile, abs_tune, .75, 0)
    closed = timed(rho, 'pre', 'closure', close, raw)
    fitted, choice = timed(rho, 'fit', 'optimize_template', fit, abs_tune, raw)
    methods = []
    for name, template in [('raw',raw), ('post',raw), ('pre',closed), ('fit',fitted)]:
        sc = timed(rho,name,'score',boxscore,abs_cal,template)
        q = timed(rho,name,'rank',orderstat,sc,RANK)
        b = q * template
        if name=='post':
            b=timed(rho,name,'closure',close,b)
        testscore = boxscore(abs_test,b)
        method=record_design(rho,name,b,b@abs(K).T,testscore,1.,first=b[0],use=name!='raw',
                             fit_scale=choice if name=='fit' else None)
        SUMMARY[-1]['q']=q
        if method: methods.append(method)
    cov=timed(rho,'indirect','tuning_covariance',covariance,tune)
    calell=timed(rho,'indirect','score',ellscore,cal,cov)
    testell=ellscore(test,cov)
    for name,rank in [('indirect',RANK),('indirect_marginal',CONF_RANK)]:
        q=timed(rho,name,'rank',orderstat,calell,rank)
        b,u=ellmargins(cov,q)
        method=record_design(rho,name,b,u,testell,q,first=None,indirect=True,rank=rank)
        if method: methods.append(method)
    assert np.all(GEOMETRY['pre_'+str(rho).replace('.','_')+'_state']
                  <= GEOMETRY['post_'+str(rho).replace('.','_')+'_state']+1e-12)
    grid_and_rollouts(rho,methods,trials)
    write()

def writecsv(name, rows):
    with (ROOT/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

def processor_name():
    cpuinfo = Path('/proc/cpuinfo')
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith('model name'):
                return line.partition(':')[2].strip()
    return platform.processor() or platform.machine() or 'unknown'

def write():
    writecsv('designs.csv',SUMMARY)
    writecsv('rollouts.csv',RUNS)
    writecsv('initial_grid.csv',GRID)
    writecsv('timings.csv',TIMES)
    timing_summary=[]
    for rho,name,op in dict.fromkeys((s['rho'],s['method'],s['operation']) for s in TIMES):
        t=np.array([s['milliseconds'] for s in TIMES if (s['rho'],s['method'],s['operation'])==(rho,name,op)])
        lo,med,hi=np.quantile(t,[.25,.5,.75])
        timing_summary.append(dict(rho=rho,method=name,operation=op,n=len(t),ms_median=med,ms_q25=lo,ms_q75=hi))
    writecsv('timing_summary.csv',timing_summary)
    np.savez_compressed(ROOT/'geometry.npz',A=A,B=B,K=K,P=P,D=D,**GEOMETRY)
    paired=[]
    for rho in RHOS:
        pre={r['episode']:r['cost'] for r in RUNS if r['rho']==rho and r['method']=='pre' and r['completed']}
        if not pre: continue
        for name in ['post','pre','fit','indirect','indirect_marginal']:
            rows=[r for r in RUNS if r['rho']==rho and r['method']==name]
            if not rows: continue
            costs=np.array([r['cost'] for r in rows if r['completed']])
            diffs=np.array([r['cost']-pre[r['episode']] for r in rows if r['completed'] and r['episode'] in pre])
            mu=diffs.mean() if len(diffs) else np.nan
            err=stats.t.ppf(.975,len(diffs)-1)*diffs.std(ddof=1)/np.sqrt(len(diffs)) if len(diffs)>1 else np.nan
            paired.append(dict(rho=rho,method=name,grid_feasible=sum(g['feasible'] for g in GRID if g['rho']==rho and g['method']==name),
                    completed=len(costs),any_observed_violation=sum(r['any_observed_violation'] for r in rows),
                    final_reset_checks=sum(r['final_reset_feasible']!='' for r in rows),
                    final_reset_feasible=sum(r['final_reset_feasible']==1 for r in rows),
                    mean_cost=blank(costs.mean()) if len(costs) else '',n_pairs=len(diffs),
                    delta_vs_pre=blank(mu),paired_low=blank(mu-err),paired_high=blank(mu+err)))
    writecsv('performance.csv',paired)
    details=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                 highs=Highs().version(),processor=processor_name(),
                 horizon=H,mission_updates=T,indirect_score_length=L,tuning=N_TUNE,calibration=N_CAL,testing=N_TEST,rollouts=N_RUN,
                 calibration_confidence=.95,pac_risk=stats.beta.ppf(.95,101,2400),pac_rank=RANK,marginal_rank=CONF_RANK,
                 cost_lyapunov_residual=float(np.max(np.abs(F.T@P@F-P+Q+K.T@R@K))),
                 contraction_factor=float(max(SUPF)),tuning_seed_base=82640,final_independent_seed_base=971486,offline_repetitions=5)
    (ROOT/'settings.json').write_text(json.dumps(details, indent=2)+'\n')

if __name__=='__main__':
    with threadpool_limits(limits=1):
        for i,rho in enumerate(RHOS):
            run(rho,82640+i)
            print('Completed',rho,flush=True)
    from plot_slack import plot
    plot()
