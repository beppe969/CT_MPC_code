"""Exact gauge of the least convex shift-compatible enlargement of box seeds.

C_t = conv U_{k<=t} (L_k + sum_{k<=i<t} F^i W), with L_k boxes of half-widths seed[k-1]
and W = L_1. With mixing weights mu_k, C_t is one zonotope whose L_k generators have
coefficients in [-mu_k, mu_k] and whose F^i W generators have coefficients bounded by
sum_{k<=i} mu_k. The gauge (smallest lambda with e in lambda*C_t) is one LP.
"""
import numpy as np
from scipy import optimize, sparse
import warnings
warnings.filterwarnings('ignore', category=optimize.OptimizeWarning)

class Gauge:
    def __init__(self, seed, POW, ndirs=40, rng=0):
        self.seed, self.POW = np.asarray(seed), POW
        self.H, self.n = self.seed.shape
        self.forms = {}
        g = np.random.default_rng(rng).normal(size=(ndirs, self.n))
        self.dirs = np.vstack([np.eye(self.n), g / np.linalg.norm(g, axis=1, keepdims=True)])
        self.hC = self.support(self.dirs)                     # H x ndirs

    def support(self, dirs):
        out, best = np.empty((self.H, len(dirs))), None
        for t in range(self.H):
            Lt = np.abs(dirs) @ self.seed[t]
            best = Lt if best is None else np.maximum(Lt, best + np.abs(dirs @ self.POW[t]) @ self.seed[0])
            out[t] = best
        return out

    def _form(self, t):
        if t not in self.forms:
            n, s = self.n, self.seed
            axes = [np.diag(s[j]) for j in range(t)] + [self.POW[i] @ np.diag(s[0]) for i in range(1, t)]
            weights = np.vstack([np.eye(t), np.tril(np.ones((t - 1, t)))]) if t > 1 else np.eye(1)
            mass = np.repeat(weights, n, axis=0); m = len(mass)
            M = sparse.csr_matrix(mass); I = sparse.eye(m)
            Aub = sparse.vstack([sparse.hstack([-M, I]), sparse.hstack([-M, -I])], format='csr')
            Aeq = sparse.csr_matrix(np.hstack([np.zeros((n, t)), np.column_stack(axes)]))
            self.forms[t] = (np.r_[np.ones(t), np.zeros(m)], Aub, np.zeros(2 * m), Aeq,
                             [(0, None)] * t + [(None, None)] * m)
        return self.forms[t]

    def stage_gauge(self, t, e):
        c, Aub, bub, Aeq, bnd = self._form(t)
        lp = optimize.linprog(c, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=e, bounds=bnd,
                              method='highs', options={'threads': 1})
        assert lp.success, lp.message
        return lp.fun

    def bounds(self, E):
        """Per-stage lower (support directions) and upper (single seed box) gauge bounds."""
        lo = np.max(np.abs(np.einsum('ntd,gd->ntg', E, self.dirs)) / self.hC[None], axis=2)
        up = np.max(np.abs(E) / self.seed[None], axis=2)
        return lo, up

    def exact(self, Ei, lo_t, up_t, stop_above=np.inf):
        best = lo_t.max()
        for t in np.argsort(-up_t):
            if up_t[t] <= best or best > stop_above:
                break
            best = max(best, self.stage_gauge(t + 1, Ei[t])); self.lps = getattr(self, 'lps', 0) + 1
        return best

    def rank_from_top(self, E, k):
        """k-th largest exact path score max_t gauge_t, solving LPs only where needed."""
        lo_t, up_t = self.bounds(E)
        lo, up = lo_t.max(1), up_t.max(1)
        done = np.zeros(len(E), bool); self.lps = 0
        while True:
            thr = np.sort(lo)[::-1][k - 1]       # q >= thr
            qhi = np.sort(up)[::-1][k - 1]       # q <= qhi
            und = ~done & (up > thr) & (lo < qhi)
            if not und.any():
                break
            for i in np.flatnonzero(und)[np.argsort(-up[und])][:10]:
                v = self.exact(E[i], lo_t[i], up_t[i], stop_above=qhi)
                if v >= qhi:
                    lo[i] = v
                else:
                    lo[i] = up[i] = v
                done[i] = True
        self.n_exact = int(done.sum())
        return np.sort(lo)[::-1][k - 1]

    def escapes(self, E, q):
        lo_t, up_t = self.bounds(E)
        lo, up = lo_t.max(1), up_t.max(1)
        out = lo > q + 1e-9
        und = np.flatnonzero(~out & (up > q + 1e-9))
        for i in und:
            out[i] = self.exact(E[i], lo_t[i], up_t[i], stop_above=q + 1e-9) > q + 1e-9
        return out
