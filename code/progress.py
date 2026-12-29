"""
progress.py -- progress-aware stopping model of cutting reasoning short.

A single FCFS server; Poisson arrivals at rate lam; task types i.i.d. with probabilities pi,
revealed at service.  The service of a type-k request consists of a pre-reasoning phase of
(1 - phi) t_k seconds, reasoning at c_k seconds per token, and a post-reasoning phase of phi t_k
seconds (answer generation).  Tokens already generated are kept: the controller observes the
number n in system, the type k and the progress r (tokens), and decides at every token-grid
point whether to keep reasoning or to stop and answer.  A request that stops at r earns A_k(r).
Delay costs h per request per second.  Progress is deterministic; reasoning cannot exceed rmax_k.

The model is solved as an average-cost semi-Markov decision process on the grid
r = 0, q_k, 2 q_k, ..., with policy iteration and sparse linear solves.  Arrivals beyond N in
system are blocked (the reported boundary mass shows that this is immaterial).

Every rule that caps reasoning at a value r(n) depending on the current number in system
(the committed or revisable tables used with re-planning, the idle-time rule, the marginal
rule) is a threshold policy of this model and can be evaluated exactly with `evaluate`.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.stats import poisson


def _pois(mean, tol=1e-14):
    if mean <= 0:
        return np.array([1.0])
    L = int(poisson.ppf(1 - tol, mean)) + 2
    p = poisson.pmf(np.arange(L), mean)
    return p / p.sum()


def light_traffic_budget(ty, h):
    """b0 solving A'(b) = h c for the calibrated family (0 if reasoning never pays)."""
    v = ty.theta1 * ty.gamma / (h * ty.c)
    return float(np.log(v) / ty.gamma) if v > 1 else 0.0


def marginal_rule(ty, h, n):
    """reason while A'(r)/c > n h: r(n) = ln(theta1 gamma / (n h c)) / gamma, floored at 0."""
    v = ty.theta1 * ty.gamma / (n * h * ty.c)
    return float(np.log(v) / ty.gamma) if v > 1 else 0.0


class PAModel:
    def __init__(self, types, pi, lam, h, phi=1.0, N=40, rmax=None, q=None, max_steps=700):
        self.types, self.pi, self.lam, self.h, self.phi, self.N = types, np.asarray(pi, float), lam, h, phi, N
        K = self.K = len(types)
        b0 = [light_traffic_budget(ty, h) for ty in types]
        self.rmax = rmax if rmax is not None else [max(30.0, 1.25 * b + 20.0) for b in b0]
        self.q = q if q is not None else [max(1, int(np.ceil(r / max_steps))) for r in self.rmax]
        self.M = [int(np.ceil(r / qq)) for r, qq in zip(self.rmax, self.q)]
        self.offs = np.concatenate([[0], np.cumsum([N * (m + 1) for m in self.M])]).astype(int)
        self.nR = int(self.offs[-1]); self.nZ = N * K; self.nS = self.nR + self.nZ
        self._build()

    # index helpers
    def ridx(self, n, k, i):
        return self.offs[k] + (n - 1) * (self.M[k] + 1) + i

    def zidx(self, n, k):
        return self.nR + (n - 1) * self.K + k

    def _build(self):
        N, K, lam, h, phi = self.N, self.K, self.lam, self.h, self.phi
        n_l, k_l, i_l, r_l = [], [], [], []
        for k in range(K):
            M = self.M[k]
            nn, ii = np.meshgrid(np.arange(1, N + 1), np.arange(M + 1), indexing="ij")
            n_l.append(nn.ravel()); i_l.append(ii.ravel()); k_l.append(np.full(nn.size, k)); r_l.append(ii.ravel() * self.q[k])
        self.n = np.concatenate(n_l); self.k = np.concatenate(k_l); self.i = np.concatenate(i_l)
        self.r = np.concatenate(r_l).astype(float)
        th0 = np.array([t.theta0 for t in self.types]); th1 = np.array([t.theta1 for t in self.types])
        gam = np.array([t.gamma for t in self.types]); cc = np.array([t.c for t in self.types])
        tt = np.array([t.t for t in self.types])
        self.Arew = th0[self.k] + th1[self.k] * (1 - np.exp(-gam[self.k] * self.r))
        dt = np.array([self.q[k] * cc[k] for k in range(K)])
        self.dt = dt[self.k]
        self.c_cont = h * (self.n * self.dt + lam * self.dt ** 2 / 2)
        self.at_cap = self.i == np.array(self.M)[self.k]
        # continue transitions: (n, k, i) -> (min(n + a, N), k, i + 1)
        rows, cols, vals = [], [], []
        for k in range(K):
            pa = _pois(lam * dt[k])
            sel = np.where((self.k == k) & ~self.at_cap)[0]
            for a, p in enumerate(pa):
                nn = np.minimum(self.n[sel] + a, N)
                rows.append(sel); cols.append(self.ridx(nn, k, self.i[sel] + 1)); vals.append(np.full(sel.size, p))
        self.Pc = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(self.nR, self.nS))
        # stop node Z(n,k): post phase, departure, idle if empty, next type, pre phase
        tpost = phi * tt; tpre = (1 - phi) * tt
        zr, zc, zv = [], [], []
        self.cZ = np.zeros(self.nZ); self.tauZ = np.zeros(self.nZ)
        for n in range(1, N + 1):
            for k in range(K):
                z = self.zidx(n, k) - self.nR
                p1 = _pois(lam * tpost[k])
                cost = h * (n * tpost[k] + lam * tpost[k] ** 2 / 2); tau = tpost[k]
                dist = {}
                for a1, w1 in enumerate(p1):
                    n2 = min(n + a1, N) - 1
                    if n2 == 0:
                        tau += w1 / lam; n2 = 1
                    for j in range(K):
                        p2 = _pois(lam * tpre[j])
                        cost += w1 * self.pi[j] * h * (n2 * tpre[j] + lam * tpre[j] ** 2 / 2)
                        tau += w1 * self.pi[j] * tpre[j]
                        for a2, w2 in enumerate(p2):
                            key = (min(n2 + a2, N), j)
                            dist[key] = dist.get(key, 0.0) + w1 * self.pi[j] * w2
                self.cZ[z] = cost; self.tauZ[z] = tau
                for (n3, j), p in dist.items():
                    zr.append(z); zc.append(self.ridx(n3, j, 0)); zv.append(p)
        self.Pz = sparse.csr_matrix((zv, (zr, zc)), shape=(self.nZ, self.nS))
        self.zof = np.array([self.zidx(n, k) for n, k in zip(self.n, self.k)])

    # ---------------------------------------------------------------- policies
    def policy_from_thresholds(self, thr):
        """thr[n-1, k]: stop as soon as progress reaches thr (first grid point at or above it)."""
        thr = np.asarray(thr, float)
        if thr.ndim == 1:
            thr = thr[:, None]
        t = thr[np.minimum(self.n, thr.shape[0]) - 1, self.k]
        return (self.r >= t - 1e-9) | self.at_cap

    def thresholds(self, stop):
        """smallest stopping progress for each (n, k) and whether the stop set is an upper interval."""
        thr = np.zeros((self.N, self.K)); ok = True
        for k in range(self.K):
            S = stop[self.k == k].reshape(self.N, self.M[k] + 1)
            for n in range(self.N):
                first = int(np.argmax(S[n]))
                thr[n, k] = first * self.q[k]
                if not S[n, first:].all():
                    ok = False
        return thr, ok

    # ---------------------------------------------------------------- evaluation
    def _system(self, stop):
        nR, nS = self.nR, self.nS
        # reasoning rows
        Ps = sparse.csr_matrix((np.ones(int(stop.sum())), (np.where(stop)[0], self.zof[stop])), shape=(nR, nS))
        keep = sparse.diags((~stop).astype(float))
        PR = keep @ self.Pc + Ps
        P = sparse.vstack([PR, self.Pz]).tocsr()
        c = np.concatenate([np.where(stop, -self.Arew, self.c_cont), self.cZ])
        tau = np.concatenate([np.where(stop, 0.0, self.dt), self.tauZ])
        hold = np.concatenate([np.where(stop, 0.0, self.c_cont), self.cZ])
        rew = np.concatenate([np.where(stop, self.Arew, 0.0), np.zeros(self.nZ)])
        return P, c, tau, hold, rew

    def evaluate(self, stop):
        P, c, tau, hold, rew = self._system(stop)
        nS = self.nS; ref = self.zidx(1, 0)
        A = (sparse.identity(nS, format="csr") - P).tocoo()
        m = A.col != ref
        rows = np.concatenate([A.row[m], np.arange(nS)]); cols = np.concatenate([A.col[m], np.full(nS, ref)])
        vals = np.concatenate([A.data[m], tau])
        Msys = sparse.csc_matrix((vals, (rows, cols)), shape=(nS, nS))
        sol = spsolve(Msys, c)
        g = sol[ref]; w = sol.copy(); w[ref] = 0.0
        # stationary distribution of the embedded chain
        AT = (sparse.identity(nS, format="csr") - P).T.tolil()
        AT[ref, :] = np.ones(nS)
        rhs = np.zeros(nS); rhs[ref] = 1.0
        nu = spsolve(AT.tocsc(), rhs); nu = np.maximum(nu, 0); nu /= nu.sum()
        cyc = float(nu @ tau)
        EA = float(nu @ rew) / cyc / self.lam
        EN = float(nu @ hold) / cyc / self.h
        ET = EN / self.lam
        nstate = np.concatenate([self.n, np.repeat(np.arange(1, self.N + 1), self.K)])
        bmass = float(nu[nstate >= self.N - 2].sum())
        return dict(g=g, w=w, nu=nu, EA=EA, ET=ET, J=EA - self.h * ET, J_from_g=-g / self.lam, boundary_mass=bmass)

    def improve(self, ev, stop):
        w, g = ev["w"], ev["g"]
        Qs = -self.Arew + w[self.zof]
        Qc = self.c_cont - g * self.dt + self.Pc @ w
        tol = 1e-12 * (1 + np.abs(Qc))
        new = (Qs < Qc - tol) | self.at_cap
        tie = (np.abs(Qs - Qc) <= tol) & ~self.at_cap
        return np.where(tie, stop, new)

    def solve(self, stop0=None, maxit=60):
        if stop0 is None:
            thr = np.array([[marginal_rule(ty, self.h, n) for ty in self.types] for n in range(1, self.N + 1)])
            stop0 = self.policy_from_thresholds(thr)
        stop = stop0.copy()
        for it in range(maxit):
            ev = self.evaluate(stop)
            new = self.improve(ev, stop)
            changed = int((new != stop).sum())
            stop = new
            if changed == 0:
                break
        ev = self.evaluate(stop)
        thr, ok = self.thresholds(stop)
        ev.update(stop=stop, thr=thr, threshold_structure=ok, iters=it + 1)
        return ev
