
"""
thinking_congestion.py -- numerical engine for
"Thinking Under Congestion: Queue-Length-Dependent Reasoning Budgets for LLM Services".

Model primitives
  A_k(b) = theta0 + theta1 * (1 - exp(-gamma * b))    accuracy of a type-k request with budget b (tokens)
  s_k(b) = t + c * b                                   mean service time (seconds)
Objective (per request): J = E[A] - h * E[T]          h = delay cost in accuracy units per second.

Calibration: Ozbas and Bastopcu (2026a), Proc. IEEE ISIT 2026 (Table I; also https://arxiv.org/html/2601.10274v1), Qwen3-8B on one A100.
"""
import numpy as np
from scipy.special import lambertw
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.stats import poisson, nbinom
from scipy.optimize import minimize, minimize_scalar

OB_TABLE = {
    "AIME":     dict(theta1=0.6808, gamma=1.59e-4, theta0=0.000, t=0.1380, c=0.0120),
    "GSM8K":    dict(theta1=0.7230, gamma=3.20e-3, theta0=0.277, t=0.1459, c=0.0141),
    "GPQA":     dict(theta1=0.3552, gamma=4.41e-4, theta0=0.276, t=0.1674, c=0.0126),
    "CRUXEval": dict(theta1=0.4379, gamma=5.63e-4, theta0=0.000, t=0.0176, c=0.0124),
    "BBH":      dict(theta1=0.7146, gamma=1.75e-3, theta0=0.148, t=0.2073, c=0.0127),
    "ARC":      dict(theta1=0.3933, gamma=1.66e-1, theta0=0.490, t=0.0581, c=0.0119),
}
BMAX = 32768.0   # architectural cap on reasoning tokens used by Ozbas and Bastopcu

class TaskType:
    def __init__(self, name, theta1, gamma, theta0, t, c, bmax=BMAX):
        self.name, self.theta1, self.gamma, self.theta0 = name, theta1, gamma, theta0
        self.t, self.c, self.bmax = t, c, bmax
        self.Abar = theta0 + theta1 * (1 - np.exp(-gamma * bmax))
    def A(self, b):
        return self.theta0 + self.theta1 * (1 - np.exp(-self.gamma * np.asarray(b, float)))
    def dA(self, b):
        return self.theta1 * self.gamma * np.exp(-self.gamma * np.asarray(b, float))
    def s(self, b):
        return self.t + self.c * np.asarray(b, float)
    def Dbar(self):
        """index threshold: b*(D)=0 iff D >= Dbar"""
        return self.theta1 * self.gamma * self.t / self.c - self.theta0
    def b_star(self, D):
        """argmax_b (A(b)+D)/s(b) on [0,bmax]; closed form via Lambert W (Proposition 2)."""
        D = np.atleast_1d(np.asarray(D, float))
        out = np.empty_like(D)
        g0 = self.dA(0.0) * self.t - self.c * (self.A(0.0) + D)
        bm = self.bmax
        gm = self.dA(bm) * self.s(bm) - self.c * (self.A(bm) + D)
        zero = g0 <= 0
        top = (~zero) & (gm >= 0)
        mid = ~(zero | top)
        out[zero] = 0.0
        out[top] = bm
        if mid.any():
            Ab = self.theta0 + self.theta1
            z = (Ab + D[mid]) / self.theta1 * np.exp(-1.0 - self.gamma * self.t / self.c)
            u = -lambertw(-z, k=-1).real
            out[mid] = np.clip((u - 1.0) / self.gamma - self.t / self.c, 0.0, bm)
        return out
    def grid(self, n_lin=200, n_geo=500):
        """action grid for grid-based solvers: unit steps up to 200 tokens, then ~1% steps."""
        g = np.concatenate([np.arange(0, n_lin, 1.0), np.geomspace(n_lin, self.bmax, n_geo)])
        return np.unique(g)

def ob_types(names=None, bmax=BMAX):
    names = names or list(OB_TABLE)
    return [TaskType(nm, **OB_TABLE[nm], bmax=bmax) for nm in names]

# ---------------------------------------------------------------- static (Pollaczek-Khinchine) benchmark
def pk_sojourn(m1, m2, lam):
    rho = lam * m1
    if rho >= 1: return np.inf
    return m1 + lam * m2 / (2 * (1 - rho))

def static_eval(types, probs, budgets, lam, h, eta=0.0):
    """budgets: one per class; probs: class probabilities; classes are mixtures given by `types` list of
    (weights over true types) or plain TaskType objects."""
    m1 = m2 = EA = 0.0
    for cls, p, b in zip(types, probs, budgets):
        A, s1, s2 = class_moments(cls, b, eta)
        EA += p * A; m1 += p * s1; m2 += p * s2
    ET = pk_sojourn(m1, m2, lam)
    return dict(EA=EA, ET=ET, J=EA - h * ET, rho=lam * m1)

def class_moments(cls, b, eta):
    """cls is a TaskType or a list of (weight, TaskType) mixture."""
    if isinstance(cls, TaskType):
        cls = [(1.0, cls)]
    A = sum(w * ty.A(b) for w, ty in cls)
    s1 = sum(w * ty.s(b) for w, ty in cls)
    s2 = sum(w * (1 + eta) * ty.s(b) ** 2 for w, ty in cls)
    return float(A), float(s1), float(s2)

def static_opt(types, probs, lam, h, eta=0.0, shared=False, x0=None):
    """maximise the P-K objective over per-class budgets (or one shared budget)."""
    nc = 1 if shared else len(types)
    bmaxs = np.array([min(_bmax(cls) for cls in types)] if shared else [_bmax(cls) for cls in types])
    scale = 1000.0
    def neg(x):
        b = np.repeat(x[0], len(types)) * scale if shared else x * scale
        r = static_eval(types, probs, b, lam, h, eta)
        if not np.isfinite(r["ET"]):
            return 1e6 + 1e3 * r["rho"]
        return -r["J"]
    best = None
    starts = [np.zeros(nc), np.full(nc, 0.05), np.full(nc, 0.3)] if x0 is None else [np.asarray(x0) / scale]
    for st in starts:
        res = minimize(neg, st, method="L-BFGS-B", bounds=[(0, bm / scale) for bm in bmaxs])
        if best is None or res.fun < best.fun:
            best = res
    b = np.repeat(best.x[0], len(types)) * scale if shared else best.x * scale
    out = static_eval(types, probs, b, lam, h, eta); out["b"] = b
    return out

def _bmax(cls):
    if isinstance(cls, TaskType): return cls.bmax
    return min(ty.bmax for _, ty in cls)

# ---------------------------------------------------------------- Markov model with revisable budgets
def markov_build(types, pi, lam, h, B, N):
    K = len(types); nS = 1 + N * K
    n_idx = np.repeat(np.arange(1, N + 1), K); k_idx = np.tile(np.arange(K), N)
    x = 1 + (n_idx - 1) * K + k_idx
    b = B.reshape(-1)
    s = np.array([types[k].s(bb) for k, bb in zip(k_idx, b)])
    A = np.array([types[k].A(bb) for k, bb in zip(k_idx, b)])
    mu = 1.0 / s
    rows, cols, vals = [], [], []
    for j in range(K):
        rows.append(0); cols.append(1 + j); vals.append(lam * pi[j])
    up = n_idx < N
    rows += list(x[up]); cols += list(x[up] + K); vals += [lam] * int(up.sum())
    one = n_idx == 1
    rows += list(x[one]); cols += [0] * int(one.sum()); vals += list(mu[one])
    for j in range(K):
        m = ~one
        rows += list(x[m]); cols += list(1 + (n_idx[m] - 2) * K + j); vals += list(mu[m] * pi[j])
    Q = sparse.csr_matrix((vals, (rows, cols)), shape=(nS, nS))
    Q = Q - sparse.diags(np.asarray(Q.sum(axis=1)).ravel())
    cost = np.zeros(nS); cost[x] = h * n_idx - mu * A
    return Q.tocsc(), cost, n_idx, k_idx, x, mu, A

def markov_eval(types, pi, lam, h, B, N):
    Q, cost, n_idx, k_idx, x, mu, A = markov_build(types, pi, lam, h, B, N)
    nS = Q.shape[0]
    M = sparse.hstack([Q[:, 1:], -np.ones((nS, 1))]).tocsc()
    sol = spsolve(M, -cost)
    w = np.concatenate([[0.0], sol[:-1]]); g = sol[-1]
    QT = Q.T.tolil(); QT[0, :] = np.ones(nS)
    rhs = np.zeros(nS); rhs[0] = 1.0
    p = spsolve(QT.tocsc(), rhs); p = np.maximum(p, 0); p /= p.sum()
    EN = float(np.sum(p[x] * n_idx))
    thr = float(np.sum(p[x] * mu))
    EA = float(np.sum(p[x] * mu * A)) / thr
    blocked = float(p[x][n_idx == N].sum())
    ET = EN / thr
    return dict(w=w, g=g, p=p, EN=EN, EA=EA, ET=ET, J=EA - h * ET, thr=thr, p_block=blocked, tail_mass=blocked)

def markov_D(w, pi, N, K):
    W = w[1:].reshape(N, K)
    wbar = np.concatenate([[w[0]], W @ pi])     # wbar[m], m = 0..N
    D = W - wbar[:-1][:, None]                   # D[n-1,k] = w(n,k) - wbar(n-1)
    return D

def markov_policy_iteration(types, pi, lam, h, N=400, B0=None, tol=1e-9, maxit=100, verbose=False):
    K = len(types); pi = np.asarray(pi, float)
    B = np.zeros((N, K)) if B0 is None else B0.copy()
    hist = []
    for it in range(maxit):
        ev = markov_eval(types, pi, lam, h, B, N)
        D = markov_D(ev["w"], pi, N, K)
        Bn = np.column_stack([types[k].b_star(D[:, k]) for k in range(K)])
        hist.append(ev["g"])
        if verbose: print(it, ev["g"], np.abs(Bn - B).max())
        if np.abs(Bn - B).max() < tol * max(1.0, np.abs(B).max()):
            B = Bn; break
        B = Bn
    ev = markov_eval(types, pi, lam, h, B, N)
    ev["B"] = B; ev["D"] = markov_D(ev["w"], pi, N, K); ev["iters"] = it + 1; ev["g_hist"] = hist
    return ev

def markov_two_level(ty, lam, h, K, bH, bL):
    """closed form for a single type: budget bH while n <= K, bL while n > K."""
    rH, rL = lam * ty.s(bH), lam * ty.s(bL)
    if rL >= 1: return dict(J=-np.inf)
    n = np.arange(K + 1)
    geo = rH ** n
    norm = geo.sum() + rH ** K * rL / (1 - rL)
    p0 = 1.0 / norm
    EN = p0 * (np.sum(n * geo) + rH ** K * (K * rL / (1 - rL) + rL / (1 - rL) ** 2))
    PleK1 = p0 * geo[:K].sum()          # P(N <= K-1): fraction of requests completed at bH
    EA = ty.A(bH) * PleK1 + ty.A(bL) * (1 - PleK1)
    ET = EN / lam
    return dict(J=float(EA - h * ET), EA=float(EA), ET=float(ET), frac_high=float(PleK1))

# ---------------------------------------------------------------- non-preemptive SMDP (budget fixed at service start)
def k_pmf(lam, s, eta, tol=1e-13, Lcap=4000):
    mean = lam * s
    if eta == 0:
        dist = poisson(mean)
    else:
        r = 1.0 / eta; p = 1.0 / (1.0 + lam * s * eta); dist = nbinom(r, p)
    L = int(min(Lcap, dist.ppf(1 - tol) + 2))
    pm = dist.pmf(np.arange(L)); pm = pm / pm.sum()
    return pm

def make_class(mix, grid, lam, eta):
    """mix: list of (weight, TaskType). returns per-action arrays for the SMDP."""
    r = np.array([sum(w * ty.A(b) for w, ty in mix) for b in grid])
    m1 = np.array([sum(w * ty.s(b) for w, ty in mix) for b in grid])
    m2 = np.array([sum(w * (1 + eta) * ty.s(b) ** 2 for w, ty in mix) for b in grid])
    pmfs = []
    for b in grid:
        parts = [(w, k_pmf(lam, ty.s(b), eta)) for w, ty in mix]
        L = max(len(p) for _, p in parts)
        pm = np.zeros(L)
        for w, p in parts: pm[:len(p)] += w * p
        pmfs.append(pm)
    return dict(grid=np.asarray(grid, float), r=r, m1=m1, m2=m2, pmfs=pmfs, mix=mix)

def _pbar(pm, N):
    """Pbar[n-1, m-1] = P(clamp(n-1+K) = m) for n,m = 1..N, clamp(x)=min(max(x,1),N)."""
    P = np.zeros((N, N))
    L = len(pm)
    cum = np.cumsum(pm)
    for n in range(1, N + 1):
        # m = n-1+j for j = 0..L-1, clamp to [1, N]
        lo = n - 1
        js = np.arange(L)
        m = np.clip(lo + js, 1, N)
        np.add.at(P[n - 1], m - 1, pm)
    return P

def smdp_eval(classes, nxt, lam, h, act, N):
    """act[c][n-1] = action index for class c in state n. Returns relative values and metrics."""
    C = len(classes); nS = N * C
    P = np.zeros((nS, nS)); cost = np.zeros(nS); tau = np.zeros(nS); rew = np.zeros(nS); H = np.zeros(nS)
    cache = {}
    nn = np.arange(1, N + 1)
    for c, cl in enumerate(classes):
        a = act[c]
        for n in range(1, N + 1):
            i = a[n - 1]
            key = (c, i)
            if key not in cache:
                cache[key] = _pbar(cl["pmfs"][i], N)
            row = cache[key][n - 1]
            x = c * N + (n - 1)
            for c2 in range(C):
                P[x, c2 * N:(c2 + 1) * N] += row * nxt[c2]
            Hx = h * (n * cl["m1"][i] + lam * cl["m2"][i] / 2)
            tx = cl["m1"][i] + (cl["pmfs"][i][0] / lam if n == 1 else 0.0)
            cost[x] = Hx - cl["r"][i]; tau[x] = tx; rew[x] = cl["r"][i]; H[x] = n * cl["m1"][i] + lam * cl["m2"][i] / 2
    # solve w = cost - g*tau + P w, w[0] = 0
    M = np.eye(nS) - P
    M[:, 0] = tau            # column of w[0] replaced by g coefficient
    sol = np.linalg.solve(M, cost)
    g = sol[0]; w = sol.copy(); w[0] = 0.0
    # embedded stationary distribution
    Mt = (np.eye(nS) - P).T; Mt[0, :] = 1.0
    rhs = np.zeros(nS); rhs[0] = 1.0
    nu = np.linalg.solve(Mt, rhs); nu = np.maximum(nu, 0); nu /= nu.sum()
    EA = float(nu @ rew); cyc = float(nu @ tau); EN = float(nu @ H) / cyc; ET = EN / lam
    state_n = np.tile(nn, C)
    tail = float(nu[state_n >= N - 5].sum())
    return dict(g=g, w=w, nu=nu, EA=EA, ET=ET, J=EA - h * ET, EN=EN, cycle=cyc, tail_mass=tail)

def smdp_improve(classes, nxt, lam, h, w, g, N):
    C = len(classes)
    W = w.reshape(C, N)
    wbar = nxt @ W                                  # wbar[m-1], m = 1..N
    act = []
    Qmin = []
    for c, cl in enumerate(classes):
        G = len(cl["grid"])
        Qv = np.empty((G, N))
        for i in range(G):
            pm = cl["pmfs"][i]; L = len(pm)
            arr = wbar[np.clip(np.arange(N - 1 + L), 1, N) - 1]   # arr[m'] = wbar(clamp(m'))
            En = np.correlate(arr, pm, mode="valid")[:N]
            nn = np.arange(1, N + 1)
            tau = cl["m1"][i] + np.where(nn == 1, pm[0] / lam, 0.0)
            Qv[i] = h * (nn * cl["m1"][i] + lam * cl["m2"][i] / 2) - cl["r"][i] - g * tau + En
        act.append(np.argmin(Qv, axis=0)); Qmin.append(Qv)
    return act, Qmin

def smdp_policy_iteration(classes, nxt, lam, h, N=300, act0=None, maxit=60, verbose=False):
    C = len(classes); nxt = np.asarray(nxt, float)
    act = [np.zeros(N, int) for _ in range(C)] if act0 is None else [a.copy() for a in act0]
    for it in range(maxit):
        ev = smdp_eval(classes, nxt, lam, h, act, N)
        new, Qv = smdp_improve(classes, nxt, lam, h, ev["w"], ev["g"], N)
        # keep current action on ties
        changed = 0
        for c in range(C):
            cur = Qv[c][act[c], np.arange(N)]
            best = Qv[c][new[c], np.arange(N)]
            keep = cur <= best + 1e-12 * (1 + np.abs(best))
            new[c] = np.where(keep, act[c], new[c])
            changed += int((new[c] != act[c]).sum())
        if verbose: print(it, ev["g"], changed)
        act = new
        if changed == 0: break
    ev = smdp_eval(classes, nxt, lam, h, act, N)
    ev["act"] = act; ev["iters"] = it + 1
    ev["B"] = np.column_stack([classes[c]["grid"][act[c]] for c in range(C)])
    return ev

def smdp_const(classes, nxt, lam, h, budgets, N=300):
    """evaluate a static (state-independent) policy inside the SMDP machinery (nearest grid point)."""
    act = []
    for cl, b in zip(classes, budgets):
        i = int(np.argmin(np.abs(cl["grid"] - b)))
        act.append(np.full(N, i))
    return smdp_eval(classes, nxt, lam, h, act, N)

def smdp_from_budgets(classes, nxt, lam, h, Bfun, N=300):
    act = []
    for c, cl in enumerate(classes):
        b = np.array([Bfun(n, c) for n in range(1, N + 1)])
        act.append(np.argmin(np.abs(cl["grid"][None, :] - b[:, None]), axis=1))
    return smdp_eval(classes, nxt, lam, h, act, N)

def is_convex(v, tol=1e-9):
    d2 = np.diff(v, 2)
    return bool(np.all(d2 >= -tol * (1 + np.abs(v[2:]).max())))

# ---------------------------------------------------------------- simulation (FIFO, non-preemptive)
def simulate(arrivals, cls_seq, policy, classes_types, h, svc_factor=None, warm=0.1):
    """arrivals: sorted arrival times; cls_seq: class of each job (index into policy columns);
    policy(n, c) -> budget; classes_types[c] -> list of (weight, TaskType) giving the true type mix
    for the class; the true type is drawn per job from that mix (pre-drawn in cls_seq as (c, k))."""
    n_jobs = len(arrivals)
    T = np.empty(n_jobs); Acc = np.empty(n_jobs); Bs = np.empty(n_jobs); Ns = np.empty(n_jobs, int)
    dep = 0.0; ptr = 0
    for i in range(n_jobs):
        start = max(arrivals[i], dep)
        while ptr < n_jobs and arrivals[ptr] <= start:
            ptr += 1
        n = ptr - i                      # jobs in system at service start, incl. job i
        c, k = cls_seq[i]
        b = policy(n, c)
        ty = classes_types[k]
        s = ty.s(b) * (1.0 if svc_factor is None else svc_factor[i])
        dep = start + s
        T[i] = dep - arrivals[i]; Acc[i] = ty.A(b); Bs[i] = b; Ns[i] = n
    m = int(warm * n_jobs)
    T, Acc = T[m:], Acc[m:]
    return dict(EA=float(Acc.mean()), ET=float(T.mean()), J=float(Acc.mean() - h * T.mean()),
                P95=float(np.quantile(T, 0.95)), P99=float(np.quantile(T, 0.99)),
                meanB=float(Bs[m:].mean()), meanN=float(Ns[m:].mean()), T=T)

# ---------------------------------------------------------------- two-level rules, cut-offs, and batching
def first_zero(B, tol=1e-9):
    """smallest n (1-based) with B[n-1] <= tol, or None if the budget never reaches zero on the grid."""
    B = np.asarray(B, float)
    z = np.where(B <= tol)[0]
    return int(z[0]) + 1 if z.size else None

def typed_cutoff(ty, h):
    """L_k / h with L_k = theta1 gamma / c, the supremum of (A(b)-A(0))/(s(b)-t) for family (1).
    In both regimes no type-k request reasons once n >= L_k / h (Propositions 3 and 5)."""
    return ty.theta1 * ty.gamma / (ty.c * h)

def _service_moments(s, eta, lam):
    """mean, second moment, P(no arrival), E[K], E[K^2] for S = s*xi, xi ~ Gamma with mean 1 and SCV eta."""
    m2 = (1 + eta) * s ** 2
    p0 = np.exp(-lam * s) if eta == 0 else (1 + lam * s * eta) ** (-1.0 / eta)
    EK = lam * s; EK2 = lam * s + lam ** 2 * m2
    return m2, p0, EK, EK2

def committed_alone(ty, lam, h, bH, bL, eta=0.0):
    """closed form (Proposition 4(b)) for the committed rule: budget bH for a request that starts
    service alone (n = 1), bL otherwise; service S = s(b) xi with E xi = 1, SCV eta."""
    sH, sL = float(ty.s(bH)), float(ty.s(bL))
    rH, rL = lam * sH, lam * sL
    if rL >= 1: return dict(J=-np.inf)
    m2H, pH, EKH, EK2H = _service_moments(sH, eta, lam)
    m2L, pL, EKL, EK2L = _service_moments(sL, eta, lam)
    nu1 = (1 - rL) / (rH - rL + pH)                        # fraction of service starts alone
    S2 = (nu1 * (EK2H + pH - 1) + (1 - nu1) * (EK2L - 2 * rL + 1)) / (2 * (1 - rL))   # sum_{n>=2} n nu_n
    EA = nu1 * float(ty.A(bH)) + (1 - nu1) * float(ty.A(bL))
    ET = nu1 * (sH + lam * m2H / 2) + sL * S2 + (1 - nu1) * lam * m2L / 2
    return dict(J=EA - h * ET, EA=EA, ET=ET, frac_alone=nu1)

def markov_batch(ty, lam, h, slots, kappa, N=300, B0=None, tol=1e-9, maxit=100):
    """single-type regime R with up to `slots` requests decoded together; with m = min(n, slots)
    active, each completes at rate 1/(s(b) (1 + kappa (m-1))), all under the current budget b(n)."""
    n = np.arange(1, N + 1); m = np.minimum(n, slots); sig = m / (1 + kappa * (m - 1))
    def ev_policy(B):
        mu = sig / ty.s(B); A = ty.A(B)
        # birth-death on 0..N: solve relative values with w(0)=0 and stationary distribution
        rows, cols, vals = [0], [1], [lam]
        for i in range(1, N + 1):
            if i < N: rows.append(i); cols.append(i + 1); vals.append(lam)
            rows.append(i); cols.append(i - 1); vals.append(mu[i - 1])
        Q = sparse.csr_matrix((vals, (rows, cols)), shape=(N + 1, N + 1))
        Q = (Q - sparse.diags(np.asarray(Q.sum(axis=1)).ravel())).tocsc()
        cost = np.concatenate([[0.0], h * n - mu * A])
        M = sparse.hstack([Q[:, 1:], -np.ones((N + 1, 1))]).tocsc()
        sol = spsolve(M, -cost); w = np.concatenate([[0.0], sol[:-1]]); g = sol[-1]
        # stationary distribution by detailed balance (log scale)
        lp = np.concatenate([[0.0], np.cumsum(np.log(lam) - np.log(mu))]); p = np.exp(lp - lp.max()); p /= p.sum()
        EN = float(p[1:] @ n); thr = float(p[1:] @ mu); EA = float(p[1:] @ (mu * A)) / thr
        return dict(w=w, g=g, J=EA - h * EN / thr, EA=EA, ET=EN / thr, p_block=float(p[-1]))
    B = np.zeros(N) if B0 is None else np.array(B0, float)
    for it in range(maxit):
        e = ev_policy(B); D = np.diff(e["w"])      # D(n) = w(n) - w(n-1)
        Bn = ty.b_star(D)
        if np.abs(Bn - B).max() < tol * max(1.0, np.abs(B).max()): B = Bn; break
        B = Bn
    e = ev_policy(B); e.update(B=B, iters=it + 1)
    # best static budget: search only the stable region lam * s(b) < (max service capacity), grid then refine
    ub = max(0.0, min(3000.0, (0.98 * sig[-1] / lam - ty.t) / ty.c))
    grid = np.linspace(0.0, ub, 301)
    vals = [ev_policy(np.full(N, b))["J"] for b in grid]
    i = int(np.argmax(vals)); lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    best = minimize_scalar(lambda b: -ev_policy(np.full(N, b))["J"], bounds=(lo, hi), method="bounded", options=dict(xatol=1e-3))
    bs = float(best.x) if -best.fun >= vals[i] else float(grid[i])
    st = ev_policy(np.full(N, bs)); st["b"] = bs
    return e, st
