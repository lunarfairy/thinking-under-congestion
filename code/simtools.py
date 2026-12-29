"""
simtools.py -- trace-driven simulation helpers.

* csim / static_path: ctypes wrappers around sim.c.
* make_arrivals: Poisson arrivals or a recorded Azure trace, rescaled to the target rate and
  replayed cyclically from a random offset (optionally restricted to one contiguous block).
* best_static: the best static budget vector for a trace, optimized on TUNING paths that are
  separate from the evaluation paths.  For fixed paths the sample objective EA - h ET is concave
  in the continuous budgets (departures are maxima of affine functions of the budgets and the
  accuracy curves are concave), so L-BFGS-B from several starts finds the continuous optimum;
  nearby integer vectors are then checked by coordinate search.
"""
import os, subprocess, ctypes
import numpy as np
from scipy.optimize import minimize

_lib = None


def load(build_dir, src):
    global _lib
    so = os.path.join(build_dir, "libsim.so")
    subprocess.run([os.environ.get("CC", "gcc"), "-O3", "-shared", "-fPIC", "-o", so, src, "-lm"], check=True)
    lib = ctypes.CDLL(so)
    dp = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    ip = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    lib.simulate.argtypes = [ctypes.c_int, dp, ip, dp, ctypes.c_int, ctypes.c_int, dp, ctypes.c_int, dp, ctypes.c_double] + [dp] * 5 + [dp, dp, dp, dp, ip]
    lib.static_path.argtypes = [ctypes.c_int, ctypes.c_int, dp, ip, dp, ctypes.c_int, dp] + [dp] * 5 + [dp]
    _lib = lib
    return lib


def pars(types):
    return [np.array([getattr(t, a) for t in types], float) for a in ("theta0", "theta1", "gamma", "t", "c")]


def csim(arr, typ, xi, types, Btab, h, Rtab=None, phi=1.0, warm=0.1, keep_T=False):
    n = len(arr); K = len(types); N = Btab.shape[0]
    T = np.empty(n); A = np.empty(n); Bu = np.empty(n); Bs = np.empty(n); Ns = np.empty(n, np.int32)
    R = np.ascontiguousarray(Btab if Rtab is None else Rtab, dtype=np.float64)
    _lib.simulate(n, np.ascontiguousarray(arr, np.float64), np.ascontiguousarray(typ, np.int32), np.ascontiguousarray(xi, np.float64),
                  K, N, np.ascontiguousarray(Btab, np.float64), int(Rtab is not None), R, float(phi), *pars(types), T, A, Bu, Bs, Ns)
    m = int(warm * n)
    T, A, Bu, Bs = T[m:], A[m:], Bu[m:], Bs[m:]
    out = dict(EA=float(A.mean()), ET=float(T.mean()), J=float(A.mean() - h * T.mean()), P95=float(np.quantile(T, 0.95)),
               trunc=float((Bu < Bs - 1e-9).mean()), meanB=float(Bu.mean()))
    if keep_T:
        out["T"] = T
    return out


def static_path(arr, typ, xi, types, b, warm=0.1):
    K = len(types); out = np.empty(2 + 2 * K)
    _lib.static_path(len(arr), int(warm * len(arr)), np.ascontiguousarray(arr, np.float64), np.ascontiguousarray(typ, np.int32),
                     np.ascontiguousarray(xi, np.float64), K, np.ascontiguousarray(b, np.float64), *pars(types), out)
    return out[0], out[1], out[2:2 + K], out[2 + K:]


def make_arrivals(ia_trace, lam, n, rng):
    """ia_trace None -> Poisson; else recorded interarrival times, rescaled to mean 1/lam, cyclic from a random offset."""
    if ia_trace is None:
        return np.cumsum(rng.exponential(1 / lam, n))
    ia = ia_trace / ia_trace.mean() / lam
    return np.cumsum(np.tile(np.roll(ia, -rng.integers(len(ia))), int(np.ceil(n / len(ia))) + 1)[:n])


def make_xi(eta, n, rng):
    return np.ones(n) if eta == 0 else rng.gamma(1 / eta, eta, n)


def paths(ia_trace, lam, pi, eta, n, seeds):
    out = []
    for s in seeds:
        rng = np.random.default_rng(s)
        arr = make_arrivals(ia_trace, lam, n, rng)
        typ = rng.choice(len(pi), n, p=pi).astype(np.int32)
        xi = make_xi(eta, n, rng)
        out.append((arr, typ, xi))
    return out


def path_objective(P, types, h, b):
    vals, grads = [], []
    for arr, typ, xi in P:
        EA, ET, gT, gA = static_path(arr, typ, xi, types, b)
        vals.append(EA - h * ET); grads.append(gA - h * gT)
    return float(np.mean(vals)), np.mean(grads, axis=0)


def best_static(P, types, h, starts, bmax=None, integer=True):
    """maximize the mean pathwise objective over static budget vectors (one per type)."""
    K = len(types)
    bmax = np.array([t.bmax for t in types]) if bmax is None else np.asarray(bmax, float)
    scale = 100.0
    def f(x):
        v, g = path_objective(P, types, h, np.clip(x * scale, 0, bmax))
        return -v, -g * scale
    best = None
    for st in starts:
        x0 = np.clip(np.asarray(st, float), 0, bmax) / scale
        r = minimize(f, x0, jac=True, method="L-BFGS-B", bounds=[(0, bm / scale) for bm in bmax],
                     options=dict(maxiter=500, ftol=1e-13, gtol=1e-10))
        if best is None or r.fun < best.fun:
            best = r
    b = np.clip(best.x * scale, 0, bmax)
    J = -best.fun
    if integer:
        b = np.round(b)
        J = path_objective(P, types, h, b)[0]
        improved = True
        while improved:
            improved = False
            for k in range(K):
                for d in (-2, -1, 1, 2):
                    bb = b.copy(); bb[k] = min(max(bb[k] + d, 0), bmax[k])
                    v = path_objective(P, types, h, bb)[0]
                    if v > J + 1e-12:
                        b, J, improved = bb, v, True
    return b, J
