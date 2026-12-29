"""
run_all.py -- reproduces every number, table and figure in the manuscript
"Thinking Under Congestion: Queue-Length-Dependent Reasoning Budgets for LLM Services".

Usage (from the repository root):
    python code/run_all.py              # full run, about 25 minutes on one CPU core
    python code/run_all.py --quick      # smoke test: fewer simulation replications (about 12 minutes)
    python code/run_all.py --resume     # reuse finished sections saved in output/build

Outputs are written to output/{numerics,tables,figures}.
Requires Python >= 3.10 with numpy, scipy, pandas, matplotlib, and a C compiler (gcc or clang).
"""
import os, sys, time, argparse, pickle
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import thinking_congestion as tc
import progress as pa
import simtools as st

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
ap.add_argument("--resume", action="store_true")
ap.add_argument("--out", default=os.path.join(ROOT, "output"))
args = ap.parse_args()
OUT = args.out
for sub in ["numerics", "tables", "figures", "build"]:
    os.makedirs(os.path.join(OUT, sub), exist_ok=True)
P = lambda *a: os.path.join(OUT, *a)
T0 = time.time()
def log(msg): print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)
def section(name, fn):
    f = P("build", f"{name}.pkl")
    if args.resume and os.path.exists(f):
        log(f"{name}: reused"); return pickle.load(open(f, "rb"))
    log(f"{name}: start"); r = fn(); pickle.dump(r, open(f, "wb")); log(f"{name}: done"); return r

H = 1 / 30                      # base-case delay cost (accuracy units per second)
TY = {t.name: t for t in tc.ob_types()}
g8, bbh = TY["GSM8K"], TY["BBH"]
types6 = tc.ob_types(); pi6 = np.full(6, 1 / 6); names6 = [t.name for t in types6]
LAMS = [0.05, 0.1, 0.15, 0.2, 0.3, 0.5]
N_C, N_R, N_P = 250, 400, 50
G6 = np.unique(np.concatenate([np.arange(0, 200, 1.0), np.geomspace(200, tc.BMAX, 500)]))
NJ = 50_000 if args.quick else 200_000
REPS = 5 if args.quick else 20
TUNE = 2 if args.quick else 5
tcrit = lambda n: stats.t.ppf(0.975, n - 1)

# ============================================================ helpers
def solve_C(mixes, nxt, lam, h, eta, grid=None, N=N_C):
    classes = [tc.make_class(m, (m[0][1].grid() if grid is None else grid), lam, eta) for m in mixes]
    return classes, tc.smdp_policy_iteration(classes, nxt, lam, h, N=N)
def eval_budget_policy(mix_list, nxt, lam, h, eta, Bmat, N=N_C):
    classes, act = [], []
    for c, mix in enumerate(mix_list):
        u, inv = np.unique(np.round(Bmat[:, c], 6), return_inverse=True)
        classes.append(tc.make_class(mix, u, lam, eta)); act.append(inv.astype(int))
    return tc.smdp_eval(classes, nxt, lam, h, act, N)
def two_level_B(N, K, bH, bL):
    return np.where(np.arange(1, N + 1) <= K, bH, bL)[:, None]
def best_alone_C(ty, lam, h, eta=0.0):
    """best committed alone rule via the closed form of Proposition 4(b)."""
    neg = lambda x: (-tc.committed_alone(ty, lam, h, max(x[0], 0), max(x[1], 0), eta)["J"]
                     if lam * ty.s(max(x[1], 0)) < 1 else 1e3)
    r = min([minimize(neg, x0, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-12, maxiter=5000))
             for x0 in ((300, 50), (150, 0), (400, 100), (200, 30))], key=lambda z: z.fun)
    bH, bL = max(r.x[0], 0), max(r.x[1], 0)
    return dict(bH=bH, bL=bL, **tc.committed_alone(ty, lam, h, bH, bL, eta))
def best_two_level_C_general(ty, lam, h, eta=0.0, Kmax=4, N=N_C):
    """search over the switching level m by exact SMDP evaluation (checks that m = 1 is best)."""
    best = None
    for K in range(1, Kmax + 1):
        def neg(x):
            bH, bL = max(x[0], 0.0), max(x[1], 0.0)
            if lam * ty.s(bL) >= 0.98: return 1e3
            return -eval_budget_policy([[(1.0, ty)]], [1.0], lam, h, eta, two_level_B(N, K, bH, bL), N)["J"]
        rr = min([minimize(neg, x0, method="Nelder-Mead", options=dict(xatol=0.5, fatol=1e-8, maxiter=300))
                  for x0 in ((300, 50), (150, 0))], key=lambda z: z.fun)
        if best is None or -rr.fun > best["J"]:
            best = dict(K=K, bH=max(rr.x[0], 0), bL=max(rr.x[1], 0), J=-rr.fun)
    return best
def best_proportional_C(ty, lam, h, eta=0.0, N=N_C):
    best = None
    for L in [1, 2, 3, 4, 6, 8, 12]:
        def neg(x):
            B = (max(float(x), 0.0) * np.minimum(1.0, L / np.arange(1, N + 1)))[:, None]
            if lam * ty.s(B[-1, 0]) >= 0.98: return 1e3
            return -eval_budget_policy([[(1.0, ty)]], [1.0], lam, h, eta, B, N)["J"]
        rr = minimize_scalar(neg, bounds=(0, 1500), method="bounded", options=dict(xatol=0.5))
        if best is None or -rr.fun > best["J"]:
            best = dict(L=L, b0=float(rr.x), J=-rr.fun)
    return best
def best_two_level_markov(ty, lam, h, Kmax=8):
    best = None
    for K in range(1, Kmax + 1):
        def neg(x):
            rr = tc.markov_two_level(ty, lam, h, K, max(x[0], 0), max(x[1], 0))
            return -rr["J"] if np.isfinite(rr["J"]) else 1e3
        rr = min([minimize(neg, [a, b], method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-10, maxiter=4000))
                  for a in [100, 300, 500] for b in [0, 20]], key=lambda z: z.fun)
        out = tc.markov_two_level(ty, lam, h, K, max(rr.x[0], 0), max(rr.x[1], 0))
        if best is None or out["J"] > best["J"]:
            best = dict(K=K, bH=max(rr.x[0], 0), bL=max(rr.x[1], 0), **out)
    return best

# ============================================================ 1. validation
def sec_validation():
    maxerr = 0.0
    for ty in types6:
        bg = np.linspace(0, ty.bmax, 400001)
        for D in np.linspace(-ty.theta0 - ty.theta1 + 1e-3, 3.0, 60):
            f = (ty.A(bg) + D) / ty.s(bg)
            bc = ty.b_star(D)[0]
            maxerr = max(maxerr, (f.max() - (ty.A(bc) + D) / ty.s(bc)) / max(abs(f.max()), 1e-12))
    r = tc.static_opt(types6, pi6, 0.1, H, eta=0.0)
    # closed form of the committed alone rule versus exact SMDP evaluation
    cf_err = 0.0
    for eta in [0.0, 0.5, 1.0]:
        for lam in [0.1, 0.3, 0.5]:
            for bH, bL in [(200, 50), (150, 20), (300, 80)]:
                if lam * g8.s(bL) >= 1: continue
                a = tc.committed_alone(g8, lam, H, bH, bL, eta)["J"]
                b = eval_budget_policy([[(1.0, g8)]], [1.0], lam, H, eta, two_level_B(N_C, 1, bH, bL))["J"]
                cf_err = max(cf_err, abs(a - b))
    return dict(index_max_rel_shortfall=maxerr, committed_alone_closed_form_max_abs_err=cf_err,
                **{f"ob_static_b_{n}": b for n, b in zip(names6, r["b"])})
V = section("01_validation", sec_validation)
pd.Series(V).to_csv(P("numerics", "validation.csv"))

# ============================================================ 2-3. one type (GSM8K): regimes R and C
def sec_gsm8k():
    out = {}
    for lam in LAMS:
        d = {}
        d["R"] = tc.markov_policy_iteration([g8], [1.0], lam, H, N=N_R)
        d["R_static"] = tc.static_opt([g8], [1.0], lam, H, eta=1.0)
        d["R_tl"] = best_two_level_markov(g8, lam, H)
        for eta in [0.0, 1.0]:
            _, ev = solve_C([[(1.0, g8)]], [1.0], lam, H, eta)
            d[("C", eta)] = ev
            d[("C_static", eta)] = tc.static_opt([g8], [1.0], lam, H, eta=eta)
        d["alone"] = best_alone_C(g8, lam, H, 0.0)
        d["tl_general"] = best_two_level_C_general(g8, lam, H, 0.0)
        d["prop"] = best_proportional_C(g8, lam, H, 0.0)
        d["Rtable_in_C"] = eval_budget_policy([[(1.0, g8)]], [1.0], lam, H, 0.0, d["R"]["B"][:N_C])
        d["eq13_in_C"] = tc.committed_alone(g8, lam, H, d["R_tl"]["bH"], d["R_tl"]["bL"], 0.0) if d["R_tl"]["K"] == 1 else None
        d["nothink"] = eval_budget_policy([[(1.0, g8)]], [1.0], lam, H, 0.0, np.zeros((N_C, 1)))
        out[lam] = d
        log(f"   GSM8K lam={lam}: static {d[('C_static', 0.0)]['J']:.4f} dynamic {d[('C', 0.0)]['J']:.4f} alone {d['alone']['J']:.4f}")
    return out
GS = section("02_gsm8k", sec_gsm8k)
rows = []
for lam in LAMS:
    d = GS[lam]; B = d[("C", 0.0)]["B"][:, 0]; BR = d["R"]["B"][:, 0]
    rows.append(dict(lam=lam, b_static=d[("C_static", 0.0)]["b"][0], J_static=d[("C_static", 0.0)]["J"], EA_static=d[("C_static", 0.0)]["EA"],
                     ET_static=d[("C_static", 0.0)]["ET"], rho_static=d[("C_static", 0.0)]["rho"],
                     J_dyn=d[("C", 0.0)]["J"], EA_dyn=d[("C", 0.0)]["EA"], ET_dyn=d[("C", 0.0)]["ET"], b1=B[0], b2=B[1], b3=B[2], b4=B[3],
                     cutoff=tc.first_zero(B), J_alone=d["alone"]["J"], bH_alone=d["alone"]["bH"], bL_alone=d["alone"]["bL"],
                     frac_alone=d["alone"]["frac_alone"], K_tl_general=d["tl_general"]["K"], J_tl_general=d["tl_general"]["J"],
                     J_prop=d["prop"]["J"], L_prop=d["prop"]["L"], b0_prop=d["prop"]["b0"], J_Rtable_in_C=d["Rtable_in_C"]["J"],
                     J_eq13_in_C=(d["eq13_in_C"]["J"] if d["eq13_in_C"] else np.nan), J_nothink=d["nothink"]["J"],
                     J_static_exp=d[("C_static", 1.0)]["J"], J_dyn_exp=d[("C", 1.0)]["J"], b1_exp=d[("C", 1.0)]["B"][0, 0],
                     cutoff_exp=tc.first_zero(d[("C", 1.0)]["B"][:, 0]),
                     EA_static_exp=d[("C_static", 1.0)]["EA"], EA_dyn_exp=d[("C", 1.0)]["EA"],
                     ET_static_exp=d[("C_static", 1.0)]["ET"], ET_dyn_exp=d[("C", 1.0)]["ET"],
                     J_R_dyn=d["R"]["J"], J_R_static=d["R_static"]["J"], b_R_static=d["R_static"]["b"][0], b1_R=BR[0], cutoff_R=tc.first_zero(BR),
                     J_R_twolevel=d["R_tl"]["J"], K_R_tl=d["R_tl"]["K"], bH_R_tl=d["R_tl"]["bH"], bL_R_tl=d["R_tl"]["bL"],
                     EA_R_dyn=d["R"]["EA"], ET_R_dyn=d["R"]["ET"]))
gsm = pd.DataFrame(rows); gsm.to_csv(P("numerics", "gsm8k_single_type.csv"), index=False)
pol = {"n": list(range(1, 13))}
for lam in [0.05, 0.1, 0.2, 0.3, 0.5]:
    pol[f"C_lam{lam}"] = list(GS[lam][("C", 0.0)]["B"][:12, 0]); pol[f"R_lam{lam}"] = list(GS[lam]["R"]["B"][:12, 0])
    pol[f"static_C_lam{lam}"] = [GS[lam][("C_static", 0.0)]["b"][0]] * 12; pol[f"static_R_lam{lam}"] = [GS[lam]["R_static"]["b"][0]] * 12
pd.DataFrame(pol).to_csv(P("numerics", "gsm8k_policies.csv"), index=False)

# ============================================================ 4. frontier and BBH
def sec_frontier():
    front = []
    for lam in [0.15, 0.3]:
        for b in np.linspace(0, 700, 141):
            r = tc.static_eval([g8], [1.0], [b], lam, H, eta=0.0)
            if np.isfinite(r["ET"]): front.append(dict(lam=lam, policy="static", param=b, EA=r["EA"], ET=r["ET"]))
        for hh in np.geomspace(1 / 1000, 1 / 3, 22):
            _, ev = solve_C([[(1.0, g8)]], [1.0], lam, hh, 0.0)
            front.append(dict(lam=lam, policy="dynamic", param=hh, EA=ev["EA"], ET=ev["ET"], _ev=ev))
    bb = {}
    for lam in [0.05, 0.1, 0.2, 0.3, 0.5]:
        _, evC = solve_C([[(1.0, bbh)]], [1.0], lam, H, 0.0)
        _, evCe = solve_C([[(1.0, bbh)]], [1.0], lam, H, 1.0)
        bb[lam] = dict(stC=tc.static_opt([bbh], [1.0], lam, H, eta=0.0), evC=evC, evCe=evCe,
                       stR=tc.static_opt([bbh], [1.0], lam, H, eta=1.0), evR=tc.markov_policy_iteration([bbh], [1.0], lam, H, N=N_R))
    return dict(front=front, bbh=bb)
FB = section("03_frontier_bbh", sec_frontier)
front = pd.DataFrame([{k: v for k, v in r.items() if k != "_ev"} for r in FB["front"]]); front.to_csv(P("numerics", "gsm8k_frontier.csv"), index=False)
fr_rows = []
for lam in [0.15, 0.3]:
    s = front[(front.lam == lam) & (front.policy == "static")].sort_values("ET"); d = GS[lam][("C", 0.0)]
    EA_s = np.interp(d["ET"], s.ET.values, s.EA.values); s2 = s.sort_values("EA"); ET_s = np.interp(d["EA"], s2.EA.values, s2.ET.values)
    dd = front[(front.lam == lam) & (front.policy == "dynamic")]; dd = dd[(dd.ET >= s.ET.min()) & (dd.ET <= s.ET.max())]
    fr_rows.append(dict(lam=lam, gain_equal_delay_pp=100 * (d["EA"] - EA_s), delay_saving_s=ET_s - d["ET"], delay_saving_pct_of_static=100 * (ET_s - d["ET"]) / ET_s,
                        extra_delay_pct_of_dynamic=100 * (ET_s - d["ET"]) / d["ET"],
                        max_gain_equal_delay_pp=100 * (dd.EA.values - np.interp(dd.ET.values, s.ET.values, s.EA.values)).max(),
                        max_static_budget_plotted=float(s.param.max())))
pd.DataFrame(fr_rows).to_csv(P("numerics", "gsm8k_frontier_summary.csv"), index=False)
rows = []
for lam, d in FB["bbh"].items():
    rows.append(dict(lam=lam, b_static=d["stC"]["b"][0], J_static_C=d["stC"]["J"], J_dyn_C=d["evC"]["J"], b1_C=d["evC"]["B"][0, 0],
                     cutoff_C=tc.first_zero(d["evC"]["B"][:, 0]), J_dyn_C_exp=d["evCe"]["J"], J_static_R=d["stR"]["J"], J_dyn_R=d["evR"]["J"],
                     b1_R=d["evR"]["B"][0, 0], cutoff_R=tc.first_zero(d["evR"]["B"][:, 0])))
pd.DataFrame(rows).to_csv(P("numerics", "bbh_single_type.csv"), index=False)

# ============================================================ 5. six task types
def mixes_for(q):
    if q is None: return [[(1.0, ty)] for ty in types6]
    off = (1 - q) / 5
    return [[(q if j == l else off, types6[j]) for j in range(6)] for l in range(6)]
def run_types(lam, h, eta=0.0, q=None):
    mixes = mixes_for(q); blind = [[(1 / 6, ty) for ty in types6]]
    out = dict(static_aware=tc.static_opt(mixes, pi6, lam, h, eta=eta), static_blind=tc.static_opt(blind, [1.0], lam, h, eta=eta))
    out["dyn_aware"] = tc.smdp_policy_iteration([tc.make_class(m, G6, lam, eta) for m in mixes], pi6, lam, h, N=N_C)
    out["dyn_blind"] = tc.smdp_policy_iteration([tc.make_class(blind[0], G6, lam, eta)], [1.0], lam, h, N=N_C)
    return out
def sec_types():
    runs = {}
    for hh, lams in [(1 / 30, [0.25, 0.5, 1.0, 1.5]), (1 / 300, [0.02, 0.05, 0.1])]:
        for lam in lams:
            runs[(hh, lam, None)] = run_types(lam, hh); log(f"   six types h={hh:.4g} lam={lam}")
    for q in [1 / 6, 0.3, 0.5, 0.7, 0.85]:
        runs[(H, 1.0, q)] = run_types(1.0, H, q=q); log(f"   noisy q={q:.3f}")
    R6 = {cfg: tc.markov_policy_iteration(types6, pi6, cfg[1], cfg[0], N=300) for cfg in [(1 / 30, 1.0), (1 / 300, 0.05)]}
    return dict(runs=runs, R6=R6)
TYP = section("04_types", sec_types)
rows = []
for (hh, lam, q), r in TYP["runs"].items():
    if q is not None: continue
    row = dict(h=hh, lam=lam, rho_static_aware=r["static_aware"]["rho"])
    for key in ["static_blind", "static_aware", "dyn_blind", "dyn_aware"]:
        row[f"J_{key}"] = r[key]["J"]; row[f"EA_{key}"] = r[key]["EA"]; row[f"ET_{key}"] = r[key]["ET"]
    rows.append(row)
pd.DataFrame(rows).to_csv(P("numerics", "six_types_2x2.csv"), index=False)
Bp = TYP["runs"][(H, 1.0, None)]["dyn_aware"]["B"]
pd.DataFrame(Bp[:12], columns=names6).assign(n=np.arange(1, 13)).to_csv(P("numerics", "six_types_policy_lam1.csv"), index=False)
pd.DataFrame([dict(type=nm, first_zero_committed=tc.first_zero(Bp[:, k]), typed_bound=tc.typed_cutoff(t, H),
                   first_zero_revisable=tc.first_zero(TYP["R6"][(1 / 30, 1.0)]["B"][:, k])) for k, (nm, t) in enumerate(zip(names6, types6))]
             ).to_csv(P("numerics", "six_types_cutoffs_lam1.csv"), index=False)
rows = []
for q in [1 / 6, 0.3, 0.5, 0.7, 0.85, 1.0]:
    r = TYP["runs"][(H, 1.0, None if q == 1.0 else q)]
    rows.append(dict(q=q, J_static=r["static_aware"]["J"], J_dyn=r["dyn_aware"]["J"], EA_static=r["static_aware"]["EA"], EA_dyn=r["dyn_aware"]["EA"],
                     ET_static=r["static_aware"]["ET"], ET_dyn=r["dyn_aware"]["ET"]))
pd.DataFrame(rows).to_csv(P("numerics", "noisy_labels.csv"), index=False)

# ============================================================ 6. progress-aware truncation (regime P)
st.load(P("build"), os.path.join(HERE, "sim.c"))
def sec_progress():
    out = {}
    for lam in LAMS:
        BC = GS[lam][("C", 0.0)]["B"][:, 0]; BR = GS[lam]["R"]["B"][:, 0]
        for phi in [1.0, 0.0]:
            mod = pa.PAModel([g8], [1.0], lam, H, phi=phi, N=N_P)
            opt = mod.solve()
            tabs = {"C+trunc": BC[:N_P, None], "R+trunc": BR[:N_P, None],
                    "idle": np.array([pa.light_traffic_budget(g8, H)] + [0.0] * (N_P - 1))[:, None], "PA": opt["thr"]}
            ev = {nm: mod.evaluate(mod.policy_from_thresholds(t)) for nm, t in tabs.items() if nm != "PA"}
            ev["PA"] = opt
            # simulated truncation shares under Poisson arrivals (for the break-even forced-answer penalty)
            sims = {nm: [] for nm in tabs}
            for rep in range(TUNE):
                rng = np.random.default_rng(31000 + int(1000 * lam) + rep)
                arr = np.cumsum(rng.exponential(1 / lam, NJ)); typ = np.zeros(NJ, np.int32); xi = np.ones(NJ)
                for nm, t in tabs.items(): sims[nm].append(st.csim(arr, typ, xi, [g8], t, H, t, phi=phi))
            out[(lam, phi)] = dict(tabs=tabs, J={nm: e["J"] for nm, e in ev.items()}, EA={nm: e["EA"] for nm, e in ev.items()},
                                   ET={nm: e["ET"] for nm, e in ev.items()}, thr_ok=opt["threshold_structure"], iters=opt["iters"],
                                   bmass=opt["boundary_mass"], nS=mod.nS,
                                   sim={nm: dict(J=np.mean([s["J"] for s in l]), trunc=np.mean([s["trunc"] for s in l])) for nm, l in sims.items()})
        log(f"   regime P GSM8K lam={lam}")
    for (hh, lam) in [(1 / 30, 1.0), (1 / 300, 0.05)]:
        mod = pa.PAModel(types6, pi6, lam, hh, phi=1.0, N=N_P)
        opt = mod.solve()
        BC = TYP["runs"][(hh, lam, None)]["dyn_aware"]["B"][:N_P]; BR = TYP["R6"][(hh, lam)]["B"][:N_P]
        tabs = {"C+trunc": BC, "R+trunc": BR, "PA": opt["thr"]}
        ev = {nm: mod.evaluate(mod.policy_from_thresholds(t)) for nm, t in tabs.items() if nm != "PA"}; ev["PA"] = opt
        sims = {nm: [] for nm in tabs}
        for rep in range(TUNE):
            rng = np.random.default_rng(32000 + int(100 * lam) + rep)
            arr = np.cumsum(rng.exponential(1 / lam, NJ)); typ = rng.choice(6, NJ, p=pi6).astype(np.int32); xi = np.ones(NJ)
            for nm, t in tabs.items(): sims[nm].append(st.csim(arr, typ, xi, types6, t, hh, t, phi=1.0))
        out[("six", hh, lam)] = dict(tabs=tabs, J={nm: e["J"] for nm, e in ev.items()}, thr_ok=opt["threshold_structure"], iters=opt["iters"],
                                     bmass=opt["boundary_mass"], nS=mod.nS, q=mod.q,
                                     sim={nm: dict(J=np.mean([s["J"] for s in l]), trunc=np.mean([s["trunc"] for s in l])) for nm, l in sims.items()})
        log(f"   regime P six types h={hh:.4g}")
    return out
PR = section("05_progress", sec_progress)
rows = []
for lam in LAMS:
    for phi in [1.0, 0.0]:
        d = PR[(lam, phi)]; JC = GS[lam][("C", 0.0)]["J"]; Js = GS[lam][("C_static", 0.0)]["J"]
        r = dict(lam=lam, phi=phi, J_static=Js, J_C=JC, thr_ok=d["thr_ok"], iters=d["iters"], boundary_mass=d["bmass"], states=d["nS"],
                 r1=d["tabs"]["PA"][0, 0], r2=d["tabs"]["PA"][1, 0], r3=d["tabs"]["PA"][2, 0], r4=d["tabs"]["PA"][3, 0], cutoff_PA=tc.first_zero(d["tabs"]["PA"][:, 0]))
        for nm in ["C+trunc", "R+trunc", "idle", "PA"]:
            r[f"J_{nm}"] = d["J"][nm]; r[f"Jsim_{nm}"] = d["sim"][nm]["J"]; r[f"trunc_{nm}"] = d["sim"][nm]["trunc"]
            r[f"breakeven_{nm}"] = (d["J"][nm] - JC) / d["sim"][nm]["trunc"] if d["sim"][nm]["trunc"] > 0 else np.nan
        rows.append(r)
pdf = pd.DataFrame(rows); pdf.to_csv(P("numerics", "progress_aware_gsm8k.csv"), index=False)
rows = []
for (hh, lam) in [(1 / 30, 1.0), (1 / 300, 0.05)]:
    d = PR[("six", hh, lam)]; r6 = TYP["runs"][(hh, lam, None)]
    r = dict(h=hh, lam=lam, J_static_aware=r6["static_aware"]["J"], J_C=r6["dyn_aware"]["J"], thr_ok=d["thr_ok"], iters=d["iters"], boundary_mass=d["bmass"], states=d["nS"])
    for nm in ["C+trunc", "R+trunc", "PA"]:
        r[f"J_{nm}"] = d["J"][nm]; r[f"trunc_{nm}"] = d["sim"][nm]["trunc"]; r[f"Jsim_{nm}"] = d["sim"][nm]["J"]
        r[f"breakeven_{nm}"] = (d["J"][nm] - r6["dyn_aware"]["J"]) / d["sim"][nm]["trunc"]
    for k, nm in enumerate(names6):
        r[f"PA_b1_{nm}"] = d["tabs"]["PA"][0, k]; r[f"PA_cut_{nm}"] = tc.first_zero(d["tabs"]["PA"][:, k])
    rows.append(r)
pd.DataFrame(rows).to_csv(P("numerics", "progress_aware_six_types.csv"), index=False)
pd.DataFrame(PR[("six", 1 / 30, 1.0)]["tabs"]["PA"][:8], columns=names6).assign(n=np.arange(1, 9)).to_csv(P("numerics", "six_types_progress_policy_lam1.csv"), index=False)

# ============================================================ 7. trace-driven simulation
def load_traces():
    traces, stats_ = {}, []
    for nm, f in [("code", "AzureLLMInferenceTrace_code.csv"), ("conversation", "AzureLLMInferenceTrace_conv.csv")]:
        df = pd.read_csv(os.path.join(ROOT, "data", f))
        ts = np.sort(pd.to_datetime(df["TIMESTAMP"]).astype("int64").values / 1e9); ts -= ts[0]; ia = np.diff(ts)
        idc = lambda w: (lambda c: c.var() / c.mean())(np.bincount((ts // w).astype(int)))
        stats_.append(dict(trace=nm, requests=len(ts), duration_h=ts[-1] / 3600, rate_per_s=len(ts) / ts[-1], ia_scv=ia.var() / ia.mean() ** 2,
                           idc_10s=idc(10.0), idc_60s=idc(60.0), gen_tokens_median=float(df["GeneratedTokens"].median()),
                           share_time_gaps_over_60s=float(ia[ia > 60].sum() / ia.sum()), gaps_over_60s=int((ia > 60).sum())))
        traces[nm] = ia
    return traces, pd.DataFrame(stats_)
traces, tstats = load_traces(); tstats.to_csv(P("numerics", "azure_trace_stats.csv"), index=False)
KINDS = ["Poisson", "Azure conversation", "Azure code"]; KID = {"Poisson": 1, "Azure conversation": 2, "Azure code": 3}
IA = {"Poisson": None, "Azure conversation": traces["conversation"], "Azure code": traces["code"]}
def evaluate_set(types, pi, lam, hh, policies, ia, eta, seeds, ref, phi=1.0):
    """policies: name -> (Btab, Rtab or None). Returns per-policy means and paired differences vs ref."""
    vals = {k: [] for k in policies}
    for arr, typ, xi in st.paths(ia, lam, pi, eta, NJ, seeds):
        for name, (Bt, Rt) in policies.items():
            vals[name].append(st.csim(arr, typ, xi, types, Bt, hh, Rt, phi=phi))
    refJ = np.array([v["J"] for v in vals[ref]]); n = len(seeds); out = {}
    for name, l in vals.items():
        J = np.array([v["J"] for v in l]); dlt = 100 * (J - refJ)
        out[name] = dict(J=J.mean(), J_hw=tcrit(n) * J.std(ddof=1) / np.sqrt(n), gain=dlt.mean(),
                         gain_hw=tcrit(n) * dlt.std(ddof=1) / np.sqrt(n) if name != ref else 0.0,
                         EA=np.mean([v["EA"] for v in l]), ET=np.mean([v["ET"] for v in l]), P95=np.mean([v["P95"] for v in l]),
                         trunc=np.mean([v["trunc"] for v in l]))
    return out
def gsm8k_policies(lam, Nn=N_C):
    d = GS[lam]; Bdyn = d[("C", 0.0)]["B"]; cut = tc.first_zero(Bdyn[:, 0])
    Btl = two_level_B(Nn, 1, d["alone"]["bH"], d["alone"]["bL"])
    Bls = (d["prop"]["b0"] * np.minimum(1.0, d["prop"]["L"] / np.arange(1, Nn + 1)))[:, None]
    zero_from = lambda B: np.where(np.arange(1, Nn + 1)[:, None] >= cut, 0.0, B)
    BR = d["R"]["B"][:Nn]; PA = np.vstack([PR[(lam, 1.0)]["tabs"]["PA"], np.zeros((Nn - N_P, 1))])
    idle = np.array([pa.light_traffic_budget(g8, H)] + [0.0] * (Nn - 1))[:, None]
    return {"Static, P-K optimum": (np.full((Nn, 1), d[("C_static", 0.0)]["b"][0]), None),
            "Proportional rule": (Bls, None), "Proportional + cut-off": (zero_from(Bls), None),
            "Alone rule": (Btl, None), "Alone + cut-off": (zero_from(Btl), None),
            "Dynamic, committed": (Bdyn, None), "Dynamic, one-token floor": (np.maximum(Bdyn, 1.0), None),
            "Committed table + re-planning": (Bdyn, Bdyn), "Revisable table + re-planning": (BR, BR),
            "Idle-time rule": (idle, idle), "Progress-aware optimum": (PA, PA)}, cut
def six_policies(hh, lam, Nn=N_C):
    r = TYP["runs"][(hh, lam, None)]; Bda = r["dyn_aware"]["B"]; bsa = r["static_aware"]["b"]; bsb = r["static_blind"]["b"][0]
    BR6 = TYP["R6"][(hh, lam)]["B"][:Nn]; PA = np.vstack([PR[("six", hh, lam)]["tabs"]["PA"], np.zeros((Nn - N_P, 6))])
    return {"Static, type-blind, P-K": (np.full((Nn, 6), bsb), None), "Static, type-aware, P-K": (np.tile(bsa, (Nn, 1)), None),
            "Dynamic, committed": (Bda, None), "Committed table + re-planning": (Bda, Bda),
            "Revisable table + re-planning": (BR6, BR6), "Progress-aware optimum": (PA, PA)}, bsa
def sec_traces():
    res, static_choice = [], []
    for lam in [0.15, 0.3]:
        pols, cut = gsm8k_policies(lam)
        for kind in KINDS:
            for eta in [0.0, 0.5]:
                base = 10000 * KID[kind] + int(1000 * lam) + int(10 * eta)
                tuneP = st.paths(IA[kind], lam, [1.0], eta, NJ, [base + 500 + r for r in range(TUNE)])
                bP = GS[lam][("C_static", 0.0)]["b"]
                bbest, Jt = st.best_static(tuneP, [g8], H, starts=[bP, [0.0], [1.0], [20.0], [0.5 * bP[0]]])
                pp = dict(pols); pp["Static, best for trace"] = (np.full((N_C, 1), bbest[0]), None)
                out = evaluate_set([g8], [1.0], lam, H, pp, IA[kind], eta, [base + r for r in range(REPS)], "Static, best for trace")
                for name, v in out.items(): res.append(dict(case="GSM8K", h=H, lam=lam, arrivals=kind, eta=eta, policy=name, **v))
                static_choice.append(dict(case="GSM8K", h=H, lam=lam, arrivals=kind, eta=eta, best_static=[float(x) for x in bbest], cutoff_used=cut))
        log(f"   GSM8K lam={lam} traces")
    for hh, lam in [(1 / 30, 1.0), (1 / 300, 0.05)]:
        pols, bsa = six_policies(hh, lam)
        for kind in KINDS:
            for eta in [0.0, 0.5]:
                base = 20000 + 10000 * KID[kind] + int(100 * lam) + int(10 * eta) + (0 if hh > 0.01 else 5000)
                tuneP = st.paths(IA[kind], lam, pi6, eta, NJ, [base + 500 + r for r in range(TUNE)])
                kaps = np.concatenate([[0.0], np.geomspace(0.05, 2.0, 30), [1.0]])
                kap = max(kaps, key=lambda k: st.path_objective(tuneP, types6, hh, k * bsa)[0])
                arc_only = np.zeros(6); arc_only[5] = 10.0
                bbest, Jt = st.best_static(tuneP, types6, hh, starts=[bsa, kap * bsa, arc_only, np.zeros(6), 0.5 * bsa])
                pp = dict(pols); pp["Static, type-aware, best for trace"] = (np.tile(bbest, (N_C, 1)), None)
                pp["Static, type-aware, rescaled"] = (np.tile(kap * bsa, (N_C, 1)), None)
                out = evaluate_set(types6, pi6, lam, hh, pp, IA[kind], eta, [base + r for r in range(REPS)], "Static, type-aware, best for trace")
                for name, v in out.items(): res.append(dict(case="six types", h=hh, lam=lam, arrivals=kind, eta=eta, policy=name, **v))
                static_choice.append(dict(case="six types", h=hh, lam=lam, arrivals=kind, eta=eta, best_static=[float(x) for x in bbest], scale=float(kap)))
        log(f"   six types h={hh:.4g} traces")
    # overhead placement sensitivity: all overhead before reasoning (phi = 0), GSM8K lam = 0.3, eta = 0
    sens = []
    lam = 0.3; pols, cut = gsm8k_policies(lam)
    for kind in KINDS:
        base = 10000 * KID[kind] + 300
        tuneP = st.paths(IA[kind], lam, [1.0], 0.0, NJ, [base + 500 + r for r in range(TUNE)])
        bbest, _ = st.best_static(tuneP, [g8], H, starts=[GS[lam][("C_static", 0.0)]["b"], [0.0], [1.0]])
        PA0 = np.vstack([PR[(lam, 0.0)]["tabs"]["PA"], np.zeros((N_C - N_P, 1))])
        pp = {"Static, best for trace": (np.full((N_C, 1), bbest[0]), None), "Dynamic, committed": pols["Dynamic, committed"],
              "Committed table + re-planning": pols["Committed table + re-planning"], "Revisable table + re-planning": pols["Revisable table + re-planning"],
              "Idle-time rule": pols["Idle-time rule"], "Progress-aware optimum": (PA0, PA0)}
        out = evaluate_set([g8], [1.0], lam, H, pp, IA[kind], 0.0, [base + r for r in range(REPS)], "Static, best for trace", phi=0.0)
        for name, v in out.items(): sens.append(dict(lam=lam, arrivals=kind, phi=0.0, policy=name, **v))
    return dict(res=res, static_choice=static_choice, sens=sens)
TR = section("06_traces", sec_traces)
trs = pd.DataFrame(TR["res"]); trs.to_csv(P("numerics", "trace_simulation.csv"), index=False)
pd.DataFrame(TR["static_choice"]).to_csv(P("numerics", "trace_best_static.csv"), index=False)
pd.DataFrame(TR["sens"]).to_csv(P("numerics", "trace_overhead_before_reasoning.csv"), index=False)

# block sensitivity: four contiguous quarters of each trace, eta = 0
def sec_blocks():
    rows = []
    nb = 4; reps = max(3, REPS // 2)
    for case in ["GSM8K", "six types h=1/30", "six types h=1/300"]:
        for tr in ["code", "conversation"]:
            ia_full = traces[tr]; cuts = np.array_split(np.arange(len(ia_full)), nb)
            for bi, idx in enumerate(cuts):
                ia = ia_full[idx]
                if case == "GSM8K":
                    lam, hh, types, pi = 0.3, H, [g8], [1.0]; pols, _ = gsm8k_policies(lam)
                    pols = {k: pols[k] for k in ["Alone + cut-off", "Dynamic, committed", "Revisable table + re-planning", "Progress-aware optimum"]}
                    starts = [GS[lam][("C_static", 0.0)]["b"], [0.0], [1.0]]
                else:
                    hh, lam = (1 / 30, 1.0) if case == "six types h=1/30" else (1 / 300, 0.05); types, pi = types6, pi6
                    pols, bsa = six_policies(hh, lam)
                    pols = {k: pols[k] for k in ["Static, type-aware, P-K", "Dynamic, committed", "Revisable table + re-planning", "Progress-aware optimum"]}
                    a = np.zeros(6); a[5] = 10.0; starts = [bsa, a, np.zeros(6), 0.5 * bsa]
                base = 90000 + 1000 * bi + (0 if tr == "code" else 500) + (0 if case == "GSM8K" else (100 if case == "six types h=1/30" else 200))
                tuneP = st.paths(ia, lam, pi, 0.0, NJ, [base + 50 + r for r in range(TUNE)])
                bbest, _ = st.best_static(tuneP, types, hh, starts=starts)
                pp = dict(pols); pp["Static, best for block"] = (np.tile(bbest, (N_C, 1)), None)
                out = evaluate_set(types, pi, lam, hh, pp, ia, 0.0, [base + r for r in range(reps)], "Static, best for block")
                scv = ia.var() / ia.mean() ** 2
                for name, v in out.items(): rows.append(dict(case=case, trace=tr, block=bi + 1, block_scv=scv, policy=name, **v))
        log(f"   blocks {case}")
    return rows
BL = section("07_blocks", sec_blocks)
pd.DataFrame(BL).to_csv(P("numerics", "trace_blocks.csv"), index=False)

# simulator validation against exact values (committed policies, Poisson, deterministic service)
def sec_simval():
    rows = []
    for lam in [0.15, 0.3]:
        d = GS[lam]
        for key, Bt, exact in [("dynamic", d[("C", 0.0)]["B"], d[("C", 0.0)]["J"]), ("static", np.full_like(d[("C", 0.0)]["B"], d[("C_static", 0.0)]["b"][0]), d[("C_static", 0.0)]["J"])]:
            v = [st.csim(*st.paths(None, lam, [1.0], 0.0, 400_000, [20261224 + 7 * rep + int(100 * lam)])[0], [g8], Bt, H)["J"] for rep in range(3 if args.quick else 10)]
            v = np.array(v); rows.append(dict(lam=lam, policy=key, exact=exact, sim=v.mean(), hw95=tcrit(len(v)) * v.std(ddof=1) / np.sqrt(len(v))))
    return rows
SV = section("08_simval", sec_simval)
pd.DataFrame(SV).to_csv(P("numerics", "simulator_validation.csv"), index=False)

# ============================================================ 8. structural checks on every solved instance
def committed_checks(label, ev, nxt, lam, hh, types_true, mixes):
    C = ev["B"].shape[1]; N = ev["B"].shape[0]
    W = ev["w"].reshape(C, N); wbar = np.asarray(nxt) @ W
    w0 = wbar[0] - ev["g"] / lam
    wb = np.concatenate([[w0], wbar])                           # wbar(0..N)
    Fk = W - wb[:-1][None, :]                                   # F_k(n) = w(n,k) - wbar(n-1), n = 1..N
    edge = N - 20                                               # clipping at N distorts the last states
    tmin = np.array([sum(wt * ty.t for wt, ty in m) for m in mixes])
    incr = np.diff(Fk[:, :edge], axis=1) / (hh * tmin[:, None])
    tbar = float(np.asarray(nxt) @ tmin)
    Jstar = ev["J"]
    cut_ok = True
    for c, m in enumerate(mixes):
        if len(m) != 1: continue
        ty = m[0][1]; L = ty.theta1 * ty.gamma / ty.c
        ns = np.arange(1, N + 1); must_zero = hh * (ns + lam * (ns - 1) * tbar) >= L
        cut_ok &= bool(np.all(ev["B"][must_zero, c] <= 1e-9))
    return dict(instance=label, regime="C", iters=ev["iters"], boundary_mass=ev["tail_mass"],
                mono_full=all(bool(np.all(np.diff(ev["B"][:, c]) <= 1e-9)) for c in range(C)),
                convex_0_to_edge=tc.is_convex(wb[:edge + 1]), Fbar1_plus_J=float(wb[1] - wb[0] + Jstar),
                min_F_increment_over_ht=float(incr.min()), typed_cutoff_holds=cut_ok, lam_cycle_minus_1=float(lam * ev["cycle"] - 1))
def revisable_checks(label, ev, types, pi, lam, hh):
    K = len(types); N = ev["B"].shape[0]; D = ev["D"]; edge = N - 20
    psi = np.column_stack([np.max((types[k].A(types[k].grid())[None, :] + D[:, k:k + 1]) / types[k].s(types[k].grid())[None, :], axis=1) for k in range(K)])
    ns = np.arange(1, N + 1)
    cut_ok = all(bool(np.all(ev["B"][ns >= types[k].theta1 * types[k].gamma / (types[k].c * hh), k] <= 1e-9)) for k in range(K))
    return dict(instance=label, regime="R", iters=ev["iters"], boundary_mass=ev["tail_mass"],
                mono_full=all(bool(np.all(np.diff(ev["B"][:, k]) <= 1e-9)) for k in range(K)),
                prices_monotone_to_edge=bool(np.all(np.diff(D[:edge], axis=0) >= -1e-9)),
                Dbar1_plus_J=float(np.asarray(pi) @ D[0] + ev["J"]),
                min_index_over_nh=float(np.min(psi[:edge] / (hh * ns[:edge, None]))), typed_cutoff_holds=cut_ok)
def sec_checks():
    rows = []
    for lam in LAMS:
        for eta in [0.0, 1.0]:
            rows.append(committed_checks(f"GSM8K eta={eta:g} lam={lam}", GS[lam][("C", eta)], [1.0], lam, H, [g8], [[(1.0, g8)]]))
        rows.append(revisable_checks(f"GSM8K lam={lam}", GS[lam]["R"], [g8], [1.0], lam, H))
    for lam, d in FB["bbh"].items():
        rows.append(committed_checks(f"BBH eta=0 lam={lam}", d["evC"], [1.0], lam, H, [bbh], [[(1.0, bbh)]]))
        rows.append(committed_checks(f"BBH eta=1 lam={lam}", d["evCe"], [1.0], lam, H, [bbh], [[(1.0, bbh)]]))
        rows.append(revisable_checks(f"BBH lam={lam}", d["evR"], [bbh], [1.0], lam, H))
    for r in FB["front"]:
        if r["policy"] == "dynamic":
            rows.append(committed_checks(f"frontier lam={r['lam']} h={r['param']:.4g}", r["_ev"], [1.0], r["lam"], r["param"], [g8], [[(1.0, g8)]]))
    for (hh, lam, q), r in TYP["runs"].items():
        lab = f"six h={hh:.4g} lam={lam}" + ("" if q is None else f" q={q:.3f}")
        mixes = mixes_for(q)
        rows.append(committed_checks(lab + " aware", r["dyn_aware"], pi6, lam, hh, types6, mixes))
        rows.append(committed_checks(lab + " blind", r["dyn_blind"], [1.0], lam, hh, types6, [[(1 / 6, ty) for ty in types6]]))
    for (hh, lam), ev in TYP["R6"].items():
        rows.append(revisable_checks(f"six h={hh:.4g} lam={lam}", ev, types6, pi6, lam, hh))
    return rows
CK = section("09_checks", sec_checks)
pd.DataFrame(CK).to_csv(P("numerics", "structure_checks.csv"), index=False)

# ============================================================ 9. batching sensitivity (stylized, regime R)
def sec_batch():
    rows = []
    for lam in [0.3, 1.0]:
        for kappa in [0.1, 0.3]:
            for slots in [1, 2, 4, 8]:
                if slots == 1 and kappa != 0.1: continue
                ev, stt = tc.markov_batch(g8, lam, H, slots, kappa, N=300)
                rows.append(dict(lam=lam, kappa=kappa, slots=slots, J_static=stt["J"], b_static=stt["b"], J_dyn=ev["J"], b1=ev["B"][0],
                                 b_at_slots=ev["B"][slots - 1], cutoff=tc.first_zero(ev["B"]), mono=bool(np.all(np.diff(ev["B"]) <= 1e-9)),
                                 p_block=ev["p_block"]))
    return rows
BA = section("10_batching", sec_batch)
pd.DataFrame(BA).to_csv(P("numerics", "batching_sensitivity.csv"), index=False)
# regime R: the solver maximizes the index over the continuous relaxation; check integer rounding of the budgets
def sec_rounding():
    rows = []
    for ty in [g8, bbh]:
        for lam in LAMS:
            ev = tc.markov_policy_iteration([ty], [1.0], lam, H, N=400)
            evr = tc.markov_eval([ty], [1.0], lam, H, np.round(ev["B"]), 400)
            rows.append(dict(case=ty.name, h=H, lam=lam, J_continuous=ev["J"], J_integer=evr["J"], diff=ev["J"] - evr["J"]))
    for hh, lam in [(1 / 30, 1.0), (1 / 300, 0.05)]:
        ev = tc.markov_policy_iteration(types6, pi6, lam, hh, N=300)
        evr = tc.markov_eval(types6, pi6, lam, hh, np.round(ev["B"]), 300)
        rows.append(dict(case="six types", h=hh, lam=lam, J_continuous=ev["J"], J_integer=evr["J"], diff=ev["J"] - evr["J"]))
    return rows
RD = section("11_rounding", sec_rounding)
pd.DataFrame(RD).to_csv(P("numerics", "revisable_integer_rounding.csv"), index=False)
log("numerics done")

# ============================================================ 10. LaTeX tables
exec(open(os.path.join(HERE, "make_tables.py")).read())
# ============================================================ 11. figures
exec(open(os.path.join(HERE, "make_figures.py")).read())
log("done")
