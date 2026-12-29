# make_tables.py -- executed by run_all.py; writes the LaTeX table bodies used by the manuscript.
import re
f2 = lambda x: f"{x:.2f}"; f3 = lambda x: f"{x:.3f}"; f4 = lambda x: f"{x:.4f}"; f0 = lambda x: f"{x:.0f}"
def sgn(x, big=100, nd=2):
    s = f"{x:+.{nd}f}" if abs(x) < big else f"{x:+.0f}"
    if float(s) == 0: return "0." + "0" * nd          # no signed zeros
    return s.replace("-", "$-$").replace("+", "$+$")
def pm(g, hw, big=100):
    if abs(g) >= big: return sgn(g, big)
    return sgn(g) + r"\,{\scriptsize$\pm$" + f"{hw:.2f}" + "}"
def W(name, lines): open(P("tables", name), "w").write("\n".join(lines) + "\n")
def cut_s(x): return "--" if (x is None or (isinstance(x, float) and np.isnan(x))) else f"{int(x)}"

# Table 2: GSM8K, committed budgets
W("tab_gsm8k.tex", [" & ".join([f"{r.lam:g}", f2(r.rho_static), f0(r.b_static), f0(r.b1), cut_s(r.cutoff), f4(r.J_static), f4(r.J_dyn),
                                 f2(100 * (r.J_dyn - r.J_static)), f"{(r.J_alone - r.J_static) / (r.J_dyn - r.J_static) * 100:.0f}",
                                 f"{(r.J_prop - r.J_static) / (r.J_dyn - r.J_static) * 100:.0f}",
                                 f"{(r.J_eq13_in_C - r.J_static) / (r.J_dyn - r.J_static) * 100:.0f}"]) + r" \\" for _, r in gsm.iterrows()])

# Table 3: cutting reasoning short
L = []
for _, r in gsm.iterrows():
    q = pdf[(pdf.lam == r.lam) & (pdf.phi == 1.0)].iloc[0]
    g = lambda J: 100 * (J - q.J_static)
    L.append(" & ".join([f"{r.lam:g}", f2(100 * (r.J_dyn_exp - r.J_static_exp)), f2(100 * (r.J_R_dyn - r.J_R_static)),
                         f2(g(q.J_C)), f2(g(q["J_C+trunc"])), f2(g(q["J_R+trunc"])), f2(g(q.J_idle)), f2(g(q.J_PA)),
                         f0(q.r1), f0(q.r2), cut_s(q.cutoff_PA), f2(100 * q.breakeven_PA)]) + r" \\")
W("tab_short.tex", L)

# Table 4: six types
tt = pd.read_csv(P("numerics", "six_types_2x2.csv"))
W("tab_types.tex", [" & ".join(["1/30" if r.h > 0.01 else "1/300", f"{r.lam:g}", f2(r.rho_static_aware), f4(r.J_static_blind), f4(r.J_static_aware),
                                 f4(r.J_dyn_blind), f4(r.J_dyn_aware), f2(100 * (r.J_static_aware - r.J_static_blind)),
                                 f2(100 * (r.J_dyn_blind - r.J_static_blind)), f2(100 * (r.J_dyn_aware - r.J_static_aware))]) + r" \\" for _, r in tt.iterrows()])

# Table 5 (main): traces, deterministic decoding
def panel(df, order, labels, ref, with_hw=False):
    out = []
    for p, lab in zip(order, labels):
        cells = [lab]
        for kd in KINDS:
            row = df[(df.policy == p) & (df.arrivals == kd)].iloc[0]
            g = "0" if p == ref else (pm(row.gain, row.gain_hw) if with_hw else sgn(row.gain))
            cells += [g, f"{row.P95:.1f}" if row.P95 < 100 else f"{row.P95:.0f}"]
        out.append(" & ".join(cells) + r" \\")
    return out
ordA = ["Static, best for trace", "Static, P-K optimum", "Proportional rule", "Proportional + cut-off", "Alone rule", "Alone + cut-off",
        "Dynamic, committed", "Committed table + re-planning", "Revisable table + re-planning", "Idle-time rule", "Progress-aware optimum"]
labA = ["Static, best for trace", "Static, P--K optimum", "Proportional rule", "Proportional + cut-off", "Alone rule", "Alone + cut-off",
        "Dynamic, committed", "Committed table, re-planned", "Revisable table, re-planned", "Idle-time rule", "Progress-aware optimum"]
ordB = ["Static, type-aware, best for trace", "Static, type-aware, rescaled", "Static, type-aware, P-K", "Static, type-blind, P-K", "Dynamic, committed",
        "Committed table + re-planning", "Revisable table + re-planning", "Progress-aware optimum"]
labB = ["Static, best for trace", "Static, rescaled P--K", "Static, type-aware P--K", "Static, type-blind P--K", "Dynamic, committed",
        "Committed table, re-planned", "Revisable table, re-planned", "Progress-aware optimum"]
sA = trs[(trs.case == "GSM8K") & (trs.lam == 0.3) & (trs.eta == 0.0)]
sB = trs[(trs.case == "six types") & (trs.h > 0.01) & (trs.eta == 0.0)]
sC = trs[(trs.case == "six types") & (trs.h < 0.01) & (trs.eta == 0.0)]
W("tab_traces.tex", ["\\multicolumn{7}{l}{\\emph{Panel A. GSM8K, $\\lambda=0.3$, $h=1/30$}}\\\\"] + panel(sA, ordA, labA, "Static, best for trace") +
  ["\\midrule", "\\multicolumn{7}{l}{\\emph{Panel B. Six task types, $\\lambda=1$, $h=1/30$}}\\\\"] + panel(sB, ordB, labB, "Static, type-aware, best for trace") +
  ["\\midrule", "\\multicolumn{7}{l}{\\emph{Panel C. Six task types, $\\lambda=0.05$, $h=1/300$}}\\\\"] + panel(sC, ordB, labB, "Static, type-aware, best for trace"))

# EC: BBH
bb = pd.read_csv(P("numerics", "bbh_single_type.csv"))
W("tab_ec_bbh.tex", [" & ".join([f"{r.lam:g}", f0(r.b_static), f0(r.b1_C), cut_s(r.cutoff_C), f4(r.J_static_C), f4(r.J_dyn_C), f2(100 * (r.J_dyn_C - r.J_static_C)),
                                  f0(r.b1_R), cut_s(r.cutoff_R), f4(r.J_static_R), f4(r.J_dyn_R), f2(100 * (r.J_dyn_R - r.J_static_R))]) + r" \\" for _, r in bb.iterrows()])
# EC: GSM8K committed, exponential service, with the matched revisable comparison
W("tab_ec_gsm8k_exp.tex", [" & ".join([f"{r.lam:g}", f0(r.b1_exp), cut_s(r.cutoff_exp), f4(r.J_static_exp), f4(r.J_dyn_exp), f2(100 * (r.J_dyn_exp - r.J_static_exp)),
                                        f3(r.EA_dyn_exp - r.EA_static_exp), f2(r.ET_dyn_exp - r.ET_static_exp), f4(r.J_R_dyn), f2(100 * (r.J_R_dyn - r.J_dyn_exp))]) + r" \\"
                           for _, r in gsm.iterrows()])
# EC: type policies, committed and progress-aware
tp = pd.read_csv(P("numerics", "six_types_policy_lam1.csv")); tq = pd.read_csv(P("numerics", "six_types_progress_policy_lam1.csv"))
cutd = pd.read_csv(P("numerics", "six_types_cutoffs_lam1.csv"))
PAc = PR[("six", 1 / 30, 1.0)]["tabs"]["PA"]
L = ["\\multicolumn{7}{l}{\\emph{Panel A. Committed budgets}}\\\\"]
L += [" & ".join([f"{int(r.n)}"] + [f0(r[nm]) for nm in names6]) + r" \\" for _, r in tp.head(8).iterrows()]
L += [" & ".join(["first zero"] + [cut_s(v) for v in cutd.first_zero_committed]) + r" \\"]
L += ["\\midrule", "\\multicolumn{7}{l}{\\emph{Panel B. Progress-aware optimum (reasoning stops at the tokens shown)}}\\\\"]
L += [" & ".join([f"{int(r.n)}"] + [f0(r[nm]) for nm in names6]) + r" \\" for _, r in tq.head(8).iterrows()]
L += [" & ".join(["first zero"] + [cut_s(tc.first_zero(PAc[:, k])) for k in range(6)]) + r" \\"]
L += ["\\midrule", " & ".join(["derivative bound"] + [f"{v:.2f}" if v < 100 else f"{v:.0f}" for v in cutd.typed_bound]) + r" \\"]
W("tab_ec_typepolicy.tex", L)
nl = pd.read_csv(P("numerics", "noisy_labels.csv"))
W("tab_ec_noisy.tex", [" & ".join([("1/6" if abs(r.q - 1 / 6) < 1e-9 else f"{r.q:g}"), f4(r.J_static), f4(r.J_dyn), f2(100 * (r.J_dyn - r.J_static)),
                                    f3(r.EA_static), f3(r.EA_dyn), f2(r.ET_static), f2(r.ET_dyn)]) + r" \\" for _, r in nl.iterrows()])
W("tab_ec_azure.tex", [" & ".join([r.trace, f"{int(r.requests):,}".replace(",", "{,}"), f2(r.duration_h), f2(r.rate_per_s), f"{r.ia_scv:.1f}",
                                    f"{r.idc_10s:.1f}", f"{r.idc_60s:.1f}", f0(r.gen_tokens_median), f"{100 * r.share_time_gaps_over_60s:.1f}"]) + r" \\" for _, r in tstats.iterrows()])
# EC: progress-aware GSM8K details
L = []
for _, q in pdf.iterrows():
    g = lambda J: 100 * (J - q.J_static)
    L.append(" & ".join([f"{q.lam:g}", f"{q.phi:g}", f4(q.J_PA), f2(g(q.J_C)), f2(g(q["J_C+trunc"])), f2(g(q["J_R+trunc"])), f2(g(q.J_idle)), f2(g(q.J_PA)),
                         f"{100 * q.trunc_PA:.0f}", f2(100 * q["breakeven_C+trunc"]), f2(100 * q["breakeven_R+trunc"]), f2(100 * q.breakeven_idle), f2(100 * q.breakeven_PA)]) + r" \\")
W("tab_ec_progress.tex", L)
p6 = pd.read_csv(P("numerics", "progress_aware_six_types.csv"))
W("tab_ec_progress6.tex", [" & ".join(["1/30" if r.h > 0.01 else "1/300", f"{r.lam:g}", f4(r.J_static_aware), f4(r.J_C), f4(r["J_C+trunc"]), f4(r["J_R+trunc"]), f4(r.J_PA),
                                        f2(100 * (r.J_PA - r.J_static_aware)), f"{100 * r.trunc_PA:.0f}", f2(100 * r.breakeven_PA)]) + r" \\" for _, r in p6.iterrows()])
# EC: all trace scenarios
def ec_trace_rows(case_df, order, labels, ref, keycols):
    out = []
    for keys, d in case_df.groupby(keycols, sort=False):
        head = list(keys)
        out.append("\\multicolumn{" + str(1 + len(KINDS)) + "}{l}{\\emph{" + ", ".join(head) + "}}\\\\")
        for p, lab in zip(order, labels):
            cells = [lab]
            for kd in KINDS:
                row = d[(d.policy == p) & (d.arrivals == kd)].iloc[0]
                cells.append("0" if p == ref else pm(row.gain, row.gain_hw))
            out.append(" & ".join(cells) + r" \\")
    return out
g = trs[trs.case == "GSM8K"].copy(); g["k1"] = g.lam.map(lambda v: f"$\\lambda={v:g}$"); g["k2"] = g.eta.map(lambda v: f"$\\eta={v:g}$")
for lam_, suf in [(0.15, "a"), (0.3, "b")]:
    W(f"tab_ec_traces_gsm8k_{suf}.tex", ec_trace_rows(g[g.lam == lam_], ordA + ["Dynamic, one-token floor"], labA + ["Dynamic, one-token floor"], "Static, best for trace", ["k2"]))
s = trs[trs.case == "six types"].copy(); s["k1"] = s.apply(lambda r: f"$h=1/{round(1 / r.h)}$, $\\lambda={r.lam:g}$", axis=1); s["k2"] = s.eta.map(lambda v: f"$\\eta={v:g}$")
W("tab_ec_traces_types.tex", ec_trace_rows(s, ordB, labB, "Static, type-aware, best for trace", ["k1", "k2"]))
bs = pd.read_csv(P("numerics", "trace_best_static.csv"))
def fmt_vec(v):
    v = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", v.replace("np.float64", ""))] if isinstance(v, str) else v
    return ", ".join(f0(x) for x in v)
W("tab_ec_best_static.tex", [" & ".join([r.case if r.case == "GSM8K" else f"six types, $h=1/{round(1 / r.h)}$", f"{r.lam:g}", r.arrivals.replace("Azure ", ""),
                                          f"{r.eta:g}", fmt_vec(r.best_static)]) + r" \\" for _, r in bs.iterrows()])
# EC: blocks
bl = pd.read_csv(P("numerics", "trace_blocks.csv"))
L = []
for (case, tr), d in bl.groupby(["case", "trace"], sort=False):
    pols = [p for p in d.policy.unique() if p != "Static, best for block"]
    for p in pols:
        dd = d[d.policy == p].sort_values("block")
        cname = {"GSM8K": "GSM8K", "six types h=1/30": "six types, $h=1/30$", "six types h=1/300": "six types, $h=1/300$"}[case]
        pname = p.replace("P-K", "P--K").replace("+ re-planning", "re-planned").replace("table", "table,")
        L.append(" & ".join([cname, tr, pname] + [sgn(v) for v in dd.gain]) + r" \\")
W("tab_ec_blocks.tex", L)
se = pd.read_csv(P("numerics", "trace_overhead_before_reasoning.csv"))
L = []
for p in ["Dynamic, committed", "Committed table + re-planning", "Revisable table + re-planning", "Idle-time rule", "Progress-aware optimum"]:
    cells = [p.replace("+ re-planning", "re-planned").replace("table", "table,")]
    for kd in KINDS:
        row = se[(se.policy == p) & (se.arrivals == kd)].iloc[0]; cells.append(pm(row.gain, row.gain_hw))
    L.append(" & ".join(cells) + r" \\")
W("tab_ec_overhead.tex", L)
ba = pd.read_csv(P("numerics", "batching_sensitivity.csv"))
W("tab_ec_batching.tex", [" & ".join([f"{r.lam:g}", f"{r.kappa:g}" if r.slots > 1 else "--", f"{int(r.slots)}", f0(r.b_static), f0(r.b1), cut_s(r.cutoff),
                                       f4(r.J_static), f4(r.J_dyn), f2(100 * (r.J_dyn - r.J_static))]) + r" \\" for _, r in ba.iterrows()])
log("tables written")
