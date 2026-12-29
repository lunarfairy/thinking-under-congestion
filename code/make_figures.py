# make_figures.py -- executed by run_all.py; draws Figures 1-4 with plain matplotlib.
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "legend.frameon": False,
                     "savefig.dpi": 400, "savefig.bbox": "tight", "xtick.direction": "out", "ytick.direction": "out",
                     "pdf.fonttype": 42, "ps.fonttype": 42})
def letter(ax, s, dx): ax.text(dx, 1.03, s, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")
COLS = ["#08306b", "#08519c", "#2171b5", "#4292c6", "#6baed6"]; MARKS = ["o", "s", "^", "D", "v"]; LAMS5 = [0.05, 0.1, 0.2, 0.3, 0.5]

def fig_policies():
    pol = pd.read_csv(P("numerics", "gsm8k_policies.csv"))
    fig, axes = plt.subplots(1, 3, figsize=(6.45, 2.65), sharey=True, layout="constrained")
    for i, lam in enumerate(LAMS5):
        axes[0].plot(pol.n[:8], pol[f"C_lam{lam}"][:8], marker=MARKS[i], color=COLS[i], lw=1.3, ms=3.6, label=f"$\\lambda$ = {lam}")
        axes[0].hlines(pol[f"static_C_lam{lam}"][0], 0.8, 8.2, colors=COLS[i], linestyles=(0, (3, 2)), lw=0.9)
        axes[1].plot(pol.n[:8], pol[f"R_lam{lam}"][:8], marker=MARKS[i], color=COLS[i], lw=1.3, ms=3.6)
        axes[1].hlines(pol[f"static_R_lam{lam}"][0], 0.8, 8.2, colors=COLS[i], linestyles=(0, (3, 2)), lw=0.9)
        thr = PR[(lam, 1.0)]["tabs"]["PA"][:8, 0]
        axes[2].plot(np.arange(1, 9), thr, marker=MARKS[i], color=COLS[i], lw=1.3, ms=3.6)
        axes[2].hlines(pol[f"static_C_lam{lam}"][0], 0.8, 8.2, colors=COLS[i], linestyles=(0, (3, 2)), lw=0.9)
    for ax, title in zip(axes, ["Committed (regime C)", "Revisable rate (regime R)", "Progress-aware stop (regime P)"]):
        ax.set_xlabel("Requests in system, $n$"); ax.set_title(title); ax.set_xticks(range(1, 9)); ax.set_xlim(0.6, 8.4)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6, zorder=0)
    axes[0].set_ylabel("Reasoning tokens")
    letter(axes[0], "a", -0.24); letter(axes[1], "b", -0.08); letter(axes[2], "c", -0.08)
    h1, l1 = axes[0].get_legend_handles_labels(); h1.append(Line2D([0], [0], color="#5f5f5f", ls=(0, (3, 2)), lw=0.9)); l1.append("best static budget")
    fig.legend(h1, l1, loc="outside lower center", ncols=6)
    return fig

def fig_frontier():
    fig, axes = plt.subplots(1, 2, figsize=(6.35, 2.75), sharey=True, layout="constrained")
    for ax, lam in zip(axes, [0.15, 0.3]):
        xmax = 14 if lam == 0.15 else 9
        s = front[(front.lam == lam) & (front.policy == "static") & (front.ET <= xmax)].sort_values("ET")
        dd = front[(front.lam == lam) & (front.policy == "dynamic") & (front.ET <= xmax)].sort_values("ET")
        ax.plot(s.ET, s.EA, color="#7f7f7f", lw=1.6, label="static budgets (any fixed $b$)")
        ax.plot(dd.ET, dd.EA, color="#08519c", lw=1.0, marker="o", ms=3.2, label="optimal committed budgets")
        d = GS[lam]
        ax.plot(d[("C_static", 0.0)]["ET"], d[("C_static", 0.0)]["EA"], marker="s", ms=6.5, mfc="white", mec="#4d4d4d", mew=1.3, ls="none", label="static optimum, $h$ = 1/30")
        ax.plot(d[("C", 0.0)]["ET"], d[("C", 0.0)]["EA"], marker="D", ms=6.5, mfc="white", mec="#08519c", mew=1.3, ls="none", label="dynamic optimum, $h$ = 1/30")
        ax.set_xlabel("Mean time in system (s)"); ax.set_title(f"$\\lambda$ = {lam} requests/s"); ax.set_xlim(0, xmax)
    axes[0].set_ylabel("Expected accuracy"); letter(axes[0], "a", -0.2); letter(axes[1], "b", -0.08)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    return fig

def fig_value():
    q = pdf[pdf.phi == 1.0].set_index("lam")
    g = pd.DataFrame(dict(lam=gsm.lam, committed=100 * (gsm.J_dyn - gsm.J_static), alone=100 * (gsm.J_alone - gsm.J_static),
                          prop=100 * (gsm.J_prop - gsm.J_static)))
    for key, col in [("crep", "J_C+trunc"), ("rrep", "J_R+trunc"), ("idle", "J_idle"), ("pa", "J_PA")]:
        g[key] = [100 * (q.loc[l, col] - q.loc[l, "J_static"]) for l in gsm.lam]
    nl = pd.read_csv(P("numerics", "noisy_labels.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.15), layout="constrained", gridspec_kw=dict(width_ratios=[1.35, 1]))
    spec = [("pa", "Progress-aware optimum", "#08306b", "-", "D"), ("idle", "Idle-time rule", "#08306b", (0, (3, 2)), "d"),
            ("rrep", "Revisable table, re-planned", "#2171b5", (0, (1, 1.5)), "v"), ("crep", "Committed table, re-planned", "#4292c6", (0, (3, 2)), "^"),
            ("committed", "Committed optimum", "#2171b5", "-", "o"), ("alone", "Alone rule", "#6baed6", (0, (3, 2)), "s"),
            ("prop", "Proportional rule", "#9e9e9e", "-", "x")]
    for key, lab, colr, ls, mk in spec:
        axes[0].plot(g.lam, g[key], color=colr, ls=ls, marker=mk, ms=3.8, lw=1.3, label=lab)
    axes[0].set_xlabel("Arrival rate $\\lambda$ (requests/s)"); axes[0].set_ylabel("Gain over best static (points)")
    axes[0].set_xlim(0, 0.53); axes[0].set_ylim(0, 6.6); axes[0].grid(axis="y", color="#e6e6e6", lw=0.6, zorder=0)
    axes[1].plot(nl.q, 100 * (nl.J_dyn - nl.J_static), color="#2171b5", marker="o", ms=4, lw=1.4)
    axes[1].set_xlabel("Type-label accuracy $q$"); axes[1].set_ylabel("Gain (points)"); axes[1].set_xlim(0.1, 1.04); axes[1].set_ylim(0, 0.32)
    axes[1].set_xticks([1 / 6, 0.4, 0.6, 0.8, 1.0]); axes[1].set_xticklabels(["1/6", "0.4", "0.6", "0.8", "1"])
    letter(axes[0], "a", -0.16); letter(axes[1], "b", -0.25)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    return fig

def fig_traces():
    kmark = {"Poisson": ("o", "#08306b"), "Azure conversation": ("s", "#4292c6"), "Azure code": ("^", "#7f7f7f")}
    ga = trs[(trs.case == "GSM8K") & (trs.lam == 0.3) & (trs.eta == 0.0)]
    gb = trs[(trs.case == "six types") & (trs.h > 0.01) & (trs.eta == 0.0)]
    panels = [(ga, ["Static, P-K optimum", "Proportional rule", "Proportional + cut-off", "Alone rule", "Alone + cut-off", "Dynamic, committed",
                    "Committed table + re-planning", "Revisable table + re-planning", "Idle-time rule", "Progress-aware optimum"],
               ["Static, P–K optimum", "Proportional rule", "Proportional + cut-off", "Alone rule", "Alone + cut-off", "Dynamic, committed",
                "Committed table, re-planned", "Revisable table, re-planned", "Idle-time rule", "Progress-aware optimum"], (-6, 7.5), "GSM8K, $\\lambda$ = 0.3, $h$ = 1/30"),
              (gb, ["Static, type-aware, rescaled", "Static, type-aware, P-K", "Static, type-blind, P-K", "Dynamic, committed",
                    "Committed table + re-planning", "Revisable table + re-planning", "Progress-aware optimum"],
               ["Static, rescaled P–K", "Static, type-aware P–K", "Static, type-blind P–K", "Dynamic, committed",
                "Committed table, re-planned", "Revisable table, re-planned", "Progress-aware optimum"], (-6, 3.0), "Six types, $\\lambda$ = 1, $h$ = 1/30")]
    fig, axes = plt.subplots(1, 2, figsize=(6.45, 3.6), layout="constrained")
    for ax, (d, pols, labs, xl, title) in zip(axes, panels):
        for i, p in enumerate(pols):
            for j, kd in enumerate(KINDS):
                row = d[(d.policy == p) & (d.arrivals == kd)].iloc[0]; y = len(pols) - 1 - i + (1 - j) * 0.24; mk, cl = kmark[kd]
                if row.gain < xl[0]:
                    ax.plot(xl[0] + 0.15, y, marker="<", color=cl, ms=5, ls="none")
                    ax.text(xl[0] + 0.45, y, f"{row.gain:.0f}".replace("-", "\u2212"), va="center", fontsize=7, color="#4d4d4d")
                else:
                    ax.errorbar(row.gain, y, xerr=row.gain_hw, marker=mk, color=cl, ms=4.2, ls="none", capsize=0, lw=1)
        ax.axvline(0, color="#4d4d4d", lw=0.8, zorder=0); ax.set_yticks(range(len(pols))); ax.set_yticklabels(labs[::-1])
        ax.set_xlim(*xl); ax.set_ylim(-0.6, len(pols) - 0.4); ax.set_xlabel("Gain vs. best static (points)"); ax.set_title(title)
        ax.grid(axis="x", color="#e6e6e6", lw=0.6, zorder=0)
    fig.legend(handles=[Line2D([0], [0], marker=kmark[k][0], color=kmark[k][1], ls="none", ms=5, label=k + " arrivals") for k in KINDS], loc="outside lower center", ncols=3)
    letter(axes[0], "a", -0.72); letter(axes[1], "b", -0.72)
    return fig

FIGS = {"fig1_policies.png": fig_policies, "fig2_frontier.png": fig_frontier, "fig3_value.png": fig_value, "fig4_traces.png": fig_traces}
if not globals().get("SKIP_FIG_SAVE", False):
    for fname, fn in FIGS.items():
        fig = fn(); fig.savefig(P("figures", fname)); plt.close(fig)
    log("figures written")
