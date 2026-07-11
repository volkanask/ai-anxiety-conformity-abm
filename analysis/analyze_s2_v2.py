# -*- coding: utf-8 -*-
"""
Study 2 analysis v2 — strengthened calm-baseline ensemble (Option A run).

Data (verified upstream; this script runs NO simulation):
  data/processed/experiment_s2_results.csv : 210 runs = 6 cells x 35 seeds x 1001 steps
      seeds 0-14  : original grid (mixed warm-up baselines)
      seeds >= 15 : calm-screened via scan_basins.py (warm-up ends calm, pre < 0.5);
                    calm seed lists differ between the two block structures.
  data/processed/experiment_s2_agents.csv  : 42,000 rows (210 runs x 200 agents)

Purpose: DEFINITIVE verdict on the main hypothesis
  H1: P(high | demographic targeting) > P(high | random targeting),
      stronger when demographic_blocks=True.
with the calm-baseline stratum now at ~25 runs/cell. All targeting contrasts are
within-seed PAIRED (identical warm-up across the three targeting arms).

Statistics used: paired mean differences with normal-approx 95% CIs, exact
binomial sign tests (McNemar on discordant pairs), and the "minimum excludable
effect" |dP| bound for referee-proof null reporting. Descriptive only — no ML.

Outputs: reports/tables/s2v2_*.csv, reports/figures/s2v2_fig*.png (300 dpi),
console numbers quoted in reports/analysis_s2_v2.md.
"""

from math import comb
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS_CSV = ROOT / "data" / "processed" / "experiment_s2_results.csv"
AGENTS_CSV = ROOT / "data" / "processed" / "experiment_s2_agents.csv"
FIG_DIR = ROOT / "reports" / "figures"
TAB_DIR = ROOT / "reports" / "tables"

RUN_KEYS = ["demographic_blocks", "shock_targeting", "seed"]
TARGETINGS = ["lowest_x", "random", "demographic"]
UNCAPPED_JUMP = 0.27 * 0.40  # additive shock, share x magnitude, no clipping

plt.rcParams.update(
    {
        "figure.dpi": 100,
        "savefig.dpi": 300,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
C_TARGET = {"lowest_x": "#4C72B0", "random": "#DD8452", "demographic": "#55A868"}


def win_mean(g, col, lo, hi):
    return float(g.loc[g["step"].between(lo, hi), col].mean())


def binom_se(p, n):
    return float(np.sqrt(p * (1 - p) / n)) if n > 0 else np.nan


def sign_test_p(pos, neg):
    """Exact two-sided binomial sign test on discordant pairs."""
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    p = sum(comb(n, i) for i in range(0, k + 1)) / 2**n
    return min(1.0, 2 * p)


def mean_ci(v, z=1.96):
    v = np.asarray(v, dtype=float)
    m = v.mean()
    se = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
    return m, m - z * se, m + z * se


# ----------------------------------------------------------------------------
# 1. Run-level summary
# ----------------------------------------------------------------------------
res = pd.read_csv(RESULTS_CSV)
ag = pd.read_csv(AGENTS_CSV)

rows = []
for keys, g in res.groupby(RUN_KEYS):
    g = g.sort_values("step")
    pre = win_mean(g, "mean_x", 90, 99)
    eq = win_mean(g, "mean_x", 901, 1000)
    x100 = float(g.loc[g["step"] == 100, "mean_x"].iloc[0])
    x101 = float(g.loc[g["step"] == 101, "mean_x"].iloc[0])
    early = g["step"].between(101, 130)
    rows.append(
        dict(
            zip(RUN_KEYS, keys),
            pre_x=pre,
            eq_x=eq,
            eq_F=win_mean(g, "F", 901, 1000),
            eq_BC=win_mean(g, "BC", 901, 1000),
            eq_std=win_mean(g, "std_x", 901, 1000),
            drift=abs(win_mean(g, "mean_x", 901, 1000) - win_mean(g, "mean_x", 801, 900)),
            jump=x101 - x100,
            early_maxBC=float(g.loc[early, "BC"].max()),
            early_maxstd=float(g.loc[early, "std_x"].max()),
            stratum="calm" if pre < 0.5 else "anxious",
            cohort_src="original" if keys[2] < 15 else "screened",
            high=int(eq >= 0.5),
        )
    )
run = pd.DataFrame(rows)
run.to_csv(TAB_DIR / "s2v2_run_level_summary.csv", index=False)

print(f"[sanity] n runs = {len(run)} (expect 210)")
warm = run.pivot_table(index=["demographic_blocks", "seed"], columns="shock_targeting", values="pre_x")
print(f"[sanity] max warm-up spread across targeting arms: {(warm.max(1)-warm.min(1)).max():.2e}")
scr = run[run.cohort_src == "screened"]
print(f"[sanity] screened runs: {len(scr)}; all calm? {(scr.stratum=='calm').all()} "
      f"(pre_x max = {scr.pre_x.max():.3f})")
calm = run[run.stratum == "calm"]
print("calm runs per cell:")
print(calm.groupby(["demographic_blocks", "shock_targeting"]).size().to_string())
print(f"stationarity: share |drift|<0.05 = {(run.drift<0.05).mean():.3f}, "
      f"median {run.drift.median():.3f}, max {run.drift.max():.3f}")

# ----------------------------------------------------------------------------
# 2. MAIN QUESTION — calm-baseline P(high) + paired verdict
# ----------------------------------------------------------------------------
cell_rows = []
for (blocks, tgt), g in run.groupby(["demographic_blocks", "shock_targeting"]):
    for label, sub in [("all", g), ("calm", g[g.stratum == "calm"]), ("anxious", g[g.stratum == "anxious"])]:
        n = len(sub)
        p = sub.high.mean() if n else np.nan
        cell_rows.append(
            dict(demographic_blocks=blocks, shock_targeting=tgt, stratum=label, n=n,
                 n_high=int(sub.high.sum()), p_high=p, se=binom_se(p, n),
                 eq_x_mean=sub.eq_x.mean(), eq_x_sd=sub.eq_x.std(),
                 eq_F_mean=sub.eq_F.mean(), eq_F_sd=sub.eq_F.std())
        )
cells = pd.DataFrame(cell_rows)
cells.to_csv(TAB_DIR / "s2v2_cell_phigh.csv", index=False)
print("\n=== cell-level P(high) (calm stratum) ===")
print(cells[cells.stratum == "calm"].round(3).to_string(index=False))
print("\n=== cell-level P(high) (anxious stratum, original seeds only) ===")
print(cells[cells.stratum == "anxious"].round(3).to_string(index=False))

# paired within-seed contrasts, calm stratum
piv_hi = run.pivot_table(index=["demographic_blocks", "seed"], columns="shock_targeting", values="high")
piv_eq = run.pivot_table(index=["demographic_blocks", "seed"], columns="shock_targeting", values="eq_x")
piv_str = run.pivot_table(index=["demographic_blocks", "seed"], columns="shock_targeting",
                          values="stratum", aggfunc="first")["random"]
CONTRASTS = [("demographic", "random"), ("lowest_x", "random"), ("demographic", "lowest_x")]

verdict_rows = []
print("\n=== PAIRED VERDICT — calm stratum (within-seed triplets) ===")
for scope, mask in [
    ("blocks=False", (piv_str == "calm") & (piv_hi.index.get_level_values(0) == False)),
    ("blocks=True", (piv_str == "calm") & (piv_hi.index.get_level_values(0) == True)),
    ("pooled", piv_str == "calm"),
]:
    hi, eqx = piv_hi[mask], piv_eq[mask]
    for a, b in CONTRASTS:
        d = (hi[a] - hi[b]).dropna()
        pos, neg = int((d > 0).sum()), int((d < 0).sum())
        m, lo_ci, hi_ci = mean_ci(d)
        de = (eqx[a] - eqx[b]).dropna()
        me, loe, hie = mean_ci(de)
        p_sign = sign_test_p(pos, neg)
        verdict_rows.append(
            dict(scope=scope, contrast=f"{a}-{b}", n_pairs=len(d), disc_pos=pos, disc_neg=neg,
                 dP=m, dP_lo=lo_ci, dP_hi=hi_ci, sign_p=p_sign,
                 d_eqx=me, d_eqx_lo=loe, d_eqx_hi=hie)
        )
        print(f"{scope:12s} {a:12s}-{b:8s} n={len(d):2d} dP={m:+.3f} [{lo_ci:+.3f},{hi_ci:+.3f}] "
              f"disc +{pos}/-{neg} sign-p={p_sign:.3f} | d_eqx={me:+.3f} [{loe:+.3f},{hie:+.3f}]")
verdict = pd.DataFrame(verdict_rows)
verdict.to_csv(TAB_DIR / "s2v2_paired_verdict.csv", index=False)

# blocks x targeting interaction (difference-in-differences on paired deltas)
print("\n=== blocks x targeting interaction (calm, dem-random) ===")
d_false = (piv_hi["demographic"] - piv_hi["random"])[(piv_str == "calm") & (piv_hi.index.get_level_values(0) == False)].dropna()
d_true = (piv_hi["demographic"] - piv_hi["random"])[(piv_str == "calm") & (piv_hi.index.get_level_values(0) == True)].dropna()
did = d_true.mean() - d_false.mean()
se_did = np.sqrt(d_true.var(ddof=1) / len(d_true) + d_false.var(ddof=1) / len(d_false))
print(f"DiD = {did:+.3f} +/- {1.96*se_did:.3f} (95% CI [{did-1.96*se_did:+.3f},{did+1.96*se_did:+.3f}])")

# anxious stratum check (original seeds only)
print("\n=== paired contrasts, anxious stratum (n=10 pairs/blocks) ===")
for a, b in CONTRASTS:
    d = (piv_hi[a] - piv_hi[b])[piv_str == "anxious"].dropna()
    m, lo_ci, hi_ci = mean_ci(d)
    print(f"{a:12s}-{b:8s} n={len(d):2d} dP={m:+.3f} [{lo_ci:+.3f},{hi_ci:+.3f}] "
          f"disc +{int((d>0).sum())}/-{int((d<0).sum())}")

# ----------------------------------------------------------------------------
# 3. Cleavage + individual trace, CALM stratum re-test
# ----------------------------------------------------------------------------
ag = ag.merge(run[RUN_KEYS + ["high", "stratum", "cohort_src"]], on=RUN_KEYS)


def cleavage(g):
    riskgap = g.loc[g.risk_pool, "x_final"].mean() - g.loc[~g.risk_pool, "x_final"].mean()
    edugap = g.loc[g.edu_class == "low_mid", "x_final"].mean() - g.loc[g.edu_class == "high", "x_final"].mean()
    shockgap = g.loc[g.shocked, "x_final"].mean() - g.loc[~g.shocked, "x_final"].mean()
    blk = g.groupby(["edu_class", "cohort"])["x_final"]
    grand = g["x_final"].mean()
    ss_b = (blk.count() * (blk.mean() - grand) ** 2).sum()
    ss_t = ((g["x_final"] - grand) ** 2).sum()
    return pd.Series(
        dict(risk_gap=riskgap, edu_gap=edugap, shock_gap=shockgap,
             eta2_blocks=ss_b / ss_t if ss_t > 0 else np.nan,
             shocked_beta=g.loc[g.shocked, "beta"].mean(),
             shocked_riskshare=g.loc[g.shocked, "risk_pool"].mean(),
             shocked_lowedu=(g.loc[g.shocked, "edu_class"] == "low_mid").mean())
    )


cleav = ag.groupby(RUN_KEYS).apply(cleavage, include_groups=False).reset_index()
cleav = cleav.merge(run, on=RUN_KEYS)
cleav.to_csv(TAB_DIR / "s2v2_cleavage_index.csv", index=False)

print("\n=== cleavage indices, CALM stratum only (mean +/- SD across runs) ===")
cc = cleav[cleav.stratum == "calm"]
print(cc.groupby(["demographic_blocks", "shock_targeting"])[["risk_gap", "edu_gap", "shock_gap", "eta2_blocks"]]
      .agg(["mean", "std"]).round(4).to_string())
print("\ncalm stratum, by basin outcome:")
print(cc.groupby("high")[["risk_gap", "edu_gap", "shock_gap", "eta2_blocks"]].agg(["mean", "std"]).round(4).to_string())

# exposure-category distributions within calm-HIGH runs (did the hit trigger-crew stay high?)
calm_hi = ag[(ag.stratum == "calm") & (ag.high == 1)]
calm_lo = ag[(ag.stratum == "calm") & (ag.high == 0)]


def expo_stats(df, lab):
    df = df.copy()
    df["exposure"] = np.where(df.shocked, "direct", np.where(df.risk_pool, "contagion", "outside"))
    t = df.groupby("exposure")["x_final"].agg(["count", "mean", "std"]).round(4)
    print(f"\nx_final by exposure — calm-baseline runs ending {lab}:")
    print(t.to_string())
    return t


t_hi = expo_stats(calm_hi, "HIGH")
t_lo = expo_stats(calm_lo, "LOW")
pd.concat([t_hi.assign(basin="HIGH"), t_lo.assign(basin="LOW")]).to_csv(TAB_DIR / "s2v2_exposure_calm.csv")

# ----------------------------------------------------------------------------
# 4. Calm -> HIGH transitions: what predicts flipping the basin?
# ----------------------------------------------------------------------------
print("\n=== calm-baseline runs: HIGH vs LOW predictors (shock-time features) ===")
feat = ["pre_x", "jump", "early_maxBC", "early_maxstd", "shocked_beta", "shocked_riskshare", "shocked_lowedu"]
cmp_tab = cc.groupby("high")[feat].agg(["mean", "std"]).round(4)
print(cmp_tab.to_string())
cmp_tab.to_csv(TAB_DIR / "s2v2_calm_transition_predictors.csv")
print("\npoint-biserial corr with HIGH (calm runs, pooled n=%d):" % len(cc))
for f in feat:
    sub = cc[[f, "high"]].dropna()
    c = np.corrcoef(sub[f], sub.high)[0, 1]
    print(f"  {f:18s} r = {c:+.3f}")
print("\nby regime, corr(jump, high) among calm runs:")
for tgt in TARGETINGS:
    sub = cc[cc.shock_targeting == tgt]
    c = np.corrcoef(sub.jump, sub.high)[0, 1]
    print(f"  {tgt:12s} n={len(sub):2d} r={c:+.3f}  mean jump | high={sub.loc[sub.high==1,'jump'].mean():.4f} "
          f"| low={sub.loc[sub.high==0,'jump'].mean():.4f}")

# ----------------------------------------------------------------------------
# 5. Q4 extended — clipping fingerprint with n~35 calm runs per regime
# ----------------------------------------------------------------------------
print("\n=== Q4: realized jump by regime, calm stratum ===")
print(cc.groupby("shock_targeting")["jump"].agg(["count", "mean", "std"]).round(4).to_string())
piv_j = run.pivot_table(index=["demographic_blocks", "seed"], columns="shock_targeting", values="jump")
jl = (piv_j["lowest_x"] - piv_j["random"])[piv_str == "calm"].dropna()
jd = (piv_j["demographic"] - piv_j["random"])[piv_str == "calm"].dropna()
for lab, v in [("lowest_x - random", jl), ("demographic - random", jd)]:
    m, lo, hi = mean_ci(v)
    print(f"paired jump {lab:22s}: {m:+.4f} [{lo:+.4f},{hi:+.4f}] n={len(v)}")
print("\nP(high) by within-regime jump tercile (calm runs):")
for tgt in TARGETINGS:
    sub = cc[cc.shock_targeting == tgt].copy()
    sub["terc"] = pd.qcut(sub["jump"], 3, labels=["low", "mid", "high_j"])
    t = sub.groupby("terc", observed=True)["high"].agg(["count", "mean"]).round(3)
    print(f"  {tgt}: " + " | ".join(f"{i}: {r['mean']:.2f} (n={int(r['count'])})" for i, r in t.iterrows()))

# ----------------------------------------------------------------------------
# FIGURES
# ----------------------------------------------------------------------------
rng = np.random.default_rng(1)

# fig1 — calm-stratum P(high) with 95% binomial CI, by cell
fig, ax = plt.subplots(figsize=(7.2, 3.8))
xbase = {False: 0, True: 4}
for blocks in [False, True]:
    for i, tgt in enumerate(TARGETINGS):
        row = cells[(cells.demographic_blocks == blocks) & (cells.shock_targeting == tgt) & (cells.stratum == "calm")].iloc[0]
        x = xbase[blocks] + i
        ax.bar(x, row.p_high, width=0.7, color=C_TARGET[tgt], alpha=0.85)
        ax.errorbar(x, row.p_high, yerr=1.96 * row.se, color="black", capsize=3, lw=1)
        ax.text(x, 0.02, f"{int(row.n_high)}/{int(row.n)}", ha="center", fontsize=8, color="black")
ax.set_xticks([0, 1, 2, 4, 5, 6])
ax.set_xticklabels(TARGETINGS * 2, rotation=20, ha="right", fontsize=8)
ax.text(1, 1.02, "demographic_blocks = False", ha="center", transform=ax.get_xaxis_transform())
ax.text(5, 1.02, "demographic_blocks = True", ha="center", transform=ax.get_xaxis_transform())
ax.set_ylabel("P(HIGH basin at T=1000)  —  calm baseline")
ax.set_ylim(0, 0.75)
fig.suptitle("Strengthened calm-baseline ensemble (~25 runs/cell): targeting does not move P(high)", y=1.04)
fig.tight_layout()
fig.savefig(FIG_DIR / "s2v2_fig1_calm_phigh_ci.png", bbox_inches="tight")
plt.close(fig)

# fig2 — paired delta forest plot (calm): dP with CI per scope/contrast
fig, ax = plt.subplots(figsize=(7.2, 4.2))
ypos = 0
ylabels = []
for scope in ["blocks=False", "blocks=True", "pooled"]:
    for a, b in CONTRASTS:
        r = verdict[(verdict.scope == scope) & (verdict.contrast == f"{a}-{b}")].iloc[0]
        col = "#2166AC" if scope == "pooled" else "#888888"
        ax.errorbar(r.dP, ypos, xerr=[[r.dP - r.dP_lo], [r.dP_hi - r.dP]], fmt="o",
                    color=col, capsize=3, ms=5)
        ax.text(0.62, ypos, f"+{int(r.disc_pos)}/-{int(r.disc_neg)}, p={r.sign_p:.2f}", fontsize=7.5, va="center")
        ylabels.append(f"{scope}: {a} − {b} (n={int(r.n_pairs)})")
        ypos += 1
    ypos += 0.5
ax.axvline(0, color="grey", lw=0.8, ls="--")
ax.set_yticks([i + (0.5 if i >= 6.5 else 0) for i in [0, 1, 2, 3.5, 4.5, 5.5, 7, 8, 9]][:len(ylabels)])
ax.set_yticks(np.array([0, 1, 2, 3.5, 4.5, 5.5, 7, 8, 9]))
ax.set_yticklabels(ylabels, fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("paired ΔP(HIGH) within seed, 95% CI\n(annotations: discordant pairs, sign-test p)")
ax.set_xlim(-0.62, 0.95)
fig.suptitle("Definitive paired verdict — calm baseline stratum", y=0.98)
fig.tight_layout()
fig.savefig(FIG_DIR / "s2v2_fig2_paired_forest.png", bbox_inches="tight")
plt.close(fig)

# fig3 — jump vs equilibrium outcome, calm runs, big n
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8))
ax = axes[0]
for i, tgt in enumerate(TARGETINGS):
    v = cc[cc.shock_targeting == tgt]["jump"]
    ax.scatter(np.full(len(v), i) + rng.uniform(-0.18, 0.18, len(v)), v,
               c=C_TARGET[tgt], s=20, alpha=0.75, edgecolors="none")
ax.axhline(UNCAPPED_JUMP, color="black", lw=1, ls=":", label=f"uncapped injection = {UNCAPPED_JUMP:.3f}")
ax.set_xticks(range(3)); ax.set_xticklabels(TARGETINGS)
ax.set_ylabel("Δ mean_x at shock step")
ax.set_title("Realized shock jump — calm runs")
ax.legend(frameon=False, fontsize=8)
ax = axes[1]
for tgt in TARGETINGS:
    sub = cc[cc.shock_targeting == tgt]
    ax.scatter(sub["jump"], sub["eq_x"], c=C_TARGET[tgt], s=22, alpha=0.8, label=tgt, edgecolors="none")
ax.axhline(0.5, color="grey", lw=0.8, ls="--")
ax.set_xlabel("realized shock jump")
ax.set_ylabel("equilibrium mean anxiety")
ax.set_title("Jump vs basin outcome (calm, n=%d)" % len(cc))
ax.legend(frameon=False, fontsize=8)
fig.suptitle("Q4 extended: net injection differs ~2x across regimes; outcome barely responds", y=1.03)
fig.tight_layout()
fig.savefig(FIG_DIR / "s2v2_fig3_jump_outcome.png", bbox_inches="tight")
plt.close(fig)

# fig4 — calm->HIGH transition predictors (jump and pre_x, split by outcome)
fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.4))
for ax, f, lab in zip(axes, ["pre_x", "jump", "early_maxBC"],
                      ["pre-shock mean anxiety", "realized shock jump", "early max bimodality (BC)"]):
    for h, col, plab in [(0, "#67A9CF", "stayed LOW"), (1, "#B2182B", "flipped HIGH")]:
        v = cc.loc[cc.high == h, f]
        ax.scatter(rng.uniform(-0.15, 0.15, len(v)) + h, v, c=col, s=18, alpha=0.7,
                   edgecolors="none", label=plab if f == "pre_x" else None)
        ax.hlines(v.mean(), h - 0.22, h + 0.22, colors=col, lw=2.2)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["LOW", "HIGH"])
    ax.set_title(lab, fontsize=9)
axes[0].set_ylabel("value")
axes[0].legend(frameon=False, fontsize=8)
fig.suptitle("Calm-baseline runs: what distinguishes the %d/%d that flipped HIGH?" %
             (int(cc.high.sum()), len(cc)), y=1.03)
fig.tight_layout()
fig.savefig(FIG_DIR / "s2v2_fig4_transition_predictors.png", bbox_inches="tight")
plt.close(fig)

# fig5 — cleavage + individual trace in calm stratum
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6))
ax = axes[0]
for h, col, lab in [(0, "#67A9CF", "stayed LOW"), (1, "#B2182B", "flipped HIGH")]:
    sub = cc[cc.high == h]
    ax.scatter(sub["risk_gap"], sub["shock_gap"], c=col, s=24, alpha=0.8, label=lab, edgecolors="none")
ax.axhline(0, color="grey", lw=0.8, ls="--"); ax.axvline(0, color="grey", lw=0.8, ls="--")
ax.set_xlabel("risk_gap (risk pool − outside, final x)")
ax.set_ylabel("shock_gap (shocked − unshocked, final x)")
ax.set_title("Per-run cleavage indices — calm runs")
ax.legend(frameon=False, fontsize=8)
ax = axes[1]
order = ["direct", "contagion", "outside"]
data = []
for h in [0, 1]:
    df = ag[(ag.stratum == "calm") & (ag.high == h)].copy()
    df["exposure"] = np.where(df.shocked, "direct", np.where(df.risk_pool, "contagion", "outside"))
    data.append([df.loc[df.exposure == e, "x_final"].values for e in order])
pos_lo = [1, 2, 3]
pos_hi = [4.6, 5.6, 6.6]
for pos, dat, col in [(pos_lo, data[0], "#67A9CF"), (pos_hi, data[1], "#B2182B")]:
    vp = ax.violinplot(dat, positions=pos, showmedians=True, widths=0.75)
    for body in vp["bodies"]:
        body.set_facecolor(col); body.set_alpha(0.65)
    for part in ["cmedians", "cmins", "cmaxes", "cbars"]:
        vp[part].set_color("black"); vp[part].set_linewidth(0.7)
ax.axhline(0.5, color="grey", lw=0.8, ls="--")
ax.set_xticks(pos_lo + pos_hi)
ax.set_xticklabels(["direct", "contag.", "outside"] * 2, fontsize=8)
from matplotlib.patches import Patch

ax.legend(handles=[Patch(facecolor="#67A9CF", alpha=0.65, label="stayed LOW"),
                   Patch(facecolor="#B2182B", alpha=0.65, label="flipped HIGH")],
          frameon=False, fontsize=8, loc="center right")
ax.set_ylabel("final anxiety $x_i$")
ax.set_title("Exposure distributions — calm runs")
fig.suptitle("No demographic cleavage, no individual trace — calm stratum re-test", y=1.05)
fig.tight_layout()
fig.savefig(FIG_DIR / "s2v2_fig5_calm_cleavage.png", bbox_inches="tight")
plt.close(fig)

print("\n[done] tables -> s2v2_*, figures -> s2v2_fig1..5")
