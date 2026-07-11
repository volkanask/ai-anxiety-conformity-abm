# -*- coding: utf-8 -*-
"""
Study 2 analysis — Targeted Demographic Shock & Demographic Assortativity.

Inputs (produced by run_experiment_s2.py; this script runs NO simulation):
  data/processed/experiment_s2_results.csv  (90 runs x 1001 steps, aggregate metrics)
  data/processed/experiment_s2_agents.csv   (90 runs x 200 agents, final states + demographics)

Design: 2 (demographic_blocks) x 3 (shock_targeting: lowest_x / random / demographic)
        x 15 seeds. Within a (blocks, seed) pair the three targeting cells share the
        IDENTICAL warm-up (same seed, same network, same initial opinions) — therefore
        all targeting comparisons are WITHIN-SEED PAIRED differences.

Methodological rules (locked before analysis):
  * pre-shock baseline  = mean of mean_x over t in [90, 99]
  * stratum             = "calm" if pre < 0.5 else "anxious"  (ceiling-effect control)
  * basin (T=1000 horizon) = mean of mean_x over t in [901, 1000]; HIGH if >= 0.5
  * equilibrium F, BC, assortativity = same window t in [901, 1000]
  * 15 seeds/cell: means +/- SD, binomial SEs, discordant-pair counts — no ML,
    no data mining; purely descriptive secondary analysis.

Outputs:
  reports/tables/s2_*.csv           (run-level summary + all aggregate tables)
  reports/figures/s2_fig1..6 *.png  (300 dpi, English labels)
  console: numbers quoted in reports/analysis_s2_v1.md
"""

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
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

RUN_KEYS = ["demographic_blocks", "shock_targeting", "seed"]
TARGETINGS = ["lowest_x", "random", "demographic"]
EXPECTED_UNCAPPED_JUMP = 0.27 * 0.40  # share x magnitude if no clipping at x=1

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


def win_mean(g: pd.DataFrame, col: str, lo: int, hi: int) -> float:
    m = g["step"].between(lo, hi)
    return float(g.loc[m, col].mean())


def binom_se(p: float, n: int) -> float:
    return float(np.sqrt(p * (1 - p) / n)) if n > 0 else np.nan


# ----------------------------------------------------------------------------
# 1. Load + run-level summary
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
            eq_assort=win_mean(g, "assortativity", 901, 1000),
            pre_F=win_mean(g, "F", 90, 99),
            jump=x101 - x100,  # shock + 1 conformity step (same decomposition in all cells)
            early_maxBC=float(g.loc[early, "BC"].max()),
            early_maxstd=float(g.loc[early, "std_x"].max()),
            stratum="calm" if pre < 0.5 else "anxious",
            high=int(eq >= 0.5),
        )
    )
run = pd.DataFrame(rows)
run.to_csv(TAB_DIR / "s2_run_level_summary.csv", index=False)

# sanity: identical warm-up across targeting cells within (blocks, seed)
warm = run.pivot_table(index=["demographic_blocks", "seed"], columns="shock_targeting", values="pre_x")
warm_spread = float((warm.max(axis=1) - warm.min(axis=1)).max())
print(f"[sanity] max pre-shock mean_x spread across targeting cells (same blocks,seed): {warm_spread:.2e}")
print(f"[sanity] n runs = {len(run)} (expect 90)")

# ----------------------------------------------------------------------------
# 2. Q1 — cell-level P(high), overall and by pre-shock stratum
# ----------------------------------------------------------------------------
cell_rows = []
for (blocks, tgt), g in run.groupby(["demographic_blocks", "shock_targeting"]):
    for label, sub in [("all", g), ("calm", g[g.stratum == "calm"]), ("anxious", g[g.stratum == "anxious"])]:
        n = len(sub)
        p = sub["high"].mean() if n else np.nan
        cell_rows.append(
            dict(
                demographic_blocks=blocks,
                shock_targeting=tgt,
                stratum=label,
                n=n,
                n_high=int(sub["high"].sum()) if n else 0,
                p_high=p,
                se=binom_se(p, n) if n else np.nan,
                eq_x_mean=sub["eq_x"].mean(),
                eq_x_sd=sub["eq_x"].std(),
                eq_F_mean=sub["eq_F"].mean(),
                eq_F_sd=sub["eq_F"].std(),
            )
        )
cells = pd.DataFrame(cell_rows)
cells.to_csv(TAB_DIR / "s2_cell_phigh.csv", index=False)
print("\n=== Q1 cell table (P(high), eq_F) ===")
print(cells.round(3).to_string(index=False))

# paired within-seed deltas vs the 'random' reference cell
piv_hi = run.pivot_table(index=["demographic_blocks", "seed"], columns="shock_targeting", values="high")
piv_eq = run.pivot_table(index=["demographic_blocks", "seed"], columns="shock_targeting", values="eq_x")
strat = run.pivot_table(index=["demographic_blocks", "seed"], columns="shock_targeting", values="stratum", aggfunc="first")["random"]

paired = pd.DataFrame(
    {
        "stratum": strat,
        "d_high_dem_rand": piv_hi["demographic"] - piv_hi["random"],
        "d_high_low_rand": piv_hi["lowest_x"] - piv_hi["random"],
        "d_eq_dem_rand": piv_eq["demographic"] - piv_eq["random"],
        "d_eq_low_rand": piv_eq["lowest_x"] - piv_eq["random"],
        "d_eq_dem_low": piv_eq["demographic"] - piv_eq["lowest_x"],
    }
).reset_index()
paired.to_csv(TAB_DIR / "s2_paired_deltas.csv", index=False)


def paired_summary(df: pd.DataFrame, label: str) -> None:
    print(f"\n--- paired deltas ({label}, n={len(df)} seed-pairs) ---")
    for col in ["d_high_dem_rand", "d_high_low_rand", "d_eq_dem_rand", "d_eq_low_rand", "d_eq_dem_low"]:
        v = df[col].dropna()
        pos, neg, zero = int((v > 1e-9).sum()), int((v < -1e-9).sum()), int((v.abs() <= 1e-9).sum())
        print(f"{col:16s} mean={v.mean():+.3f} sd={v.std():.3f} (+{pos}/0:{zero}/-{neg})")


for blocks in [False, True]:
    sub = paired[paired.demographic_blocks == blocks]
    paired_summary(sub, f"blocks={blocks} ALL")
    paired_summary(sub[sub.stratum == "calm"], f"blocks={blocks} CALM")

# discordant triplets: how often does targeting change the basin at all?
tri = piv_hi.dropna()
tri_disc = (tri.nunique(axis=1) > 1).sum()
print(f"\n[triplets] basin outcome differs across targeting regimes in {tri_disc}/{len(tri)} (blocks,seed) triplets")
print(tri.assign(pattern=tri.apply(lambda r: f"L{int(r['lowest_x'])}R{int(r['random'])}D{int(r['demographic'])}", axis=1))
      .groupby(level=0)["pattern"].value_counts().to_string())

# ----------------------------------------------------------------------------
# 3. Q2 — within-run polarization + demographic cleavage (agents table)
# ----------------------------------------------------------------------------
print("\n=== Q2: eq_F by cell (Study 1 band ~0.07-0.09) ===")
print(run.groupby(["demographic_blocks", "shock_targeting"])["eq_F"].agg(["mean", "std", "max"]).round(4).to_string())

# cleavage indices per run from agent-level final states
def cleavage(g: pd.DataFrame) -> pd.Series:
    riskgap = g.loc[g.risk_pool, "x_final"].mean() - g.loc[~g.risk_pool, "x_final"].mean()
    edugap = g.loc[g.edu_class == "low_mid", "x_final"].mean() - g.loc[g.edu_class == "high", "x_final"].mean()
    shockgap = g.loc[g.shocked, "x_final"].mean() - g.loc[~g.shocked, "x_final"].mean()
    # eta^2 over the 6 demographic blocks (edu_class x cohort): between/total variance
    blk = g.groupby(["edu_class", "cohort"])["x_final"]
    grand = g["x_final"].mean()
    ss_between = (blk.count() * (blk.mean() - grand) ** 2).sum()
    ss_total = ((g["x_final"] - grand) ** 2).sum()
    return pd.Series(
        dict(
            risk_gap=riskgap,
            edu_gap=edugap,
            shock_gap=shockgap,
            eta2_blocks=ss_between / ss_total if ss_total > 0 else np.nan,
            sd_final=g["x_final"].std(),
        )
    )


cleav = ag.groupby(RUN_KEYS).apply(cleavage, include_groups=False).reset_index()
cleav = cleav.merge(run[RUN_KEYS + ["high", "stratum", "eq_x"]], on=RUN_KEYS)
cleav.to_csv(TAB_DIR / "s2_cleavage_index.csv", index=False)
print("\n=== Q2: cleavage indices (run means +/- SD) ===")
print(
    cleav.groupby(["demographic_blocks", "shock_targeting"])[["risk_gap", "edu_gap", "shock_gap", "eta2_blocks", "sd_final"]]
    .agg(["mean", "std"]).round(4).to_string()
)

# ----------------------------------------------------------------------------
# 4. Q3 — direct hit vs contagion vs untouched; subgroup P(high) at agent level
# ----------------------------------------------------------------------------
def exposure(r) -> str:
    if r.shocked:
        return "direct"
    return "risk-pool contagion" if r.risk_pool else "outside risk pool"


ag = ag.merge(run[RUN_KEYS + ["high", "stratum"]], on=RUN_KEYS)
ag["exposure"] = ag.apply(exposure, axis=1)
ag["basin"] = np.where(ag["high"] == 1, "HIGH basin", "LOW basin")

expo = (
    ag.groupby(["basin", "exposure"])["x_final"].agg(["count", "mean", "std", "median"]).round(4)
)
print("\n=== Q3: x_final by exposure category x run basin ===")
print(expo.to_string())
expo.to_csv(TAB_DIR / "s2_exposure_xfinal.csv")

# paired within-run: shocked-vs-unshocked mean gap
gap_by_run = cleav.groupby(["demographic_blocks", "shock_targeting"])["shock_gap"].agg(["mean", "std"])
print("\nshock_gap (mean x_final shocked - unshocked) by cell:")
print(gap_by_run.round(4).to_string())

sub_rows = []
for dim in ["edu_class", "cohort", "sex", "risk_pool", "exposure"]:
    for (basin, level), g in ag.groupby(["basin", dim]):
        p = (g["x_final"] >= 0.5).mean()
        sub_rows.append(dict(dimension=dim, level=str(level), basin=basin, n=len(g), p_high_agent=p))
    for level, g in ag.groupby(dim):
        p = (g["x_final"] >= 0.5).mean()
        sub_rows.append(dict(dimension=dim, level=str(level), basin="all", n=len(g), p_high_agent=p))
subg = pd.DataFrame(sub_rows)
subg.to_csv(TAB_DIR / "s2_subgroup_phigh.csv", index=False)
print("\n=== Q3: agent-level P(x_final >= 0.5) by subgroup (all runs) ===")
print(subg[subg.basin == "all"].round(3).to_string(index=False))

# ----------------------------------------------------------------------------
# 5. Q4 — realized shock jump (capping fingerprint) and basin outcome
# ----------------------------------------------------------------------------
print(f"\n=== Q4: realized mean_x jump at t=101 (uncapped direct-injection = {EXPECTED_UNCAPPED_JUMP:.3f}) ===")
print(run.groupby(["shock_targeting", "stratum"])["jump"].agg(["count", "mean", "std"]).round(4).to_string())

# paired within (blocks, seed): jump differences between regimes
piv_j = run.pivot_table(index=["demographic_blocks", "seed"], columns="shock_targeting", values="jump")
jd = pd.DataFrame(
    {
        "stratum": strat,
        "j_low_minus_rand": piv_j["lowest_x"] - piv_j["random"],
        "j_dem_minus_rand": piv_j["demographic"] - piv_j["random"],
    }
).reset_index()
print("\npaired jump deltas (all 30 pairs):")
print(jd[["j_low_minus_rand", "j_dem_minus_rand"]].agg(["mean", "std"]).round(4).to_string())
print("by stratum:")
print(jd.groupby("stratum")[["j_low_minus_rand", "j_dem_minus_rand"]].agg(["mean", "std"]).round(4).to_string())

# within-regime: does a smaller realized jump (more clipping => already-anxious hit)
# predict ending in the HIGH basin? calm-baseline runs only
print("\ncorr(jump, eq_x) within regime, CALM runs:")
for tgt in TARGETINGS:
    sub = run[(run.shock_targeting == tgt) & (run.stratum == "calm")]
    if len(sub) > 2:
        c = np.corrcoef(sub["jump"], sub["eq_x"])[0, 1]
        print(f"  {tgt:12s} n={len(sub):2d} corr={c:+.3f}  mean jump | high={sub.loc[sub.high==1,'jump'].mean():.4f} | low={sub.loc[sub.high==0,'jump'].mean():.4f}")

# early bimodality fingerprint
print("\nearly (t=101-130) max BC by regime x stratum:")
print(run.groupby(["shock_targeting", "stratum"])["early_maxBC"].agg(["mean", "std"]).round(3).to_string())

# ----------------------------------------------------------------------------
# FIGURES (English, 300 dpi, s2 prefix)
# ----------------------------------------------------------------------------
rng = np.random.default_rng(0)

# --- fig1: paired targeting effect on equilibrium mean_x -------------------
fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6), sharey=True)
for ax, blocks in zip(axes, [False, True]):
    sub = paired[paired.demographic_blocks == blocks]
    for i, (col, lab) in enumerate([("d_eq_dem_rand", "demographic − random"), ("d_eq_low_rand", "lowest_x − random")]):
        for _, r in sub.iterrows():
            x = i + (0.13 if r.stratum == "calm" else -0.13) + rng.uniform(-0.05, 0.05)
            ax.scatter(
                x, r[col],
                c="#2166AC" if r.stratum == "calm" else "#B2182B",
                s=28, alpha=0.85, edgecolors="none", zorder=3,
            )
        m_calm = sub.loc[sub.stratum == "calm", col].mean()
        m_anx = sub.loc[sub.stratum == "anxious", col].mean()
        ax.hlines(m_calm, i + 0.02, i + 0.26, colors="#2166AC", lw=2.5, zorder=4)
        ax.hlines(m_anx, i - 0.26, i - 0.02, colors="#B2182B", lw=2.5, zorder=4)
    ax.axhline(0, color="grey", lw=0.8, ls="--")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["demographic\n− random", "lowest_x\n− random"])
    ax.set_title(f"demographic_blocks = {blocks}")
axes[0].set_ylabel("Within-seed Δ equilibrium mean anxiety\n(t = 901–1000 window)")
h = [
    plt.Line2D([], [], marker="o", ls="", c="#2166AC", label="calm baseline (pre < 0.5)"),
    plt.Line2D([], [], marker="o", ls="", c="#B2182B", label="anxious baseline (pre ≥ 0.5)"),
]
axes[1].legend(handles=h, loc="lower right", frameon=False, fontsize=8)
fig.suptitle("Paired within-seed targeting effect (identical warm-up per pair)", y=1.02)
fig.tight_layout()
fig.savefig(FIG_DIR / "s2_fig1_paired_targeting_effect.png", bbox_inches="tight")
plt.close(fig)

# --- fig2: P(high) matrix with strata ---------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.0), gridspec_kw={"wspace": 0.12})
for k, (ax, lab) in enumerate(zip(axes, ["all", "calm", "anxious"])):
    sub = cells[cells.stratum == lab]
    mat = sub.pivot_table(index="demographic_blocks", columns="shock_targeting", values="p_high").reindex(columns=TARGETINGS)
    nmat = sub.pivot_table(index="demographic_blocks", columns="shock_targeting", values="n").reindex(columns=TARGETINGS)
    im = ax.imshow(mat.values, cmap="RdYlBu_r", vmin=0, vmax=1)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            p, n = mat.values[i, j], nmat.values[i, j]
            if not np.isnan(p):
                ax.text(j, i, f"{p:.2f}\n(n={int(n)})", ha="center", va="center", fontsize=8,
                        color="white" if (p > 0.75 or p < 0.25) else "black")
    ax.set_xticks(range(3))
    ax.set_xticklabels(TARGETINGS, fontsize=8, rotation=20, ha="right")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["blocks=False", "blocks=True"] if k == 0 else ["", ""], fontsize=8)
    ax.set_title({"all": "All runs", "calm": "Calm baseline (pre<0.5)", "anxious": "Anxious baseline (pre≥0.5)"}[lab], fontsize=9)
fig.colorbar(im, ax=axes, shrink=0.8, label="P(HIGH basin at T=1000)")
fig.suptitle("Basin occupancy P(high) by cell and pre-shock stratum", y=1.02)
fig.savefig(FIG_DIR / "s2_fig2_phigh_matrix.png", bbox_inches="tight")
plt.close(fig)

# --- fig3: risk-pool vs non-risk final anxiety (cleavage) -------------------
fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.8), sharey=True, sharex=True)
mean_by = ag.groupby(RUN_KEYS + ["risk_pool", "basin"])["x_final"].mean().unstack("risk_pool").reset_index()
for ax, blocks in zip(axes, [False, True]):
    sub = mean_by[mean_by.demographic_blocks == blocks]
    for tgt in TARGETINGS:
        s2 = sub[sub.shock_targeting == tgt]
        ax.scatter(s2[False], s2[True], c=C_TARGET[tgt], s=30, alpha=0.85, label=tgt, edgecolors="none")
    lims = [0, 1]
    ax.plot(lims, lims, color="grey", lw=0.8, ls="--")
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel("mean final anxiety — outside risk pool")
    ax.set_title(f"demographic_blocks = {blocks}")
axes[0].set_ylabel("mean final anxiety — risk pool")
axes[1].legend(frameon=False, fontsize=8, loc="upper left")
fig.suptitle("Risk-pool cleavage: per-run group means (diagonal = no cleavage)", y=1.02)
fig.tight_layout()
fig.savefig(FIG_DIR / "s2_fig3_riskpool_cleavage.png", bbox_inches="tight")
plt.close(fig)

# --- fig4: exposure category distributions ----------------------------------
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6), sharey=True)
order = ["direct", "risk-pool contagion", "outside risk pool"]
for ax, basin in zip(axes, ["LOW basin", "HIGH basin"]):
    data = [ag.loc[(ag.basin == basin) & (ag.exposure == e), "x_final"].values for e in order]
    vp = ax.violinplot(data, showmedians=True, widths=0.8)
    for body, col in zip(vp["bodies"], ["#B2182B", "#EF8A62", "#67A9CF"]):
        body.set_facecolor(col); body.set_alpha(0.7)
    for part in ["cmedians", "cmins", "cmaxes", "cbars"]:
        vp[part].set_color("black"); vp[part].set_linewidth(0.8)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["direct hit\n(shocked)", "risk pool,\nnot hit", "outside\nrisk pool"], fontsize=8)
    ax.set_title(f"Runs ending in {basin}")
    ax.axhline(0.5, color="grey", lw=0.8, ls="--")
axes[0].set_ylabel("final anxiety $x_i$ (t = 1000)")
fig.suptitle("Direct shock vs contagion: final anxiety by exposure category", y=1.02)
fig.tight_layout()
fig.savefig(FIG_DIR / "s2_fig4_exposure_distributions.png", bbox_inches="tight")
plt.close(fig)

# --- fig5: subgroup P(high) bars --------------------------------------------
dims = [("edu_class", ["low_mid", "high"]), ("cohort", ["18-29", "30-49", "50+"]),
        ("sex", ["1", "2"]), ("risk_pool", ["True", "False"])]
labels_map = {"1": "male", "2": "female", "True": "risk pool", "False": "not in pool",
              "low_mid": "ISCED ≤3", "high": "ISCED ≥6", "18-29": "18–29", "30-49": "30–49", "50+": "50+"}
fig, ax = plt.subplots(figsize=(8.6, 3.4))
xpos, ticklab = [], []
x = 0
for dim, levels in dims:
    for lev in levels:
        row_all = subg[(subg.dimension == dim) & (subg.level == lev) & (subg.basin == "all")]
        row_hi = subg[(subg.dimension == dim) & (subg.level == lev) & (subg.basin == "HIGH basin")]
        row_lo = subg[(subg.dimension == dim) & (subg.level == lev) & (subg.basin == "LOW basin")]
        ax.bar(x - 0.27, row_lo.p_high_agent.iloc[0], width=0.25, color="#67A9CF", label="LOW-basin runs" if x == 0 else None)
        ax.bar(x, row_all.p_high_agent.iloc[0], width=0.25, color="#888888", label="all runs" if x == 0 else None)
        ax.bar(x + 0.27, row_hi.p_high_agent.iloc[0], width=0.25, color="#B2182B", label="HIGH-basin runs" if x == 0 else None)
        xpos.append(x); ticklab.append(labels_map.get(lev, lev))
        x += 1
    x += 0.6
ax.set_xticks(xpos); ax.set_xticklabels(ticklab, fontsize=8)
for xc, lab in zip([0.5, 3.0, 6.1, 8.7], ["education", "age cohort", "sex", "risk pool"]):
    ax.text(xc, 1.06, lab, ha="center", fontsize=9, transform=ax.get_xaxis_transform())
ax.set_ylabel("share of agents with $x_{final}$ ≥ 0.5")
ax.set_ylim(0, 1.02)
fig.legend(frameon=False, fontsize=8, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
fig.suptitle("Who pays the bill? Agent-level anxiety incidence by subgroup", y=1.06)
fig.tight_layout()
fig.savefig(FIG_DIR / "s2_fig5_subgroup_phigh.png", bbox_inches="tight")
plt.close(fig)

# --- fig6: Q4 — realized shock jump and basin outcome ------------------------
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6))
ax = axes[0]
for i, tgt in enumerate(TARGETINGS):
    sub = run[run.shock_targeting == tgt]
    for strv, col in [("calm", "#2166AC"), ("anxious", "#B2182B")]:
        v = sub.loc[sub.stratum == strv, "jump"]
        ax.scatter(np.full(len(v), i) + rng.uniform(-0.12, 0.12, len(v)) + (0.18 if strv == "calm" else -0.18),
                   v, c=col, s=22, alpha=0.8, edgecolors="none")
ax.axhline(EXPECTED_UNCAPPED_JUMP, color="black", lw=1, ls=":", label=f"uncapped injection = {EXPECTED_UNCAPPED_JUMP:.3f}")
ax.set_xticks(range(3)); ax.set_xticklabels(TARGETINGS)
ax.set_ylabel("Δ mean_x at shock step (t=101 − t=100)")
ax.set_title("Realized shock jump (clipping fingerprint)")
ax.legend(frameon=False, fontsize=8)
ax = axes[1]
for tgt in TARGETINGS:
    sub = run[(run.shock_targeting == tgt) & (run.stratum == "calm")]
    ax.scatter(sub["jump"], sub["eq_x"], c=C_TARGET[tgt], s=30, alpha=0.85, label=tgt, edgecolors="none")
ax.axhline(0.5, color="grey", lw=0.8, ls="--")
ax.set_xlabel("realized shock jump")
ax.set_ylabel("equilibrium mean anxiety (t=901–1000)")
ax.set_title("Calm-baseline runs: jump vs basin outcome")
ax.legend(frameon=False, fontsize=8)
fig.suptitle("Q4 — does hitting already-anxious agents change the basin lottery?", y=1.02)
fig.tight_layout()
fig.savefig(FIG_DIR / "s2_fig6_shock_jump_q4.png", bbox_inches="tight")
plt.close(fig)

print("\n[done] tables ->", TAB_DIR)
print("[done] figures ->", FIG_DIR)
