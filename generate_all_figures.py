# =============================================================================
# ARAŞTIRMACI NOTU: Bu script SİMÜLASYON DEĞİL — yalnızca mevcut CSV çıktılarını
# okuyup dergi kalitesinde figürler üretir. Araştırmacı (Volkan Aşkun) kendi
# makinesinde çalıştırır. Model kodu import edilmez, hiçbir koşu yapılmaz.
#
# Kullanım:
#     python generate_all_figures.py
#     python generate_all_figures.py --fmt pdf      # PDF olarak da kaydet
#
# Bağımlılıklar: numpy, pandas, matplotlib  (seaborn OPSİYONEL — varsa stil için
# kullanılır, yoksa saf matplotlib'e düşülür). scipy GEREKMEZ (Wilson GA elle).
# =============================================================================

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # başsız (headless) kayıt
import matplotlib.pyplot as plt

# --- Opsiyonel seaborn: yoksa devam et ------------------------------------
try:
    import seaborn as sns  # noqa: F401
    _HAS_SNS = True
except Exception:
    _HAS_SNS = False

# ---------------------------------------------------------------------------
# Yollar ve sabitler
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed"
FIGDIR = ROOT / "reports" / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)

SHOCK_STEP = 100          # şok t=100'de (ateşleme çağrısı 101)
BASIN_THRESHOLD = 0.5     # eq_mean_x >= 0.5 -> "anxious/HIGH" havza
PRE_WINDOW = (90, 99)     # şok öncesi baseline penceresi
EQ_WINDOW = (901, 1000)   # T=1000 için denge (son 100 adım) penceresi
EQ_WINDOW_T3000 = (2901, 3000)

# Renk körü dostu palet (Wong 2011)
C_CALM = "#0072B2"    # mavi  — sakin havza / control
C_ANX = "#D55E00"     # turuncu-kırmızı — kaygılı havza / inverted
C_NEUT = "#999999"    # gri   — nötr / shuffled
C_ACCENT = "#009E73"  # yeşil — vurgu / referans eğri

# ---------------------------------------------------------------------------
# Dergi kalitesi stil
# ---------------------------------------------------------------------------
def set_style() -> None:
    if _HAS_SNS:
        sns.set_theme(context="paper", style="whitegrid")
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "lines.linewidth": 1.6,
        "figure.autolayout": True,
    })


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------
def _load(name: str) -> pd.DataFrame | None:
    p = DATA / name
    if not p.exists():
        print(f"  [ATLA] {name} bulunamadı ({p})")
        return None
    return pd.read_csv(p)


def _window_mean(df: pd.DataFrame, keys: list[str], lo: int, hi: int,
                 col: str = "mean_x") -> pd.Series:
    """keys ile gruplayıp [lo, hi] adım penceresinde `col` ortalaması."""
    sub = df[df["step"].between(lo, hi)]
    return sub.groupby(keys)[col].mean()


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson skor aralığı — küçük örneklem oran GA'sı (bağımlılıksız)."""
    if n == 0:
        return (np.nan, np.nan)
    phat = k / n
    denom = 1 + z**2 / n
    center = (phat + z**2 / (2 * n)) / denom
    half = (z * np.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2))) / denom
    return (center - half, center + half)


def _save(fig, stem: str, fmt: str) -> None:
    png = FIGDIR / f"{stem}.png"
    fig.savefig(png)
    if fmt == "pdf":
        fig.savefig(FIGDIR / f"{stem}.pdf")
    plt.close(fig)
    print(f"  [OK] {png.name}")


# ---------------------------------------------------------------------------
# FIGÜR 1 — n_scan: ansambl saçılımı vs 1/sqrt(N) referansı
# ---------------------------------------------------------------------------
def fig_nscan_dispersion(fmt: str) -> None:
    df = _load("n_scan_results.csv")
    if df is None:
        return
    eq = _window_mean(df, ["n_agents", "seed"], *EQ_WINDOW).reset_index(name="eq")
    disp = eq.groupby("n_agents")["eq"].std().sort_index()
    Ns = disp.index.values.astype(float)
    ref = disp.loc[200] * np.sqrt(200.0 / Ns)  # N=200'e çapalanmış 1/sqrt(N)

    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    ax.plot(Ns, disp.values, "o-", color=C_ANX, label="Observed ensemble SD")
    ax.plot(Ns, ref, "--", color=C_NEUT,
            label=r"Finite-size prediction $\propto 1/\sqrt{N}$")
    ax.set_xscale("log", base=2)
    ax.set_xticks(Ns)
    ax.set_xticklabels([int(n) for n in Ns])
    ax.set_xlabel("Population size $N$")
    ax.set_ylabel(r"Ensemble SD of equilibrium $\bar{x}$")
    ax.set_title("Basin dispersion does not shrink with $N$")
    ax.legend(loc="upper left")
    ax.annotate("attractor structure,\nnot sampling noise",
                xy=(Ns[-1], disp.values[-1]), xytext=(Ns[-1] * 0.55, disp.values[-1] + 0.02),
                fontsize=8, color=C_ANX)
    _save(fig, "fig_nscan_dispersion", fmt)


# ---------------------------------------------------------------------------
# FIGÜR 2 — n_scan: N başına eq_mean_x histogramları (iki-modluluk)
# ---------------------------------------------------------------------------
def fig_nscan_histograms(fmt: str) -> None:
    df = _load("n_scan_results.csv")
    if df is None:
        return
    eq = _window_mean(df, ["n_agents", "seed"], *EQ_WINDOW).reset_index(name="eq")
    Ns = sorted(eq["n_agents"].unique())
    fig, axes = plt.subplots(1, len(Ns), figsize=(3.0 * len(Ns), 3.0), sharey=True)
    if len(Ns) == 1:
        axes = [axes]
    bins = np.linspace(0, 1, 16)
    for ax, N in zip(axes, Ns):
        vals = eq.loc[eq["n_agents"] == N, "eq"].values
        ax.hist(vals, bins=bins, color=C_CALM, edgecolor="white", alpha=0.85)
        ax.axvline(BASIN_THRESHOLD, color=C_NEUT, ls=":", lw=1)
        ax.set_title(f"$N={N}$")
        ax.set_xlabel(r"Equilibrium $\bar{x}$")
        ax.set_xlim(0, 1)
    axes[0].set_ylabel("Runs")
    fig.suptitle("Bimodal basin structure persists across scale", y=1.02)
    _save(fig, "fig_nscan_histograms", fmt)


# ---------------------------------------------------------------------------
# FIGÜR 3 — n_scan: P(high) vs N, Wilson %95 GA
# ---------------------------------------------------------------------------
def fig_nscan_phigh(fmt: str) -> None:
    df = _load("n_scan_results.csv")
    if df is None:
        return
    eq = _window_mean(df, ["n_agents", "seed"], *EQ_WINDOW).reset_index(name="eq")
    eq["high"] = eq["eq"] >= BASIN_THRESHOLD
    rows = []
    for N, g in eq.groupby("n_agents"):
        k, n = int(g["high"].sum()), len(g)
        lo, hi = wilson_ci(k, n)
        rows.append((N, k / n, lo, hi))
    t = pd.DataFrame(rows, columns=["N", "phigh", "lo", "hi"]).sort_values("N")

    fig, ax = plt.subplots(figsize=(5.0, 3.8))
    x = np.arange(len(t))
    yerr = np.vstack([t["phigh"] - t["lo"], t["hi"] - t["phigh"]])
    ax.errorbar(x, t["phigh"], yerr=yerr, fmt="o", color=C_ANX,
                capsize=4, markersize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([int(n) for n in t["N"]])
    ax.set_ylim(0, 1)
    ax.axhline(0.5, color=C_NEUT, ls=":", lw=1)
    ax.set_xlabel("Population size $N$")
    ax.set_ylabel(r"$P(\mathrm{high})$")
    ax.set_title("Anxious-basin occupancy is scale-stable (Wilson 95% CI)")
    _save(fig, "fig_nscan_phigh", fmt)


# ---------------------------------------------------------------------------
# FIGÜR 4 (ana metin F6 adayı) — doz-korunum: DeGroot vs Conformity
#   yer değiştirme (eq - pre) dağılımı; DeGroot tek-modlu ≈ doz, Conformity iki-modlu
# ---------------------------------------------------------------------------
def _displacement_and_injection(df: pd.DataFrame) -> tuple[np.ndarray, float]:
    keys = ["demographic_blocks", "shock_targeting", "seed"]
    pre = _window_mean(df, keys, *PRE_WINDOW).rename("pre")
    eq = _window_mean(df, keys, *EQ_WINDOW).rename("eq")
    s99 = df[df["step"] == 99].groupby(keys)["mean_x"].mean().rename("m99")
    s101 = df[df["step"] == 101].groupby(keys)["mean_x"].mean().rename("m101")
    m = pd.concat([pre, eq, s99, s101], axis=1).dropna()
    disp = (m["eq"] - m["pre"]).values
    inj = float((m["m101"] - m["m99"]).mean())
    return disp, inj


def fig_dose_retention(fmt: str) -> None:
    dg = _load("s2_degroot_results.csv")
    cf = _load("experiment_s2_results.csv")
    if dg is None or cf is None:
        return
    dg_disp, dg_inj = _displacement_and_injection(dg)
    cf_disp, cf_inj = _displacement_and_injection(cf)

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8), sharey=True)
    bins = np.linspace(-0.4, 0.8, 25)

    axes[0].hist(dg_disp, bins=bins, color=C_CALM, edgecolor="white", alpha=0.85)
    axes[0].axvline(dg_inj, color=C_ACCENT, ls="--", lw=1.6,
                    label=f"mean injection = {dg_inj:.2f}")
    axes[0].set_title("French–DeGroot: dose preserved")
    axes[0].set_xlabel(r"Permanent displacement $\bar{x}_{eq}-\bar{x}_{pre}$")
    axes[0].set_ylabel("Runs")
    axes[0].legend(loc="upper right")

    axes[1].hist(cf_disp, bins=bins, color=C_ANX, edgecolor="white", alpha=0.85)
    axes[1].axvline(cf_inj, color=C_ACCENT, ls="--", lw=1.6,
                    label=f"mean injection = {cf_inj:.2f}")
    axes[1].set_title("Conformity: dose erased (basin routing)")
    axes[1].set_xlabel(r"Permanent displacement $\bar{x}_{eq}-\bar{x}_{pre}$")
    axes[1].legend(loc="upper right")

    fig.suptitle("Conformity erases the shock's dose; DeGroot retains it", y=1.03)
    _save(fig, "fig_dose_retention", fmt)


# ---------------------------------------------------------------------------
# FIGÜR 5 — BA hub teşhisi: 3 varyant yörünge demeti (mean_x vs step)
# ---------------------------------------------------------------------------
def fig_ba_hub_diagnostic(fmt: str) -> None:
    df = _load("diagnostic_ba.csv")
    if df is None:
        return
    order = ["control", "inverted", "shuffled"]
    colors = {"control": C_ANX, "inverted": C_CALM, "shuffled": C_NEUT}
    labels = {"control": "control (hubs = anxious)",
              "inverted": "inverted (hubs = calm)",
              "shuffled": "shuffled (no degree–opinion corr.)"}

    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    for v in order:
        sub = df[df["variant"] == v]
        if sub.empty:
            continue
        piv = sub.pivot_table(index="step", columns="seed", values="mean_x")
        mean = piv.mean(axis=1)
        ax.plot(mean.index, mean.values, color=colors[v], label=labels[v])
        ax.fill_between(mean.index, piv.min(axis=1), piv.max(axis=1),
                        color=colors[v], alpha=0.15)
    ax.axhline(0.5, color=C_NEUT, ls=":", lw=1)
    ax.set_xlabel("Time step $t$")
    ax.set_ylabel(r"Mean anxiety $\bar{x}$")
    ax.set_ylim(0, 1)
    ax.set_title("Hubs are basin selectors (shockless BA diagnostic)")
    ax.legend(loc="center right")
    _save(fig, "fig_ba_hub_diagnostic", fmt)


# ---------------------------------------------------------------------------
# FIGÜR 6 — T=3000 uzatma: 30 koşu yörüngesi, son havzaya göre renklendirilmiş
# ---------------------------------------------------------------------------
def fig_t3000_extension(fmt: str) -> None:
    df = _load("extension_results_t3000.csv")
    if df is None:
        return
    keys = ["shock_target_share", "d_post", "shock_magnitude", "seed"]
    final = _window_mean(df, keys, *EQ_WINDOW_T3000).rename("final")
    final_high = (final >= BASIN_THRESHOLD)

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for key_vals, g in df.groupby(keys):
        piv = g.sort_values("step")
        is_high = bool(final_high.loc[key_vals])
        ax.plot(piv["step"], piv["mean_x"],
                color=(C_ANX if is_high else C_CALM), alpha=0.5, lw=0.9)
    ax.axvline(SHOCK_STEP, color=C_NEUT, ls="--", lw=1, label="shock ($t=100$)")
    ax.axvline(1000, color=C_ACCENT, ls=":", lw=1.2, label="$T=1000$ horizon")
    ax.axhline(0.5, color=C_NEUT, ls=":", lw=0.8)
    ax.set_xlabel("Time step $t$")
    ax.set_ylabel(r"Mean anxiety $\bar{x}$")
    ax.set_ylim(0, 1)
    ax.set_title("Basins are metastable: rare noise-driven transitions to $T=3000$")
    # elle lejant: iki havza rengi
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], color=C_ANX, lw=2, label="ends anxious"),
        Line2D([0], [0], color=C_CALM, lw=2, label="ends calm"),
        Line2D([0], [0], color=C_NEUT, ls="--", lw=1, label="shock ($t=100$)"),
        Line2D([0], [0], color=C_ACCENT, ls=":", lw=1.2, label="$T=1000$ horizon"),
    ]
    ax.legend(handles=handles, loc="center right")
    _save(fig, "fig_t3000_extension", fmt)


# ---------------------------------------------------------------------------
# FIGÜR 7 — kalibrasyon 2x2: P(high) ısı haritası (wvs_item × belief_integration)
# ---------------------------------------------------------------------------
def fig_calibration_2x2(fmt: str) -> None:
    df = _load("sensitivity_calibration.csv")
    if df is None:
        return
    keys = ["wvs_item", "belief_integration", "seed"]
    eq = _window_mean(df, keys, *EQ_WINDOW).reset_index(name="eq")
    eq["high"] = eq["eq"] >= BASIN_THRESHOLD
    grid = eq.groupby(["wvs_item", "belief_integration"])["high"].mean().unstack()
    # sıralama sabit
    grid = grid.reindex(index=["Q110", "Q108"], columns=["paper", "two-level"])

    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    im = ax.imshow(grid.values, cmap="RdBu_r", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(grid.shape[1]))
    ax.set_xticklabels(grid.columns)
    ax.set_yticks(range(grid.shape[0]))
    ax.set_yticklabels(grid.index)
    ax.set_xlabel("Belief integration")
    ax.set_ylabel("WVS item ($\\beta$ anchor)")
    ax.set_title("Calibration robustness: $P(\\mathrm{high})$")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = grid.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color=("white" if abs(v - 0.5) > 0.28 else "black"),
                        fontsize=12)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=r"$P(\mathrm{high})$")
    _save(fig, "fig_calibration_2x2", fmt)


# ---------------------------------------------------------------------------
# Ana akış — her figür izole (biri çökse diğerleri üretilir)
# ---------------------------------------------------------------------------
FIGURES = [
    ("n_scan dispersion", fig_nscan_dispersion),
    ("n_scan histograms", fig_nscan_histograms),
    ("n_scan P(high)", fig_nscan_phigh),
    ("dose retention (F6)", fig_dose_retention),
    ("BA hub diagnostic", fig_ba_hub_diagnostic),
    ("T=3000 extension", fig_t3000_extension),
    ("calibration 2x2", fig_calibration_2x2),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="SI/ana metin figür üreticisi")
    parser.add_argument("--fmt", choices=["png", "pdf"], default="png",
                        help="png (varsayılan) veya png+pdf")
    args = parser.parse_args()

    set_style()
    print(f"Figürler -> {FIGDIR}  (format: {args.fmt}"
          f"{'; seaborn stili' if _HAS_SNS else '; saf matplotlib'})")
    ok, fail = 0, 0
    for name, fn in FIGURES:
        try:
            fn(args.fmt)
            ok += 1
        except Exception as exc:  # bir figür çökse batch devam etsin
            fail += 1
            print(f"  [HATA] {name}: {type(exc).__name__}: {exc}")
    print(f"\nTamamlandı: {ok} üretildi, {fail} hata.")
    if fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
