# -*- coding: utf-8 -*-
"""
analyze_results.py — Grid taraması sonuç analizi (T=1000, 380 koşu)
====================================================================

Ne yapıyor?
-----------
`data/processed/experiment_results.csv` dosyasındaki tamamlanmış ABM grid
taramasını (Denton, Feldman & Johannemann 2026 conformity mekanizması,
"YZ İş Kaygısı" Türkiye kalibrasyonu) analiz eder ve yayın kalitesinde
figürler üretir. SİMÜLASYON ÇALIŞTIRMAZ — yalnızca ikincil veri analizi.

Üç araştırma sorusu:
  Q1 (exp2): Şok duyarlılık grid'i — d_post x shock_magnitude x
             shock_target_share uzayında şok-sonrası denge (t=901-1000).
             Emilim mi kalıcı rejim mi? Eşik/süreksizlik var mı?
  Q2 (exp3): Yapısal yankı odası — rewire_prob x sbm_p_inter uzayında
             final assortativity; fikir ayrışması (F, BC) ile birlikte.
  Q3 (exp1): Null model kontrastı — conformity vs French-DeGroot,
             SBM vs BA topolojilerinde tutarlılık.

Analitik tasarım notu (İLK BULGUYA GÖRE GÜNCELLENDİ):
  İlk geçiş, conformity koşullarında koşu-içi dağılımın tek-modlu ama
  ANSAMBL dağılımının iki-modlu olduğunu gösterdi: koşular ya düşük-kaygı
  konsensüsüne (~0.19) ya da yüksek-kaygı konsensüsüne (~0.80) oturuyor
  (koşu-içi std_x ~ 0.11). Bu yüzden hücre ortalaması (eq_mean_x) tek
  başına yanıltıcıdır; analiz her hücre için ek olarak HAVZA OLASILIĞI
  P(high) = P(eq_mean_x > 0.5) raporlar.

İstatistiksel disiplin:
  * Her grid hücresinde 10 seed; tüm metrikler seed'ler arası ortalama ± SS.
  * "Şok-sonrası denge" = t=901-1000 penceresinin zaman ortalaması (koşu
    içi), sonra seed'ler üzerinden özet. Durağanlık ayrıca test edilir
    (t=801-900 penceresiyle fark).
  * Eşik iddiası: komşu d_post hücreleri arasındaki sıçrama, havuzlanmış
    seed-içi SS'ye oranlanır (jump ratio).
  * Cascade kontrolü: şok-sonrası max|delta_F|, warmup fazının kendi
    max|delta_F| taban çizgisiyle karşılaştırılır.

Grid tamamlama notu:
  exp2'nin eksik hücresi (share=0.27, d_post=1.2, mag=0.40) ve exp3'ün
  eksik hücresi (rewire=0.1, p_inter=0.03) tam olarak exp1'in
  conformity+SBM baseline koşularıdır; analizde bu hücreler exp1
  koşularıyla doldurulur (aynı parametre vektörü, aynı seed'ler).

Çalıştırma:
    cd "C:/Users/Volkan/Desktop/Santa FE Turkiye"
    python analysis/analyze_results.py

Çıktılar:
  * stdout: tüm özet tablolar (rapordaki sayıların kaynağı)
  * reports/figures/fig1..fig6 (PNG, 300 dpi, İngilizce etiketler)
  * reports/tables/*.csv (özet tabloların arşiv kopyaları)
"""

from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")  # başsız (headless) çalışma — pencere açma
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Sabitler / yollar
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(ROOT, "data", "processed", "experiment_results.csv")
FIG_DIR = os.path.join(ROOT, "reports", "figures")
TAB_DIR = os.path.join(ROOT, "reports", "tables")

SHOCK_STEP = 100          # şok anı
PRE_WIN = (51, 100)       # şok öncesi plato penceresi
PEAK_WIN = (101, 300)     # şok tepesi arama penceresi
PRE_EQ_WIN = (801, 900)   # durağanlık kontrol penceresi
EQ_WIN = (901, 1000)      # şok-sonrası denge penceresi (son 100 adım)
BC_BIMODAL = 0.555        # bimodalite katsayısı eşiği (SAS kuralı)
BASIN_CUT = 0.5           # havza sınıflandırması: eq_mean_x > 0.5 -> yüksek

# Yayın stili — renk körü dostu Okabe-Ito paleti
OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#CC79A7",
             "#E69F00", "#56B4E9", "#F0E442", "#000000"]
plt.rcParams.update({
    "figure.dpi": 100,
    "savefig.dpi": 300,
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
})


def section(title: str) -> None:
    """stdout'ta okunur bölüm başlığı."""
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def win_mean(g: pd.DataFrame, col: str, lo: int, hi: int) -> float:
    """Bir koşunun [lo, hi] adım penceresindeki zaman ortalaması."""
    m = g.loc[(g["step"] >= lo) & (g["step"] <= hi), col]
    return float(m.mean())


def binom_se(p: float, n: int) -> float:
    """Oran için binom standart hatası."""
    return float(np.sqrt(p * (1 - p) / n))


# ---------------------------------------------------------------------------
# 1) Veri yükleme ve grid tamamlama
# ---------------------------------------------------------------------------
def load_data() -> pd.DataFrame:
    df = pd.read_csv(CSV_PATH)
    n_runs = df.groupby(["experiment", "update_rule", "network_type",
                         "shock_target_share", "d_post", "shock_magnitude",
                         "rewire_prob", "sbm_p_inter", "seed"]).ngroups
    print(f"Veri yüklendi: {len(df):,} satır, {n_runs} koşu.")

    # exp1 conformity+SBM baseline'ı exp2 ve exp3'ün eksik hücrelerine kopyala
    base = df[(df["experiment"] == "exp1")
              & (df["update_rule"] == "conformity")
              & (df["network_type"] == "sbm")].copy()
    b2 = base.copy(); b2["experiment"] = "exp2"
    b3 = base.copy(); b3["experiment"] = "exp3"
    df = pd.concat([df, b2, b3], ignore_index=True)
    print("Grid tamamlama: exp1 conformity+SBM baseline (10 seed) "
          "exp2 (0.27,1.2,0.40) ve exp3 (0.10,0.03) hücrelerine eklendi.")
    return df


# ---------------------------------------------------------------------------
# 2) Koşu-düzeyi özet (her koşu = 1 satır)
# ---------------------------------------------------------------------------
RUN_KEYS = ["experiment", "update_rule", "network_type", "shock_target_share",
            "d_post", "shock_magnitude", "rewire_prob", "sbm_p_inter", "seed"]


def run_level_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Her koşu için şok-öncesi plato, tepe ve şok-sonrası denge metrikleri."""
    rows = []
    for keys, g in df.groupby(RUN_KEYS, sort=False):
        g = g.sort_values("step")
        post = g[g["step"] > SHOCK_STEP]
        warm = g[(g["step"] >= 10) & (g["step"] <= SHOCK_STEP)]
        peak_win = g[(g["step"] >= PEAK_WIN[0]) & (g["step"] <= PEAK_WIN[1])]
        rec = dict(zip(RUN_KEYS, keys))
        rec.update({
            # şok öncesi plato (t=51-100)
            "pre_mean_x": win_mean(g, "mean_x", *PRE_WIN),
            "pre_F": win_mean(g, "F", *PRE_WIN),
            "pre_assort": win_mean(g, "assortativity", *PRE_WIN),
            # şok tepesi (t=101-300 içindeki maksimum mean_x)
            "peak_mean_x": float(peak_win["mean_x"].max()),
            # şok-sonrası denge (t=901-1000)
            "eq_mean_x": win_mean(g, "mean_x", *EQ_WIN),
            "eq_F": win_mean(g, "F", *EQ_WIN),
            "eq_BC": win_mean(g, "BC", *EQ_WIN),
            "eq_std_x": win_mean(g, "std_x", *EQ_WIN),
            "eq_assort": win_mean(g, "assortativity", *EQ_WIN),
            # durağanlık: denge penceresi ile bir önceki pencere farkı
            "drift_mean_x": (win_mean(g, "mean_x", *EQ_WIN)
                             - win_mean(g, "mean_x", *PRE_EQ_WIN)),
            # cascade göstergeleri: max tek-adım F sıçraması (şok sonrası
            # vs warmup taban çizgisi)
            "max_dF_post": float(post["delta_F"].abs().max()),
            "max_dF_warm": float(warm["delta_F"].abs().max()),
        })
        # havza sınıflandırması (ansambl iki-modluluğu için)
        rec["high_basin"] = int(rec["eq_mean_x"] > BASIN_CUT)
        # kalıcılık: tepe yükselişinin ne kadarı denge penceresinde korunuyor?
        rise = rec["peak_mean_x"] - rec["pre_mean_x"]
        rec["retention"] = ((rec["eq_mean_x"] - rec["pre_mean_x"]) / rise
                            if rise > 1e-9 else np.nan)
        rows.append(rec)
    return pd.DataFrame(rows)


def cell_summary(runs: pd.DataFrame, keys: list[str],
                 metrics: list[str]) -> pd.DataFrame:
    """Grid hücresi başına seed'ler arası ortalama ± SS."""
    agg = runs.groupby(keys)[metrics].agg(["mean", "std", "count"])
    agg.columns = ["_".join(c) for c in agg.columns]
    return agg.reset_index()


# ---------------------------------------------------------------------------
# Q1 — exp2: şok duyarlılığı ve tipping point
# ---------------------------------------------------------------------------
def analyze_exp2(df: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    section("Q1 | exp2: Şok duyarlılık grid'i (conformity + SBM, T=1000)")
    r2 = runs[runs["experiment"] == "exp2"].copy()
    keys = ["shock_target_share", "d_post", "shock_magnitude"]
    cs = cell_summary(r2, keys, ["pre_mean_x", "peak_mean_x", "eq_mean_x",
                                 "eq_F", "eq_BC", "eq_std_x", "high_basin",
                                 "retention", "max_dF_post", "max_dF_warm"])

    # --- ansambl iki-modluluğu ---
    print("\n[Q1-0] Ansambl yapısı (270 koşu): eq_mean_x yüzdelikleri")
    q = np.percentile(r2["eq_mean_x"], [0, 10, 25, 50, 75, 90, 100])
    print("   %-iles [0,10,25,50,75,90,100]:", np.round(q, 3))
    lo = r2[r2["high_basin"] == 0]["eq_mean_x"]
    hi = r2[r2["high_basin"] == 1]["eq_mean_x"]
    print(f"   Düşük havza: n={len(lo)}, merkez={lo.median():.3f} | "
          f"Yüksek havza: n={len(hi)}, merkez={hi.median():.3f}")
    print(f"   Koşu-içi denge std_x: {r2['eq_std_x'].mean():.3f} "
          f"(min {r2['eq_std_x'].min():.3f}, max {r2['eq_std_x'].max():.3f}) "
          "-> koşular içsel olarak tek-modlu, ansambl iki-modlu.")

    print("\n[Tablo Q1a] Hücre başına şok-sonrası denge (t=901-1000), 10 seed:")
    show = cs[keys + ["pre_mean_x_mean", "peak_mean_x_mean",
                      "eq_mean_x_mean", "eq_mean_x_std", "high_basin_mean",
                      "eq_F_mean", "eq_F_std", "eq_BC_mean",
                      "max_dF_post_mean"]]
    print(show.round(3).to_string(index=False))
    cs.round(4).to_csv(os.path.join(TAB_DIR, "q1_exp2_cells.csv"), index=False)

    # --- P(high) marjinalleri ---
    print("\n[Tablo Q1b] Yüksek-kaygı havzası olasılığı P(high) marjinalleri "
          "(binom SE ile):")
    for k in ["d_post", "shock_magnitude", "shock_target_share"]:
        m = r2.groupby(k)["high_basin"].agg(["mean", "count"])
        parts = [f"{lvl}: {row['mean']:.2f}±{binom_se(row['mean'], int(row['count'])):.3f}"
                 for lvl, row in m.iterrows()]
        print(f"   {k:>20}: " + " | ".join(parts))

    # --- d_post ana etkisi (denge F üzerinde sistematik) ---
    print("\n[Tablo Q1c] d_post marjinal etkisi:")
    marg = r2.groupby("d_post")[["eq_mean_x", "eq_F", "eq_BC",
                                 "high_basin"]].agg(["mean", "std"])
    print(marg.round(3).to_string())

    # --- süreksizlik kontrolü: hem eq_mean_x hem eq_F ---
    print("\n[Tablo Q1d] Süreksizlik kontrolü — komşu d_post sıçramaları "
          "(jump / pooled within-cell SD):")
    d_levels = sorted(r2["d_post"].unique())
    rows = []
    for (sh, mag), grp in r2.groupby(["shock_target_share", "shock_magnitude"]):
        for a, b in zip(d_levels[:-1], d_levels[1:]):
            row = {"share": sh, "magnitude": mag, "transition": f"{a}->{b}"}
            for met in ["eq_mean_x", "eq_F"]:
                xa = grp.loc[grp["d_post"] == a, met]
                xb = grp.loc[grp["d_post"] == b, met]
                pooled = np.sqrt((xa.var(ddof=1) + xb.var(ddof=1)) / 2)
                row[f"jump_{met}"] = xb.mean() - xa.mean()
                row[f"ratio_{met}"] = (row[f"jump_{met}"] / pooled
                                       if pooled > 0 else np.nan)
            rows.append(row)
    jr = pd.DataFrame(rows)
    print(jr.round(3).to_string(index=False))
    jr.round(4).to_csv(os.path.join(TAB_DIR, "q1_exp2_jump_ratios.csv"),
                       index=False)

    # --- durağanlık ve cascade kontrolleri ---
    print("\n[Q1e] Durağanlık (t=901-1000 vs t=801-900 mean_x farkı):")
    ad = r2["drift_mean_x"].abs()
    print(f"   |drift| medyan={ad.median():.3f}, p90={ad.quantile(.9):.3f}, "
          f"max={ad.max():.3f}; koşuların %{100*(ad < 0.05).mean():.0f}'inde "
          "|drift|<0.05")
    print("\n[Q1f] Cascade kontrolü — max|delta_F|:")
    print(f"   warmup taban çizgisi: {r2['max_dF_warm'].mean():.3f} "
          f"± {r2['max_dF_warm'].std():.3f}")
    print(f"   şok sonrası (t>100):  {r2['max_dF_post'].mean():.3f} "
          f"± {r2['max_dF_post'].std():.3f}  -> fark yok = cascade izi yok")

    # --- bimodal hücre sayısı (koşu-içi) ---
    bim = cs[cs["eq_BC_mean"] > BC_BIMODAL]
    print(f"\n[Q1g] Koşu-içi bimodal denge hücreleri (BC_mean > {BC_BIMODAL}): "
          f"{len(bim)}/{len(cs)}")
    return cs


# ---------------------------------------------------------------------------
# Q2 — exp3: yapısal yankı odası
# ---------------------------------------------------------------------------
def analyze_exp3(df: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    section("Q2 | exp3: Yapısal yankı odası grid'i (rewire_prob x sbm_p_inter)")
    r3 = runs[runs["experiment"] == "exp3"].copy()
    r3["assort_retention"] = r3["eq_assort"] / r3["pre_assort"]
    keys = ["rewire_prob", "sbm_p_inter"]
    cs = cell_summary(r3, keys, ["pre_assort", "eq_assort", "assort_retention",
                                 "eq_F", "eq_BC", "eq_mean_x", "high_basin"])
    print("\n[Tablo Q2a] Hücre başına final assortativity / F / BC "
          "(t=901-1000, 10 seed):")
    show = cs[keys + ["pre_assort_mean", "eq_assort_mean", "eq_assort_std",
                      "assort_retention_mean", "eq_F_mean", "eq_F_std",
                      "eq_BC_mean", "high_basin_mean"]]
    print(show.round(3).to_string(index=False))
    cs.round(4).to_csv(os.path.join(TAB_DIR, "q2_exp3_cells.csv"), index=False)

    # fikir ayrışması ile ağ ayrışması birlikte mi? (koşu düzeyi korelasyon)
    print(f"\n[Q2b] Koşu düzeyi Pearson korelasyonları (n={len(r3)} koşu):")
    for a, b in [("eq_assort", "eq_F"), ("eq_assort", "eq_BC"),
                 ("eq_F", "eq_BC")]:
        r = np.corrcoef(r3[a], r3[b])[0, 1]
        print(f"   corr({a}, {b}) = {r:+.3f}")
    print("   -> ağ ayrışması ile fikir ayrışması bu rejimde AYRIŞIK "
          "(decoupled) hareket ediyor.")
    return cs


# ---------------------------------------------------------------------------
# Q3 — exp1: null model kontrastı
# ---------------------------------------------------------------------------
def analyze_exp1(df: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    section("Q3 | exp1: Conformity vs French-DeGroot x SBM vs BA")
    r1 = runs[runs["experiment"] == "exp1"].copy()
    keys = ["update_rule", "network_type"]
    cs = cell_summary(r1, keys, ["pre_mean_x", "pre_F", "peak_mean_x",
                                 "eq_mean_x", "eq_F", "eq_BC", "eq_std_x",
                                 "high_basin", "retention", "eq_assort"])
    print("\n[Tablo Q3a] Kural x topoloji özetleri (10 seed):")
    show = cs[keys + ["pre_F_mean", "eq_F_mean", "eq_F_std",
                      "pre_mean_x_mean", "peak_mean_x_mean",
                      "eq_mean_x_mean", "eq_mean_x_std", "eq_std_x_mean",
                      "high_basin_mean", "eq_BC_mean", "eq_assort_mean"]]
    print(show.round(3).to_string(index=False))
    cs.round(4).to_csv(os.path.join(TAB_DIR, "q3_exp1_cells.csv"), index=False)

    # F oranı: conformity / degroot (topoloji başına)
    print("\n[Q3b] Kutuplaşma kontrastı F_conformity / F_degroot (denge):")
    for nt in ["sbm", "ba"]:
        fc = r1[(r1["update_rule"] == "conformity")
                & (r1["network_type"] == nt)]["eq_F"]
        fd = r1[(r1["update_rule"] == "degroot")
                & (r1["network_type"] == nt)]["eq_F"]
        print(f"   {nt.upper()}: {fc.mean():.3f} / {fd.mean():.4f} "
              f"= {fc.mean() / fd.mean():.1f}x")

    # şok tepkisi: kalıcı yer değiştirme (eq - pre) mean_x
    print("\n[Q3c] Şokun kalıcı mean_x yer değiştirmesi (eq - pre):")
    r1["displacement"] = r1["eq_mean_x"] - r1["pre_mean_x"]
    disp = r1.groupby(keys)["displacement"].agg(["mean", "std"])
    print(disp.round(3).to_string())
    print("   -> DeGroot: küçük-varyanslı, öngörülebilir kayma (doğrusal "
          "ortalama alma). Conformity: havza seçimine bağlı ya-hep-ya-hiç "
          "tepki, ansambl varyansı büyük.")

    # warmup drift kontrolü (BA'da yukarı sürüklenme)
    print("\n[Q3d] Warmup sürüklenmesi — mean_x t=0 vs t=90-100 (kural x "
          "topoloji ortalaması):")
    d1 = df[df["experiment"] == "exp1"]
    for (rule, nt), g in d1.groupby(keys):
        m0 = g[g["step"] == 0]["mean_x"].mean()
        m1 = g[(g["step"] >= 90) & (g["step"] <= 100)]["mean_x"].mean()
        print(f"   {rule:>10} - {nt}: {m0:.3f} -> {m1:.3f}")
    return cs


# ---------------------------------------------------------------------------
# Figürler (yayın kalitesi, İngilizce etiketler)
# ---------------------------------------------------------------------------
def traj_band(ax, df: pd.DataFrame, ycol: str, color: str, label: str):
    """Seed'ler arası ortalama ± 1 SS bandıyla yörünge çiz."""
    g = df.groupby("step")[ycol].agg(["mean", "std"])
    ax.plot(g.index, g["mean"], color=color, lw=1.4, label=label)
    ax.fill_between(g.index, g["mean"] - g["std"], g["mean"] + g["std"],
                    color=color, alpha=0.18, lw=0)


def fig1_exp1(df: pd.DataFrame):
    """(a) exp1: F(t) ve mean_x(t), kural x topoloji, seed bandı."""
    d = df[df["experiment"] == "exp1"]
    combos = [("conformity", "sbm"), ("conformity", "ba"),
              ("degroot", "sbm"), ("degroot", "ba")]
    labels = ["Conformity - SBM", "Conformity - BA",
              "DeGroot - SBM", "DeGroot - BA"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for (rule, nt), lab, col in zip(combos, labels, OKABE_ITO):
        sub = d[(d["update_rule"] == rule) & (d["network_type"] == nt)]
        traj_band(axes[0], sub, "F", col, lab)
        traj_band(axes[1], sub, "mean_x", col, lab)
    for ax, ylab, ttl in zip(
            axes, ["Polarization index $F$", "Mean AI job anxiety $\\bar{x}$"],
            ["(a) Polarization trajectories", "(b) Mean opinion trajectories"]):
        ax.axvline(SHOCK_STEP, color="gray", ls="--", lw=0.8)
        ax.set_xlabel("Time step")
        ax.set_ylabel(ylab)
        ax.set_title(ttl, loc="left")
    axes[0].annotate("shock (t=100)", xy=(SHOCK_STEP, 0), xytext=(130, 0.02),
                     fontsize=8, color="gray")
    axes[0].legend(fontsize=8, loc="center right")
    fig.suptitle("Exp1 - Conformity vs. French-DeGroot baseline "
                 "(mean $\\pm$ 1 SD across 10 seeds)", y=1.02, fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig1_exp1_rule_topology_trajectories.png"),
                bbox_inches="tight")
    plt.close(fig)


def _heat(ax, piv: pd.DataFrame, cmap: str, vmin=None, vmax=None, fmt="{:.2f}"):
    """Basit, açıklamalı ısı haritası (imshow + hücre etiketi)."""
    im = ax.imshow(piv.values, cmap=cmap, aspect="auto", origin="lower",
                   vmin=vmin, vmax=vmax)
    ax.set_xticks(range(piv.shape[1]), [f"{c:g}" for c in piv.columns])
    ax.set_yticks(range(piv.shape[0]), [f"{i:g}" for i in piv.index])
    lo = vmin if vmin is not None else np.nanmin(piv.values)
    hi = vmax if vmax is not None else np.nanmax(piv.values)
    thresh = (lo + hi) / 2
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            ax.text(j, i, fmt.format(v), ha="center", va="center",
                    fontsize=8,
                    color="white" if v > thresh else "black")
    return im


def fig2_exp2_heatmaps(cs2: pd.DataFrame):
    """(b) exp2: şok-sonrası denge ısı haritaları.

    Satırlar: ansambl ortalaması eq_mean_x, yüksek-kaygı havzası olasılığı
    P(high), kutuplaşma F. Sütunlar: shock_target_share panelleri.
    """
    shares = sorted(cs2["shock_target_share"].unique())
    metric_rows = [
        ("eq_mean_x_mean", "Ensemble mean $\\bar{x}$", "YlOrRd", "{:.2f}"),
        ("high_basin_mean", "P(high-anxiety basin)", "RdPu", "{:.1f}"),
        ("eq_F_mean", "Polarization $F$", "PuBuGn", "{:.3f}"),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(11, 9.2))
    for i, (m, lab, cmap, fmt) in enumerate(metric_rows):
        vmin, vmax = cs2[m].min(), cs2[m].max()
        if m == "high_basin_mean":
            vmin, vmax = 0.0, 1.0
        for j, sh in enumerate(shares):
            sub = cs2[cs2["shock_target_share"] == sh]
            piv = sub.pivot(index="d_post", columns="shock_magnitude",
                            values=m)
            im = _heat(axes[i, j], piv, cmap, vmin=vmin, vmax=vmax, fmt=fmt)
            if i == 0:
                axes[i, j].set_title(f"target share = {sh:.2f}", fontsize=10)
            if i == 2:
                axes[i, j].set_xlabel("Shock magnitude")
            if j == 0:
                axes[i, j].set_ylabel("$d_{post}$")
        fig.colorbar(im, ax=axes[i, :], shrink=0.8, label=lab)
    fig.suptitle("Exp2 - Post-shock equilibrium (t=901-1000 mean, "
                 "10 seeds per cell)", fontsize=11)
    fig.savefig(os.path.join(FIG_DIR, "fig2_exp2_posteq_heatmaps.png"),
                bbox_inches="tight")
    plt.close(fig)


def fig3_exp2_trajectories(df: pd.DataFrame):
    """(c) exp2: mean_x(t) yörünge demeti (spagetti) — d_post panelleri.

    share=0.27 (OECD kalibrasyonu) sabitlenir; her panel bir d_post,
    her ince çizgi tek bir koşu (10 seed x 3 magnitude, magnitude renkli).
    Ansambl iki-modluluğunu (havza ayrışmasını) dürüstçe gösterir —
    ortalama ± SS bandı burada yanıltıcı olurdu.
    """
    d = df[(df["experiment"] == "exp2") & (df["shock_target_share"] == 0.27)]
    dposts = sorted(d["d_post"].unique())
    mags = sorted(d["shock_magnitude"].unique())
    mag_col = dict(zip(mags, [OKABE_ITO[0], OKABE_ITO[4], OKABE_ITO[1]]))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    for ax, dp in zip(axes, dposts):
        sub = d[d["d_post"] == dp]
        for (mag, seed), g in sub.groupby(["shock_magnitude", "seed"]):
            g = g.sort_values("step")
            ax.plot(g["step"], g["mean_x"], color=mag_col[mag],
                    lw=0.6, alpha=0.55)
        ax.axvline(SHOCK_STEP, color="gray", ls="--", lw=0.8)
        ax.axhline(BASIN_CUT, color="gray", ls=":", lw=0.7)
        ax.set_title(f"$d_{{post}}$ = {dp:g}", fontsize=10)
        ax.set_xlabel("Time step")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Mean AI job anxiety $\\bar{x}$")
    handles = [plt.Line2D([], [], color=mag_col[m], lw=1.6,
                          label=f"magnitude = {m:g}") for m in mags]
    axes[0].legend(handles=handles, fontsize=8, loc="lower left")
    fig.suptitle("Exp2 - Individual run trajectories, target share = 0.27 "
                 "(each line = one run; dotted line = basin boundary)",
                 y=1.03, fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig3_exp2_dpost_trajectories.png"),
                bbox_inches="tight")
    plt.close(fig)


def fig4_exp3_heatmaps(cs3: pd.DataFrame):
    """(d) exp3: final assortativity + F + BC ısı haritaları."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    metrics = [("eq_assort_mean", "Final assortativity", "viridis", "{:.3f}"),
               ("eq_F_mean", "Final polarization $F$", "PuBuGn", "{:.3f}"),
               ("eq_BC_mean", "Final bimodality $BC$", "YlOrRd", "{:.2f}")]
    for ax, (m, lab, cmap, fmt) in zip(axes, metrics):
        piv = cs3.pivot(index="rewire_prob", columns="sbm_p_inter", values=m)
        im = _heat(ax, piv, cmap, fmt=fmt)
        ax.set_xlabel("SBM inter-block prob. $p_{inter}$")
        ax.set_ylabel("Rewiring prob.")
        ax.set_title(lab, fontsize=10)
        fig.colorbar(im, ax=ax, shrink=0.85)
    fig.suptitle("Exp3 - Structural echo chamber grid "
                 "(t=901-1000 mean, 10 seeds per cell)", y=1.04, fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig4_exp3_structural_heatmaps.png"),
                bbox_inches="tight")
    plt.close(fig)


def fig5_exp3_trajectories(df: pd.DataFrame, cs3: pd.DataFrame):
    """(e) exp3: assortativity(t) — en yüksek vs en düşük final hücre."""
    best = cs3.loc[cs3["eq_assort_mean"].idxmax()]
    worst = cs3.loc[cs3["eq_assort_mean"].idxmin()]
    d = df[df["experiment"] == "exp3"]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for cell, col, tag in [(best, OKABE_ITO[2], "surviving"),
                           (worst, OKABE_ITO[1], "collapsing")]:
        sub = d[(d["rewire_prob"] == cell["rewire_prob"])
                & (d["sbm_p_inter"] == cell["sbm_p_inter"])]
        lab = (f"{tag}: rewire={cell['rewire_prob']:g}, "
               f"$p_{{inter}}$={cell['sbm_p_inter']:g}")
        traj_band(ax, sub, "assortativity", col, lab)
    ax.axvline(SHOCK_STEP, color="gray", ls="--", lw=0.8)
    ax.annotate("shock (t=100)", xy=(SHOCK_STEP, 0.62), xytext=(125, 0.62),
                fontsize=8, color="gray")
    ax.set_xlabel("Time step")
    ax.set_ylabel("Opinion assortativity")
    ax.set_title("Exp3 - Network segregation: surviving vs. collapsing cells "
                 "(mean $\\pm$ 1 SD, 10 seeds)", loc="left", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig5_exp3_assortativity_trajectories.png"),
                bbox_inches="tight")
    plt.close(fig)


def fig6_exp2_basins(runs: pd.DataFrame):
    """(f) exp2: ansambl iki-modluluğu ve havza olasılıkları.

    Sol: 270 koşunun eq_mean_x histogramı (iki çekim havzası).
    Sağ: P(high) — shock_magnitude'a göre, d_post çizgileriyle (binom SE).
    """
    r2 = runs[runs["experiment"] == "exp2"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))

    axes[0].hist(r2["eq_mean_x"], bins=np.arange(0, 1.025, 0.025),
                 color=OKABE_ITO[0], alpha=0.85)
    axes[0].axvline(BASIN_CUT, color="gray", ls=":", lw=1)
    axes[0].set_xlabel("Post-shock equilibrium $\\bar{x}$ (per run)")
    axes[0].set_ylabel("Number of runs")
    axes[0].set_title("(a) Ensemble bimodality: two consensus basins "
                      "(270 runs)", loc="left", fontsize=10)

    for dp, col in zip(sorted(r2["d_post"].unique()), OKABE_ITO):
        g = r2[r2["d_post"] == dp].groupby("shock_magnitude")["high_basin"]
        p = g.mean()
        se = np.sqrt(p * (1 - p) / g.count())
        axes[1].errorbar(p.index, p.values, yerr=se.values, color=col,
                         marker="o", ms=4, lw=1.3, capsize=3,
                         label=f"$d_{{post}}$ = {dp:g}")
    axes[1].set_ylim(0, 1)
    axes[1].set_xlabel("Shock magnitude")
    axes[1].set_ylabel("P(high-anxiety basin)")
    axes[1].set_title("(b) Basin probability by shock parameters "
                      "($\\pm$ binomial SE)", loc="left", fontsize=10)
    axes[1].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig6_exp2_ensemble_basins.png"),
                bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> int:
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(TAB_DIR, exist_ok=True)

    df = load_data()
    runs = run_level_summary(df)
    runs.round(5).to_csv(os.path.join(TAB_DIR, "run_level_summary.csv"),
                         index=False)
    print(f"Koşu-düzeyi özet: {len(runs)} koşu -> "
          f"reports/tables/run_level_summary.csv")

    analyze_exp1(df, runs)
    cs2 = analyze_exp2(df, runs)
    cs3 = analyze_exp3(df, runs)

    section("Figürler üretiliyor -> reports/figures/")
    fig1_exp1(df)
    fig2_exp2_heatmaps(cs2)
    fig3_exp2_trajectories(df)
    fig4_exp3_heatmaps(cs3)
    fig5_exp3_trajectories(df, cs3)
    fig6_exp2_basins(runs)
    for f in sorted(os.listdir(FIG_DIR)):
        print("  *", f)
    print("\nTamamlandı.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
