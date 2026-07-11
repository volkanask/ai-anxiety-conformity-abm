# =============================================================================
# ARAŞTIRMACI NOTU: Bu script ajanlar tarafından ÇALIŞTIRILMAZ.
# Sadece araştırmacı (Volkan Aşkun) kendi yerel Python ortamında çalıştırır.
# RESEARCHER NOTE: This script is run by the researcher in their local
# environment, NOT by any agent or automated system (CLAUDE.md §HiTL rule).
#
# Çalıştırma komutu / Run command:
#   cd "C:\Users\Volkan\Desktop\Santa FE Turkiye"
#   python run_pilot_s2.py
# =============================================================================

"""
run_pilot_s2.py — Study 2 pilot: 2×3 faktöriyel ön izlemesi.

Amaç:
  1. Study 2 mekanik sağlık kontrolü: demographic_blocks × shock_targeting
     kombinasyonlarının hata vermeden çalıştığını doğrula.
  2. Şok sanity: hedeflenen ajanların risk_pool üyeliği ve demografik
     kompozisyonunu belgele.
  3. Checkpoint tablosu: t=50/99/101/150/300'de F, mean_x, BC, assortativity.
  4. Yarılma ön-sinyali: şok sonrası risk_pool vs non-risk_pool ortalama x farkı.
  5. Grid ekstrapolasyonu için süre ölçümü.

Senaryo matrisi (6 hücre × seed=0, T=300):
  demographic_blocks ∈ {False, True}
  shock_targeting    ∈ {"lowest_x", "random", "demographic"}

NEDEN TÜM HÜCRELERDEsampling_mode="joint":
  Karşılaştırılabilirlik için β dağılımı ve demografik attribute'lar tüm
  hücrelerde aynı yöntemle örneklenmeli.  Örnekleme yöntemi (marginal vs joint)
  ile hedefleme/yapı etkilerini birbirinden izole ediyoruz — aksi hâlde
  demographic_blocks=False hücrelerinde farklı β dağılımı kullanılır ve
  gözlemlenen fark mekanizmaya değil örneklemeye atfedilebilir.
  (CLAUDE.md S2.1: "eğitim×liyakat×yaş×istihdam ampirik kovaryansı korunur")

PRINT İSTİSNASI:
  Proje CLAUDE.md üretim modüllerinde print() yerine JSON logging zorunlu kılar.
  Bu pilot script araştırmacının göz taraması için tasarlanmıştır; run_pilot.py
  precedenti doğrultusunda düz okunabilir print() kullanılır.  model/ paketi
  logging kullanmaya devam eder.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Ensure model package is importable when running from project root
sys.path.insert(0, str(Path(__file__).parent))

from model import AnxietyModel          # noqa: E402
from model.metrics import check_convergence  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration — BASE_PARAMS mirrors run_experiment.py (sync manually if changed)
# ---------------------------------------------------------------------------

BASE_PARAMS = {
    "n_agents": 200,
    "n_sample": 3,
    "d": 0.8,
    "sigma": 0.08,
    "k": 2,
    "rewiring": True,
    "rewire_prob": 0.10,
    "shock_step": 100,
    "data_dir": "data",
    "sbm_n_blocks": 4,
    "sbm_p_intra": 0.30,
    "sbm_p_inter": 0.03,
    "ba_m": 2,
    "beta_scale": 5.0,
    "belief_integration": "paper",
    "wvs_item": "Q110",
}

PILOT_T              = 300
PILOT_SEED           = 0
SHOCK_TARGET_SHARE   = 0.27
SHOCK_MAGNITUDE      = 0.40
D_POST               = 1.2
SHOCK_STEP           = 100

# Tüm hücrelerde joint örnekleme — gerekçe: modül docstring'ine bak
SAMPLING_MODE        = "joint"
NETWORK_TYPE         = "sbm"   # demographic_blocks=False hücrelerinde Study 1 SBM

CHECKPOINT_STEPS     = [50, 99, 101, 150, 300]

# Şok sonrası analiz için referans adımlar (F_pre_shock için 0..100)
SHOCK_STEP_IDX       = SHOCK_STEP  # DataCollector index: F_all[100] = t=100

OUTPUT_DIR           = Path("data/processed")
OUTPUT_FILE          = OUTPUT_DIR / "pilot_s2_results.csv"

# ---------------------------------------------------------------------------
# Senaryo matrisi (6 hücre)
# ---------------------------------------------------------------------------

SCENARIOS = [
    {"demographic_blocks": db, "shock_targeting": st}
    for db in [False, True]
    for st in ["lowest_x", "random", "demographic"]
]

SEPARATOR = "=" * 78

# ---------------------------------------------------------------------------
# Yardımcı fonksiyonlar
# ---------------------------------------------------------------------------

def _cell_label(demographic_blocks: bool, shock_targeting: str) -> str:
    db_str = "DEMO" if demographic_blocks else "BASE"
    return f"{db_str}/{shock_targeting}"


def _extract_step_row(df: pd.DataFrame, target_step: int) -> dict:
    """DataCollector çıktısından tek bir adım satırı çek; eksikse NaN döndür."""
    row = df[df["step"] == target_step]
    if row.empty:
        return {
            "step": target_step,
            "F": float("nan"),
            "mean_x": float("nan"),
            "BC": float("nan"),
            "assortativity": float("nan"),
        }
    r = row.iloc[0]
    return {
        "step": int(target_step),
        "F":            round(float(r.get("F",            float("nan"))), 4),
        "mean_x":       round(float(r.get("mean_x",       float("nan"))), 4),
        "BC":           round(float(r.get("BC",           float("nan"))), 4),
        "assortativity":round(float(r.get("assortativity",float("nan"))), 4),
    }


def _subgroup_split(model: AnxietyModel) -> tuple[float, float, float]:
    """
    risk_pool vs non-risk_pool alt-gruplarının anlık ortalama x farkını hesapla.

    Döndürür: (mean_x_risk, mean_x_nonrisk, diff)
    diff > 0 → risk_pool daha kaygılı (yarılma ön-sinyali).
    """
    df_attrs = model.get_agent_attributes_df()
    pool    = df_attrs.loc[df_attrs["risk_pool"] == True,  "x"]
    nonpool = df_attrs.loc[df_attrs["risk_pool"] == False, "x"]

    mean_risk    = float(pool.mean())    if len(pool)    > 0 else float("nan")
    mean_nonrisk = float(nonpool.mean()) if len(nonpool) > 0 else float("nan")
    diff = mean_risk - mean_nonrisk if not (
        np.isnan(mean_risk) or np.isnan(mean_nonrisk)
    ) else float("nan")
    return mean_risk, mean_nonrisk, diff


def _shocked_composition(model: AnxietyModel) -> dict:
    """
    Şoklanan ajanların demografik kompozisyonunu model.shocked_node_ids üzerinden çıkar.

    Δx tespiti KULLANILMAZ — σ=0.08 gürültüsü tüm ajanların x'ini şok adımında
    değiştirir; Δx > ε eşiği ~200 ajanı 'şoklanmış' sayar ve demographic hücrede
    risk_pool_pct ~%44 verir (yanlış alarm, sanity kontrolünü anlamsızlaştırır).

    apply_shock, Dimension A uygulanmadan önce model.shocked_node_ids listesini
    doldurur — yalnızca gerçekten x_i zıplayan ajanların node_id'lerini içerir;
    conformity + gürültü kaynaklı x değişiklikleri listeye girmez.

    Döndürür: n_shocked, risk_pool_pct, edu_class_counts, cohort_counts.
    """
    shocked_ids = set(model.shocked_node_ids)
    n = len(shocked_ids)
    if n == 0:
        return {
            "n_shocked":     0,
            "risk_pool_pct": float("nan"),
            "edu_class":     {},
            "cohort":        {},
        }

    df_attrs  = model.get_agent_attributes_df()
    df_shocked = df_attrs[df_attrs["node_id"].isin(shocked_ids)]

    risk_pct   = float(df_shocked["risk_pool"].mean()) * 100.0
    edu_counts = df_shocked["edu_class"].value_counts().to_dict() if "edu_class" in df_shocked.columns else {}
    coh_counts = df_shocked["cohort"].value_counts().to_dict()    if "cohort"    in df_shocked.columns else {}
    return {
        "n_shocked":     n,
        "risk_pool_pct": risk_pct,
        "edu_class":     edu_counts,
        "cohort":        coh_counts,
    }


# ---------------------------------------------------------------------------
# Tek hücre çalıştırıcı
# ---------------------------------------------------------------------------

def run_one_cell(
    demographic_blocks: bool,
    shock_targeting: str,
) -> tuple[pd.DataFrame, float, bool, dict, dict, dict]:
    """
    Bir senaryo hücresini koş ve analiz verilerini döndür.

    Döndürür:
        df_model          : per-step DataCollector çıktısı (metadata kolonlarıyla)
        elapsed           : duvar saati süresi (saniye)
        converged         : F plateau tespiti (şok öncesi)
        shocked_comp_101  : t=101 anında şoklanan ajan kompozisyonu
        split_101         : (mean_risk, mean_nonrisk, diff) t=101'de
        split_300         : (mean_risk, mean_nonrisk, diff) t=300'de
    """
    params = {
        **BASE_PARAMS,
        "T":                  PILOT_T,
        "seed":               PILOT_SEED,
        "network_type":       NETWORK_TYPE,
        "update_rule":        "conformity",
        "shock_target_share": SHOCK_TARGET_SHARE,
        "shock_magnitude":    SHOCK_MAGNITUDE,
        "d_post":             D_POST,
        "shock_step":         SHOCK_STEP,
        # Study 2 parametreleri
        "demographic_blocks": demographic_blocks,
        "shock_targeting":    shock_targeting,
        "sampling_mode":      SAMPLING_MODE,
    }

    model = AnxietyModel(**params)

    # ------------------------------------------------------------------
    # Manuel adım döngüsü — şok sonrası anlık analiz için
    # model.shocked_node_ids apply_shock tarafından doldurulur;
    # x_before anlık görüntüsüne gerek yok (σ-gürültü sorunu giderildi).
    # ------------------------------------------------------------------
    shocked_comp: dict = {}
    split_101: tuple = (float("nan"), float("nan"), float("nan"))
    split_300: tuple = (float("nan"), float("nan"), float("nan"))

    t0 = time.perf_counter()

    for step_num in range(1, PILOT_T + 1):
        model.step()

        # Şok adımı tamamlandıktan hemen sonra kompozisyon + yarılma analizi
        # Mesa 3.5: step_num == SHOCK_STEP+1 adımında model.step() içinde şok ateşlenir
        if step_num == SHOCK_STEP + 1 and model.shock_applied:
            shocked_comp = _shocked_composition(model)
            split_101    = _subgroup_split(model)

        if step_num == PILOT_T:
            split_300 = _subgroup_split(model)

    elapsed = time.perf_counter() - t0

    # Warm-up yakınsama kontrolü (şok öncesi F serisi)
    F_all = model.datacollector.model_vars.get("F", [])
    F_pre_shock = F_all[: SHOCK_STEP + 1]
    converged = check_convergence(
        F_pre_shock, window=20, smooth_window=10, rel_epsilon=0.10
    )

    # DataCollector çıktısı
    df_model = model.datacollector.get_model_vars_dataframe().reset_index()
    df_model.rename(columns={"index": "step"}, inplace=True)
    # Senaryo metadata kolonları
    df_model["demographic_blocks"] = demographic_blocks
    df_model["shock_targeting"]     = shock_targeting
    df_model["sampling_mode"]       = SAMPLING_MODE
    df_model["seed"]                = PILOT_SEED
    df_model["network_type"]        = NETWORK_TYPE

    return df_model, elapsed, converged, shocked_comp, split_101, split_300


# ---------------------------------------------------------------------------
# Ana fonksiyon
# ---------------------------------------------------------------------------

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(SEPARATOR)
    print("  AI JOB ANXIETY ABM — STUDY 2 PILOT")
    print(f"  2×3 faktöriyel, seed={PILOT_SEED}, T={PILOT_T}, N=200")
    print(f"  Şok: share={SHOCK_TARGET_SHARE}, magnitude={SHOCK_MAGNITUDE}, "
          f"d_post={D_POST}, t={SHOCK_STEP}")
    print(f"  sampling_mode='{SAMPLING_MODE}' (tüm hücrelerde — bkz. modül docstring)")
    print(f"  network_type='{NETWORK_TYPE}'")
    print(SEPARATOR)

    all_dfs:        list[pd.DataFrame] = []
    summary_rows:   list[dict]         = []
    cell_results:   list[dict]         = []   # özet tablo için

    for sc in SCENARIOS:
        db  = sc["demographic_blocks"]
        st  = sc["shock_targeting"]
        lbl = _cell_label(db, st)

        print(f"\n>>> Hücre: {lbl}")
        print(f"    demographic_blocks={db}, shock_targeting='{st}'")

        df_run, elapsed, converged, shocked_comp, split_101, split_300 = run_one_cell(
            demographic_blocks=db,
            shock_targeting=st,
        )

        all_dfs.append(df_run)

        # ------------------------------------------------------------------
        # (1) Süre
        # ------------------------------------------------------------------
        print(f"    Süre: {elapsed:.1f} s")

        # ------------------------------------------------------------------
        # (2) Şok sanity
        # ------------------------------------------------------------------
        print(f"    WARM-UP CONVERGED: {converged}")
        print(f"    Şok sanity (t=101):")
        print(f"      n_shocked        = {shocked_comp.get('n_shocked', '?')}")
        n_expected = max(1, round(200 * SHOCK_TARGET_SHARE))
        print(f"      n_expected       = {n_expected}  (round(0.27×200))")
        rp_pct = shocked_comp.get('risk_pool_pct', float('nan'))
        if not np.isnan(rp_pct):
            rp_ok = (rp_pct == 100.0) if st == "demographic" else True
            rp_flag = "OK" if rp_ok else "UYARI"
            print(f"      risk_pool %      = {rp_pct:.1f}%  [{rp_flag}]")
        if shocked_comp.get("edu_class"):
            print(f"      edu_class dağılım= {shocked_comp['edu_class']}")
        if shocked_comp.get("cohort"):
            print(f"      cohort dağılımı  = {shocked_comp['cohort']}")

        # ------------------------------------------------------------------
        # (3) Checkpoint tablosu
        # ------------------------------------------------------------------
        print(f"    Checkpoint tablosu:")
        print(f"    {'step':>6}  {'F':>7}  {'mean_x':>7}  {'BC':>7}  {'assort':>8}")
        print(f"    {'------':>6}  {'-------':>7}  {'-------':>7}  {'-------':>7}  {'--------':>8}")
        for t in CHECKPOINT_STEPS:
            row = _extract_step_row(df_run, t)
            print(
                f"    {row['step']:>6}  "
                f"{row['F']:>7.4f}  "
                f"{row['mean_x']:>7.4f}  "
                f"{row['BC']:>7.4f}  "
                f"{row['assortativity']:>8.4f}"
            )

        # ------------------------------------------------------------------
        # (4) Study 2 yarılma metriği: risk_pool vs non-risk_pool
        # ------------------------------------------------------------------
        mr_101, mnr_101, diff_101 = split_101
        mr_300, mnr_300, diff_300 = split_300
        print(f"    Yarılma (risk_pool - non-risk_pool ortalama x):")
        print(f"      t=101: risk={mr_101:.4f}  non-risk={mnr_101:.4f}  fark={diff_101:+.4f}")
        print(f"      t=300: risk={mr_300:.4f}  non-risk={mnr_300:.4f}  fark={diff_300:+.4f}")

        # Özet tablo için kayıt
        row_300 = _extract_step_row(df_run, 300)
        row_101 = _extract_step_row(df_run, 101)
        cell_results.append({
            "label":             lbl,
            "demographic_blocks":db,
            "shock_targeting":   st,
            "elapsed_s":         round(elapsed, 1),
            "converged":         converged,
            "n_shocked":         shocked_comp.get("n_shocked", float("nan")),
            "risk_pool_pct":     round(rp_pct, 1) if not np.isnan(rp_pct) else float("nan"),
            "F_101":             row_101["F"],
            "mean_x_101":        row_101["mean_x"],
            "F_300":             row_300["F"],
            "mean_x_300":        row_300["mean_x"],
            "BC_300":            row_300["BC"],
            "assort_300":        row_300["assortativity"],
            "split_diff_101":    round(diff_101, 4) if not np.isnan(diff_101) else float("nan"),
            "split_diff_300":    round(diff_300, 4) if not np.isnan(diff_300) else float("nan"),
        })

    # ---------------------------------------------------------------------------
    # Timing ekstrapolasyonu
    # ---------------------------------------------------------------------------
    # Study 2 tam grid: 2 × 3 = 6 hücre × 10 seed = 60 koşu @ T=1000.
    # Pilot: 1 koşu × T=300.  Scale: (1000/300) per run.
    # Conservative üst sınır: hücre ortalama süresi × scale × 60.
    times_all = [r["elapsed_s"] for r in cell_results]
    t_mean_cell = float(np.mean(times_all))
    scale_T      = 1000 / PILOT_T
    n_s2_runs    = 60   # 6 hücre × 10 seed
    t_est_s2     = t_mean_cell * scale_T * n_s2_runs

    def _fmt_time(sec: float) -> str:
        if sec < 120:
            return f"{sec:.0f} saniye"
        elif sec < 3600:
            return f"{sec/60:.1f} dakika"
        else:
            return f"{sec/3600:.1f} saat"

    print(f"\n{SEPARATOR}")
    print("  TIMING RAPORU (Study 2 ekstrapolasyon)")
    print(SEPARATOR)
    for r in cell_results:
        print(f"  {r['label']:<20}: {r['elapsed_s']:.1f} s")
    print()
    print(f"  Hücre ortalaması (T={PILOT_T}): {t_mean_cell:.1f} s")
    print(f"  Study 2 tam grid: {n_s2_runs} koşu × T=1000")
    print(f"  Scale faktörü   : {scale_T:.2f}× (T=1000/T={PILOT_T})")
    print(f"  Tahmini toplam  : {_fmt_time(t_est_s2)}  ({t_est_s2:.0f} s)")
    print()
    print("  NOT: rewiring'li conformity adımı T'ye yaklaşık doğrusal ölçeklenir.")
    print("  Cache miss artışı nedeniyle gerçek süre tahmininin %20–40 üzerinde olabilir.")

    # ---------------------------------------------------------------------------
    # Özet karşılaştırma tablosu (6 hücre yan yana)
    # ---------------------------------------------------------------------------
    print(f"\n{SEPARATOR}")
    print("  ÖZET KARŞILAŞTIRMA TABLOSU — 6 hücre")
    print(SEPARATOR)
    df_summary = pd.DataFrame(cell_results)
    cols_show = [
        "label", "elapsed_s", "converged",
        "n_shocked", "risk_pool_pct",
        "mean_x_101", "F_101",
        "mean_x_300", "F_300", "BC_300",
        "split_diff_101", "split_diff_300",
    ]
    df_show = df_summary[cols_show].copy()
    # Başlıkları kısalt
    df_show.columns = [
        "hücre", "sn", "conv",
        "n_şok", "rp%",
        "mx_101", "F_101",
        "mx_300", "F_300", "BC_300",
        "yarılma_101", "yarılma_300",
    ]
    print(df_show.to_string(index=False))
    print()
    print("  Sütun açıklamaları:")
    print("    sn          : koşu süresi (saniye)")
    print("    conv        : şok öncesi F plateau tespiti")
    print("    n_şok       : t=101'de x'i değişen ajan sayısı")
    print("    rp%         : şoklananlar içinde risk_pool=True oranı (%)")
    print("    mx_101/300  : t=101 / t=300 ortalama x (kaygı)")
    print("    F_101/300   : t=101 / t=300 kutuplaşma endeksi")
    print("    yarılma_*   : risk_pool – non_risk_pool ortalama x farkı")
    print(SEPARATOR)

    # ---------------------------------------------------------------------------
    # CSV kaydı
    # ---------------------------------------------------------------------------
    df_all = pd.concat(all_dfs, ignore_index=True)
    df_all.to_csv(OUTPUT_FILE, index=False)
    print(f"\n  Per-step metrikleri kaydedildi: {OUTPUT_FILE}")
    print(f"  ({len(df_all)} satır, kolonlar: {list(df_all.columns)})")
    print(SEPARATOR)


if __name__ == "__main__":
    main()
