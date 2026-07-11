# =============================================================================
# ARAŞTIRMACI NOTU: Bu script ajanlar tarafından ÇALIŞTIRILMAZ.
# Sadece araştırmacı (Volkan Aşkun) kendi yerel Python ortamında çalıştırır.
# RESEARCHER NOTE: This script is run by the researcher in their local
# environment, NOT by any agent or automated system (CLAUDE.md §HiTL rule).
#
# Örnek kullanım / Example usage:
#   python run_sensitivity_calibration.py           # tüm 40 koşu (10 seed × 4 hücre)
#   python run_sensitivity_calibration.py --seeds 5 # 5 seed × 4 hücre = 20 koşu
#   python run_sensitivity_calibration.py --fresh   # mevcut CSV'yi yedekle, sıfırdan başla
# =============================================================================

"""
run_sensitivity_calibration.py — Kalibrasyon sağlamlık taraması (Appendix A1).

Araştırma sorusu: Ana bulgular WVS ölçüm seçimi (Q110 vs Q108) ve β
entegrasyon yöntemine (makale Sec 1.3.2 vs iki-seviyeli sabit-β) ne ölçüde
duyarlı?
===========================================================================

Model kurulumunda iki parametrik seçim vardır:

  1. wvs_item ∈ {"Q110", "Q108"}
     Q110: çalışkanlık↔şans (liyakat inancı) — ana kalibrasyon, Sec 3.
     Q108: bireysel↔devlet sorumluluğu — duyarlılık alternatifi (CLAUDE.md).
     Her iki madde farklı β dağılımı üretir; P(high) ve F buna duyarlıysa
     bulgular ölçüme bağımlıdır.

  2. belief_integration ∈ {"paper", "two-level"}
     "paper": Denton ve ark. Sec 1.3.2 literal uygulaması — kişisel fikir
              genişletilmiş örnekleme dahil edilir ve P(s_i) ağırlıklandırır.
     "two-level": Sabit β/(β+n) ağırlık varyantı — duyarlılık kontrolü.
     CLAUDE.md: "yalnızca duyarlılık kontrolü içindir, ana mekanizma değildir."

2×2 faktöriyel:
  wvs_item           ∈ {"Q110", "Q108"}
  belief_integration ∈ {"paper", "two-level"}
  seeds              0-9  →  4 hücre × 10 seed = 40 koşu

Referans hücresi:
  (Q110, paper) = ana grid'in birebir tekrarı.  Bu hücre "study_ref" experiment
  etiketi alır; diğerleri "a1_calibration".  Analiz kıyaslaması bu referanse
  göre yapılır: ΔP(high) ve ΔF niteliksel kararlılığın göstergesidir.

Konfigürasyon (Study 1 baseline hücresi):
  update_rule="conformity", network_type="sbm",
  sampling_mode="marginal_legacy", shock_targeting="lowest_x" (default),
  shock_target_share=0.27, shock_magnitude=0.40, d_post=1.2,
  T=1000, BASE_PARAMS'tan diğer tüm değerler.

Çıktı:
  data/processed/sensitivity_calibration.csv

  Kolonlar: tüm BASE_PARAMS değerleri + wvs_item + belief_integration +
            experiment + seed + per-step metrikler (P(high) için son 100
            adım havza sınıflaması analiz aşamasında yapılır).

Koşu sonu özet tablo:
  Her hücre için (seed'ler üzerinde ortalama):
    - P(high): son 100 adım mean_x > 0.5 olan koşu payı (havza sınıflaması)
    - Ortalama final F (son 100 adım ortalaması)
  Tablo stdout'a basar — niteliksel kararlılık tek bakışta görülür.

Süre tahmini:
  Conformity SBM @T=1000 pilot baz: ~168s/koşu.
  40 koşu × 168s ≈ 6720s ≈ 1.87 saat.
"""

import argparse
import logging
import sys
import time
from collections import defaultdict
from datetime import datetime
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format='{"time": "%(asctime)s", "level": "%(levelname)s", "msg": "%(message)s"}',
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

sys.path.insert(0, str(Path(__file__).parent))

from model import AnxietyModel  # noqa: E402

# BASE_PARAMS run_experiment.py'den import — tek kaynak
from run_experiment import BASE_PARAMS  # noqa: E402

# ---------------------------------------------------------------------------
# Konfigürasyon
# ---------------------------------------------------------------------------

_UPDATE_RULE    = "conformity"
_NETWORK_TYPE   = "sbm"
_SAMPLING_MODE  = "marginal_legacy"
_SHOCK_SHARE    = 0.27
_SHOCK_MAG      = 0.40
_D_POST         = 1.2
_SHOCK_STEP     = 100
_T              = 1000

# Conformity SBM run_experiment.py pilot baz
_EST_RUN_S = 168.0

DEFAULT_N_SEEDS = 10

OUTPUT_DIR  = Path("data/processed")
OUTPUT_FILE = OUTPUT_DIR / "sensitivity_calibration.csv"

# Havza sınıflaması için son N adım (P(high) hesabı)
_BASIN_WINDOW = 100
_HIGH_THRESH  = 0.5


# ---------------------------------------------------------------------------
# Senaryo listesi
# ---------------------------------------------------------------------------

def _build_scenarios(seeds: list[int]) -> list[dict]:
    """
    4 hücre × n_seeds — (Q110, paper) referans hücresi study_ref işaretli,
    diğerleri a1_calibration.
    """
    scenarios = []
    for wvs_item, belief_int in product(
        ["Q110", "Q108"],
        ["paper", "two-level"],
    ):
        exp = "study_ref" if (wvs_item == "Q110" and belief_int == "paper") else "a1_calibration"
        for seed in seeds:
            scenarios.append({
                "wvs_item":          wvs_item,
                "belief_integration": belief_int,
                "experiment":        exp,
                "seed":              seed,
            })
    return scenarios


# ---------------------------------------------------------------------------
# Tek koşu
# ---------------------------------------------------------------------------

def _run_single(
    wvs_item: str,
    belief_integration: str,
    experiment: str,
    seed: int,
) -> list[dict]:
    """
    Study 1 baseline parametrelerini kullan; yalnızca wvs_item ve
    belief_integration değiştir.  Sampling_mode="marginal_legacy" — Study 1
    ile karşılaştırılabilirlik için joint'e geçme (S1 baseline bu modda koştu).
    """
    params = {
        **BASE_PARAMS,
        "T":                  _T,
        "seed":               seed,
        "network_type":       _NETWORK_TYPE,
        "update_rule":        _UPDATE_RULE,
        "shock_target_share": _SHOCK_SHARE,
        "shock_magnitude":    _SHOCK_MAG,
        "d_post":             _D_POST,
        "shock_step":         _SHOCK_STEP,
        "sampling_mode":      _SAMPLING_MODE,
        "wvs_item":           wvs_item,
        "belief_integration": belief_integration,
    }

    model = AnxietyModel(**params)
    model.run()

    df_model = model.datacollector.get_model_vars_dataframe().reset_index()
    df_model.rename(columns={"index": "step"}, inplace=True)

    df_model["experiment"]         = experiment
    df_model["update_rule"]        = _UPDATE_RULE
    df_model["network_type"]       = _NETWORK_TYPE
    df_model["sampling_mode"]      = _SAMPLING_MODE
    df_model["shock_target_share"] = _SHOCK_SHARE
    df_model["d_post"]             = _D_POST
    df_model["shock_magnitude"]    = _SHOCK_MAG
    df_model["rewire_prob"]        = BASE_PARAMS["rewire_prob"]
    df_model["sbm_p_inter"]        = BASE_PARAMS["sbm_p_inter"]
    df_model["wvs_item"]           = wvs_item
    df_model["belief_integration"] = belief_integration
    df_model["seed"]               = seed

    return df_model.to_dict("records")


# ---------------------------------------------------------------------------
# Artımlı CSV append
# ---------------------------------------------------------------------------

def _append_records(records: list[dict]) -> None:
    if not records:
        return
    df = pd.DataFrame(records)
    write_header = not OUTPUT_FILE.exists()
    df.to_csv(OUTPUT_FILE, mode="a", header=write_header, index=False)


# ---------------------------------------------------------------------------
# Koşu sonu özet tablo
# ---------------------------------------------------------------------------

def _print_summary_table() -> None:
    """
    CSV'yi okuyup hücre başına P(high) ve ortalama final F'i stdout'a yazar.
    P(high): son BASIN_WINDOW adımda mean_x > 0.5 olan koşu oranı (seed'ler üzerinde).
    """
    if not OUTPUT_FILE.exists():
        logger.warning("Özet tablo için %s bulunamadı.", OUTPUT_FILE)
        return

    try:
        df = pd.read_csv(OUTPUT_FILE)
    except Exception as exc:
        logger.error("CSV okunamadı: %s", exc)
        return

    # Son BASIN_WINDOW adım — her seed'in son 100 adımını al
    max_step = df["step"].max()
    window_start = max_step - _BASIN_WINDOW + 1
    df_win = df[df["step"] >= window_start].copy()

    # Seed başına havza: son penceredeki ortalama mean_x > 0.5 → HIGH
    seed_basin = (
        df_win.groupby(["wvs_item", "belief_integration", "experiment", "seed"])
        ["mean_x"].mean()
        .gt(_HIGH_THRESH)
        .rename("is_high")
        .reset_index()
    )

    # Hücre başına P(high) ve F
    p_high = (
        seed_basin.groupby(["wvs_item", "belief_integration", "experiment"])
        ["is_high"].mean()
        .rename("P(high)")
    )

    f_mean = (
        df_win.groupby(["wvs_item", "belief_integration", "experiment", "seed"])
        ["F"].mean()
        .reset_index()
        .groupby(["wvs_item", "belief_integration", "experiment"])
        ["F"].mean()
        .rename("mean_F_last100")
    )

    summary = pd.concat([p_high, f_mean], axis=1).reset_index()
    summary = summary.sort_values(["wvs_item", "belief_integration"])

    # Stdout'a yaz (print izni: araştırmacı göz taraması için)
    print("\n=== KALİBRASYON SAĞLAMLIĞI ÖZET TABLO ===")
    print(f"Havza penceresi: son {_BASIN_WINDOW} adım, eşik mean_x > {_HIGH_THRESH}")
    print(summary.to_string(index=False))
    print()

    # Referans hücresi P(high) ile delta
    ref_row = summary[summary["experiment"] == "study_ref"]
    if not ref_row.empty:
        ref_phigh = ref_row["P(high)"].values[0]
        ref_f     = ref_row["mean_F_last100"].values[0]
        alt_rows  = summary[summary["experiment"] == "a1_calibration"].copy()
        if not alt_rows.empty:
            alt_rows["ΔP(high)"] = alt_rows["P(high)"] - ref_phigh
            alt_rows["ΔF"]       = alt_rows["mean_F_last100"] - ref_f
            print("Referansa (Q110, paper) göre delta:")
            print(alt_rows[["wvs_item","belief_integration","ΔP(high)","ΔF"]].to_string(index=False))
            print()


# ---------------------------------------------------------------------------
# Başlangıç raporu
# ---------------------------------------------------------------------------

def _print_startup_report(n_seeds: int, n_total: int) -> None:
    def _fmt(sec: float) -> str:
        if sec < 120:
            return f"{sec:.0f}s"
        if sec < 3600:
            return f"{sec/60:.1f} dk"
        return f"{sec/3600:.1f} saat"

    est_total = n_total * _EST_RUN_S
    logger.info(
        "=== A1 KALİBRASYON SAĞLAMLIĞI START === "
        "hücreler=4 seeds=%d toplam_koşu=%d "
        "tahmini_süre=%s (pilot baz: ~%ds/koşu@T=1000 conformity-SBM)",
        n_seeds, n_total, _fmt(est_total), int(_EST_RUN_S),
    )
    logger.info(
        "Faktöriyel 2×2: wvs_item={Q110,Q108} × belief_integration={paper,two-level}  "
        "sampling_mode=marginal_legacy  update_rule=conformity  network=sbm"
    )
    logger.info("Referans hücre: (Q110, paper) = experiment='study_ref'")
    logger.info("Çıktı: %s", OUTPUT_FILE)

    if OUTPUT_FILE.exists():
        try:
            n_rows = sum(1 for _ in open(OUTPUT_FILE)) - 1
            logger.info(
                "Mevcut dosya: %s (%d satır) — ekleme modunda",
                OUTPUT_FILE, max(n_rows, 0),
            )
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Ana fonksiyon
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Kalibrasyon sağlamlık taraması (A1) — "
            "wvs_item × belief_integration 2×2 faktöriyel."
        )
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=DEFAULT_N_SEEDS,
        metavar="N",
        help=f"Koşu başına seed sayısı: range(N). Varsayılan: {DEFAULT_N_SEEDS}.",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        default=False,
        help="Mevcut CSV'yi timestamp'li yedeğe taşı, sıfırdan başla.",
    )
    args = parser.parse_args()

    seeds     = list(range(args.seeds))
    scenarios = _build_scenarios(seeds)
    total     = len(scenarios)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.fresh:
        ts = datetime.now().strftime("%Y%m%d_%H%M")
        if OUTPUT_FILE.exists():
            backup = OUTPUT_FILE.with_name(OUTPUT_FILE.stem + f"_backup_{ts}" + OUTPUT_FILE.suffix)
            OUTPUT_FILE.rename(backup)
            logger.info("--fresh: %s → %s", OUTPUT_FILE, backup)

    _print_startup_report(n_seeds=args.seeds, n_total=total)

    wall_times: list[float] = []
    t_run_start = time.perf_counter()

    for idx, sc in enumerate(scenarios, start=1):
        wvs   = sc["wvs_item"]
        bi    = sc["belief_integration"]
        exp   = sc["experiment"]
        seed  = sc["seed"]

        t0 = time.perf_counter()
        records = _run_single(
            wvs_item=wvs,
            belief_integration=bi,
            experiment=exp,
            seed=seed,
        )
        elapsed = time.perf_counter() - t0
        wall_times.append(elapsed)

        _append_records(records)

        avg_t = sum(wall_times) / len(wall_times)
        geçen = time.perf_counter() - t_run_start
        kalan = avg_t * (total - idx)
        logger.info(
            "[%d/%d] wvs=%s belief=%s seed=%d — %.1fs "
            "(geçen: %.1fdq / kalan: ~%.1fdq)",
            idx, total, wvs, bi, seed, elapsed,
            geçen / 60, kalan / 60,
        )

    logger.info(
        "=== TAMAMLANDI === toplam=%.1fdq  ortalama_koşu=%.1fs  çıktı=%s",
        (time.perf_counter() - t_run_start) / 60,
        sum(wall_times) / len(wall_times) if wall_times else 0,
        OUTPUT_FILE,
    )

    # Koşu sonu özet tablo
    _print_summary_table()


if __name__ == "__main__":
    main()
