# =============================================================================
# ARAŞTIRMACI NOTU: Bu script ajanlar tarafından ÇALIŞTIRILMAZ.
# Sadece araştırmacı (Volkan Aşkun) kendi yerel Python ortamında çalıştırır.
# RESEARCHER NOTE: This script is run by the researcher in their local
# environment, NOT by any agent or automated system (CLAUDE.md §HiTL rule).
#
# Örnek kullanım / Example usage:
#   python run_s2_degroot.py                # tüm 90 koşu (15 seed × 6 hücre)
#   python run_s2_degroot.py --seeds 5      # 5 seed × 6 hücre = 30 koşu
#   python run_s2_degroot.py --fresh        # mevcut CSV'leri yedekle, sıfırdan başla
# =============================================================================

"""
run_s2_degroot.py — Study 2 DeGroot null kolu (Appendix A4).

Hipotez testi: "Kompozisyon-duyarsızlığı (silme) konformiteye özgü müdür?"
===============================================================================

Study 2 ana kolu (run_experiment_s2.py) conformity kuralıyla 2×3 faktöriyel
tasarım koşar ve ana bulguyu üretir: hedefleme rejimi (lowest_x / random /
demographic) P(high)'ı kaydırmaz; silme mekanizması farklı targeting'i ~1.4×
farklı net enjeksiyona rağmen özdeş havza olasılıklarına dönüştürür.

Bu script aynı tasarımı update_rule="degroot" ile koşar.  Gerekçe:

  French–DeGroot ağırlıklı-ortalama kuralında kırpılma parmak izi farklı
  çalışır.  Conformity'de ajanlar "popüler" değeri benimser ve kırpılma
  kümülatif transmission kaybı olmaktan çıkar; DeGroot'ta ise ağırlıklı
  ortalama net enjeksiyonu doğrudan taşır.  Bu nedenle:

  - (Öngörü) DeGroot kolu hedefleme farkına DUYARLI olmalıdır:
    "demographic" targeting risk havuzunu (emp∈{1,2,3} AND edu≤3) vururken
    "random" tüm ağı uniform etkiler; ağ homofilisi (SBM) DeGroot'ta
    ortalamayı tam iletirken conformity'de popüler-fikirler arasındaki
    yarışı dayatır.

  - (Kritik test) Hedefleme P(high)'ı DeGroot'ta kaydırıyorsa ama
    conformity'de kaydırmıyorsa → "silme konformiteye özgüdür" kanıtlanır.
    İki kol birlikte null hipotezi reddeder (mekanizma-düzeyinde isolasyon).

Tasarım:
  demographic_blocks ∈ {False, True}
  shock_targeting    ∈ {"lowest_x", "random", "demographic"}
  seeds              0-14  →  6 hücre × 15 seed = 90 koşu
  T=1000, SBM, sampling_mode="joint", baseline şok (0.27/0.40/1.2)

Çıktılar:
  data/processed/s2_degroot_results.csv  — per-step metrikler (S2 şeması)
  data/processed/s2_degroot_agents.csv   — ajan-düzeyi özet
    (shocked flag, x_final, demografik profil — hedefleme-bazlı yer
     değiştirme analizi için zorunlu; S2.4 metrikleri ile karşılaştırılır)

Süre tahmini:
  DeGroot run_experiment.py pilot ölçümü: ~28s @ T=1000.
  90 koşu × 28s ≈ 2520s ≈ 42 dakika.
  (Conformity koludaki ~2.5 saatle kıyasla: DeGroot çok hızlıdır.)
"""

import argparse
import logging
import sys
import time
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

# Identity guarantee: Study 2 sabitleri ve BASE_PARAMS doğrudan run_experiment_s2'den
# import edilir — herhangi bir parametre drifti otomatik yansır.
from run_experiment_s2 import (  # noqa: E402
    BASE_PARAMS,
    S2_NETWORK_TYPE,
    S2_SAMPLING_MODE,
    S2_SHOCK_TARGET_SHARE,
    S2_SHOCK_MAGNITUDE,
    S2_D_POST,
    S2_SHOCK_STEP,
    S2_T,
    _append_records,
)

# DeGroot update_rule — tek fark burada
_DG_UPDATE_RULE = "degroot"

# DeGroot hızlı: run_experiment.py pilot ölçümü ~28s @ T=1000
_EST_RUN_S = 28.0

DEFAULT_N_SEEDS = 15

OUTPUT_DIR         = Path("data/processed")
OUTPUT_STEPS_FILE  = OUTPUT_DIR / "s2_degroot_results.csv"
OUTPUT_AGENTS_FILE = OUTPUT_DIR / "s2_degroot_agents.csv"


# ---------------------------------------------------------------------------
# Senaryo listesi
# ---------------------------------------------------------------------------

def _build_scenarios(seeds: list[int]) -> list[dict]:
    """
    6 hücre × n_seeds kombinasyonu — run_experiment_s2.py ile aynı döngü sırası
    (seed dışta, hücre içte) eşleştirilmiş karşılaştırma için.
    """
    scenarios = []
    for seed in seeds:
        for db, st in product(
            [False, True],
            ["lowest_x", "random", "demographic"],
        ):
            scenarios.append({
                "demographic_blocks": db,
                "shock_targeting":    st,
                "seed":               seed,
            })
    return scenarios


# ---------------------------------------------------------------------------
# Tek koşu
# ---------------------------------------------------------------------------

def _run_single(
    demographic_blocks: bool,
    shock_targeting: str,
    seed: int,
) -> tuple[list[dict], list[dict]]:
    """
    Bir DeGroot koşu gerçekleştir.

    Per-step kayıtlar run_experiment_s2.py şemasıyla uyumlu; experiment="s2_degroot"
    ile işaretlenir — conformity koluyla tek CSV'ye birleştirme veya ayrı analiz
    için ayırt edici.  Ajan kayıtları S2 koluyla birebir aynı şema.
    """
    params = {
        **BASE_PARAMS,
        "T":                  S2_T,
        "seed":               seed,
        "network_type":       S2_NETWORK_TYPE,
        "update_rule":        _DG_UPDATE_RULE,
        "shock_target_share": S2_SHOCK_TARGET_SHARE,
        "shock_magnitude":    S2_SHOCK_MAGNITUDE,
        "d_post":             S2_D_POST,
        "shock_step":         S2_SHOCK_STEP,
        "demographic_blocks": demographic_blocks,
        "shock_targeting":    shock_targeting,
        "sampling_mode":      S2_SAMPLING_MODE,
    }

    model = AnxietyModel(**params)
    model.run()

    # ------------------------------------------------------------------
    # Per-step metrikler — S2 şemasıyla uyumlu
    # ------------------------------------------------------------------
    df_model = model.datacollector.get_model_vars_dataframe().reset_index()
    df_model.rename(columns={"index": "step"}, inplace=True)

    df_model["experiment"]         = "s2_degroot"
    df_model["update_rule"]        = _DG_UPDATE_RULE
    df_model["network_type"]       = S2_NETWORK_TYPE
    df_model["shock_target_share"] = S2_SHOCK_TARGET_SHARE
    df_model["d_post"]             = S2_D_POST
    df_model["shock_magnitude"]    = S2_SHOCK_MAGNITUDE
    df_model["rewire_prob"]        = BASE_PARAMS["rewire_prob"]
    df_model["sbm_p_inter"]        = BASE_PARAMS["sbm_p_inter"]
    df_model["seed"]               = seed
    df_model["demographic_blocks"] = demographic_blocks
    df_model["shock_targeting"]    = shock_targeting
    df_model["sampling_mode"]      = S2_SAMPLING_MODE

    step_records = df_model.to_dict("records")

    # ------------------------------------------------------------------
    # Ajan-düzeyi özet — run_experiment_s2.py ile aynı şema
    # ------------------------------------------------------------------
    shocked_set = set(model.shocked_node_ids)
    df_attrs = model.get_agent_attributes_df()

    df_attrs["x_final"]  = df_attrs["x"]
    df_attrs["shocked"]  = df_attrs["node_id"].isin(shocked_set)
    df_attrs["experiment"]         = "s2_degroot"
    df_attrs["demographic_blocks"] = demographic_blocks
    df_attrs["shock_targeting"]    = shock_targeting
    df_attrs["sampling_mode"]      = S2_SAMPLING_MODE
    df_attrs["seed"]               = seed
    df_attrs = df_attrs.drop(columns=["x"])

    agent_records = df_attrs.to_dict("records")

    return step_records, agent_records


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
        "=== S2 DEGROOT NULL KOLU START === "
        "hücreler=6 seeds=%d toplam_koşu=%d "
        "tahmini_süre=%s (pilot baz: ~%ds/koşu@T=1000 DeGroot)",
        n_seeds, n_total, _fmt(est_total), int(_EST_RUN_S),
    )
    logger.info(
        "Faktöriyel: demographic_blocks={False,True} × "
        "shock_targeting={lowest_x, random, demographic}  "
        "update_rule=degroot  sampling_mode=joint"
    )
    logger.info("Çıktılar: %s | %s", OUTPUT_STEPS_FILE, OUTPUT_AGENTS_FILE)
    logger.info(
        "A4 öngörüsü: DeGroot hedeflemeye DUYARLI olmalı; "
        "conformity'de sıfır → bu kol sıfırdan farklıysa 'silme konformiteye özgü' kanıtlanır."
    )

    for fpath in (OUTPUT_STEPS_FILE, OUTPUT_AGENTS_FILE):
        if fpath.exists():
            try:
                n_rows = sum(1 for _ in open(fpath)) - 1
                logger.info(
                    "Mevcut dosya: %s (%d satır) — ekleme modunda",
                    fpath, max(n_rows, 0),
                )
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Ana fonksiyon
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Study 2 DeGroot null kolu (A4) — "
            "conformity'ye özgü kompozisyon-duyarsızlık testi."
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
        help="Mevcut CSV'leri timestamp'li yedeğe taşı, sıfırdan başla.",
    )
    args = parser.parse_args()

    seeds     = list(range(args.seeds))
    scenarios = _build_scenarios(seeds)
    total     = len(scenarios)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.fresh:
        ts = datetime.now().strftime("%Y%m%d_%H%M")
        for fpath in (OUTPUT_STEPS_FILE, OUTPUT_AGENTS_FILE):
            if fpath.exists():
                backup = fpath.with_name(fpath.stem + f"_backup_{ts}" + fpath.suffix)
                fpath.rename(backup)
                logger.info("--fresh: %s → %s", fpath, backup)

    _print_startup_report(n_seeds=args.seeds, n_total=total)

    wall_times: list[float] = []
    t_run_start = time.perf_counter()

    for idx, sc in enumerate(scenarios, start=1):
        db   = sc["demographic_blocks"]
        st   = sc["shock_targeting"]
        seed = sc["seed"]

        t0 = time.perf_counter()
        step_records, agent_records = _run_single(
            demographic_blocks=db,
            shock_targeting=st,
            seed=seed,
        )
        elapsed = time.perf_counter() - t0
        wall_times.append(elapsed)

        _append_records(step_records, OUTPUT_STEPS_FILE)
        _append_records(agent_records, OUTPUT_AGENTS_FILE)

        # İlerleme logu
        avg_t    = sum(wall_times) / len(wall_times)
        geçen    = time.perf_counter() - t_run_start
        kalan    = avg_t * (total - idx)
        logger.info(
            "[%d/%d] blocks=%s targeting=%s seed=%d — %.1fs "
            "(geçen: %.1fdq / kalan: ~%.1fdq)",
            idx, total, db, st, seed, elapsed,
            geçen / 60, kalan / 60,
        )

    toplam = time.perf_counter() - t_run_start
    logger.info(
        "=== TAMAMLANDI === toplam=%.1fdq  ortalama_koşu=%.1fs  "
        "steps=%s  agents=%s",
        toplam / 60,
        sum(wall_times) / len(wall_times) if wall_times else 0,
        OUTPUT_STEPS_FILE,
        OUTPUT_AGENTS_FILE,
    )


if __name__ == "__main__":
    main()
