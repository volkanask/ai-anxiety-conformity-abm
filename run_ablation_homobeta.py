# =============================================================================
# ARAŞTIRMACI NOTU: Bu script ajanlar tarafından ÇALIŞTIRILMAZ.
# Sadece araştırmacı (Volkan Aşkun) kendi yerel Python ortamında çalıştırır.
# RESEARCHER NOTE: This script is run by the researcher in their local
# environment, NOT by any agent or automated system (CLAUDE.md §HiTL rule).
#
# Örnek kullanım / Example usage:
#   python run_ablation_homobeta.py            # 3 kol × 20 seed = 60 koşu (~2.8 saat)
#   python run_ablation_homobeta.py --seeds 10 # 3 kol × 10 seed = 30 koşu (~1.4 saat)
#   python run_ablation_homobeta.py --fresh    # mevcut CSV'yi yedekle, sıfırdan başla
# =============================================================================

"""
run_ablation_homobeta.py — Homojen-β ablasyonu (hakem denetimi C.3 maddesi).

Araştırma sorusu: β heterojenliğinin KENDİSİ (içeriği değil, dağılımın
varlığı) havza yapısına katkıda bulunuyor mu?
===========================================================================

Motivasyon: Q1 hakem denetimi şu itirazı öngördü — "Kalibrasyon testi (D.1)
sonucun çapa İÇERİĞİNE duyarsız olduğunu gösteriyor; peki tek ampirik katman
olan β dağılımı sonuca hiç mi katkı yapmıyor? WVS kalibrasyonu dekoratif mi?"
Bu ablasyon, heterojenliğin varlığını izole eder. diagnose_asymmetry.py'nin
const_beta varyantı yalnızca ısınma-drift simetrisine bakmıştı; burada tam
Study 1 baseline hücresinde (şoklu, T=1000) havza yapısı karşılaştırılır.

Üç kol (aynı seed'ler, aynı ağ, aynı şok):

  1. "empirical"  — β_i ampirik WVS-Q110 dağılımından (Study 1 baseline'ın
                    birebir tekrarı; referans kol).
  2. "homo_mean"  — post-init: tüm β_i, o koşuda örneklenen β'ların
                    ORTALAMASINA sabitlenir. Ortalama çapa gücü korunur,
                    heterojenlik silinir. Fark → heterojenliğin katkısı.
  3. "no_anchor"  — post-init: tüm β_i = 0. Kişisel çapa tamamen kapatılır.
                    Fark → çapanın (ortalama gücünün) katkısı.

Karşılaştırılacak çıktılar (kol başına, seed'ler üzerinde):
  - P(high): havza olasılığı (son 100 adım mean_x > 0.5)
  - Ansambl SS(eq mean_x): iki-havzalı saçılım göstergesi
  - Ortalama denge F: havza-içi konsensüs sıkılığı
  - Bimodalite: ansambl eq-ortalamalarının dağılımı (analiz aşamasında)

Yorum anahtarı:
  - homo_mean ≈ empirical → havza yapısı heterojenliğe de duyarsız;
    §6.4 savunması "yapı ampirik katmandan bağımsızdır" diye güçlenir.
  - homo_mean ≠ empirical → heterojenliğin kendisi yapısal katkı yapıyor;
    WVS katmanı dekoratif değil, mekanizmanın parçası.
  Her iki sonuç da makale için kullanılabilir bulgudur.

Konfigürasyon (Study 1 baseline hücresi — run_sensitivity_calibration ile özdeş):
  update_rule="conformity", network_type="sbm", sampling_mode="marginal_legacy",
  shock_target_share=0.27, shock_magnitude=0.40, d_post=1.2,
  shock_step=100, T=1000, wvs_item="Q110", belief_integration="paper".

Çıktı:
  data/processed/ablation_homobeta.csv
  Kolonlar: per-step metrikler + variant + beta_applied + seed.

Süre tahmini:
  Conformity SBM @T=1000 pilot baz: ~168s/koşu.
  60 koşu × 168s ≈ 2.8 saat (varsayılan); --seeds 10 ile ~1.4 saat.
"""

import argparse
import logging
import sys
import time
from datetime import datetime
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
# Konfigürasyon (Study 1 baseline hücresi)
# ---------------------------------------------------------------------------

_UPDATE_RULE   = "conformity"
_NETWORK_TYPE  = "sbm"
_SAMPLING_MODE = "marginal_legacy"
_SHOCK_SHARE   = 0.27
_SHOCK_MAG     = 0.40
_D_POST        = 1.2
_SHOCK_STEP    = 100
_T             = 1000

_EST_RUN_S = 168.0
DEFAULT_N_SEEDS = 20

VARIANTS = ["empirical", "homo_mean", "no_anchor"]

OUTPUT_DIR  = Path("data/processed")
OUTPUT_FILE = OUTPUT_DIR / "ablation_homobeta.csv"

_BASIN_WINDOW = 100
_HIGH_THRESH  = 0.5


# ---------------------------------------------------------------------------
# Post-init mutasyonlar (model/ paketine dokunulmaz)
# ---------------------------------------------------------------------------

def _homogenize_beta(model: AnxietyModel) -> float:
    """
    Tüm ajan β'larını, O KOŞUDA örneklenen β'ların ortalamasına sabitler.
    Ortalama çapa gücü korunur; yalnızca heterojenlik silinir.
    Uygulanan değeri döndürür (CSV'ye loglanır).
    """
    betas = [float(agent.beta) for agent in model.agents]
    beta_mean = float(np.mean(betas))
    for agent in model.agents:
        agent.beta = beta_mean
    return beta_mean


def _zero_beta(model: AnxietyModel) -> float:
    """Tüm ajan β'larını sıfırlar: kişisel çapa tamamen kapalı."""
    for agent in model.agents:
        agent.beta = 0.0
    return 0.0


# ---------------------------------------------------------------------------
# Tek koşu
# ---------------------------------------------------------------------------

def _run_single(variant: str, seed: int) -> list[dict]:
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
    }

    model = AnxietyModel(**params)

    # Post-init mutasyon: ağ, başlangıç fikirleri ve şok maskesi aynı kalır;
    # yalnızca β vektörü değişir. Aynı seed altında üç kol aynı ısınma
    # koşullarını paylaşır (β'nın ısınma dinamiğine etkisi hariç).
    if variant == "homo_mean":
        beta_applied = _homogenize_beta(model)
    elif variant == "no_anchor":
        beta_applied = _zero_beta(model)
    else:
        beta_applied = float(np.mean([float(a.beta) for a in model.agents]))

    model.run()

    df = model.datacollector.get_model_vars_dataframe().reset_index()
    df.rename(columns={"index": "step"}, inplace=True)

    df["experiment"]         = "ablation_homobeta"
    df["variant"]            = variant
    df["beta_applied"]       = beta_applied
    df["update_rule"]        = _UPDATE_RULE
    df["network_type"]       = _NETWORK_TYPE
    df["sampling_mode"]      = _SAMPLING_MODE
    df["shock_target_share"] = _SHOCK_SHARE
    df["d_post"]             = _D_POST
    df["shock_magnitude"]    = _SHOCK_MAG
    df["seed"]               = seed

    return df.to_dict("records")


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
    if not OUTPUT_FILE.exists():
        logger.warning("Özet tablo için %s bulunamadı.", OUTPUT_FILE)
        return
    try:
        df = pd.read_csv(OUTPUT_FILE)
    except Exception as exc:
        logger.error("CSV okunamadı: %s", exc)
        return

    max_step = df["step"].max()
    df_win = df[df["step"] >= max_step - _BASIN_WINDOW + 1].copy()

    per_seed = (
        df_win.groupby(["variant", "seed"])
        .agg(eq_mean_x=("mean_x", "mean"), eq_F=("F", "mean"))
        .reset_index()
    )
    per_seed["is_high"] = per_seed["eq_mean_x"] > _HIGH_THRESH

    summary = (
        per_seed.groupby("variant")
        .agg(
            n_seeds=("seed", "nunique"),
            p_high=("is_high", "mean"),
            ens_sd_eqx=("eq_mean_x", "std"),
            mean_eq_F=("eq_F", "mean"),
        )
        .reset_index()
    )

    print("\n=== HOMOJEN-β ABLASYONU ÖZET TABLO ===")
    print(f"Havza penceresi: son {_BASIN_WINDOW} adım, eşik mean_x > {_HIGH_THRESH}")
    print(summary.to_string(index=False))
    print()
    print("Yorum anahtarı: homo_mean ~ empirical ise heterojenlik yapısal değil;")
    print("no_anchor kolu çapanın toplam katkısını gösterir. Ansambl SS ~0.25+")
    print("iki-havzalı yapının sürdüğüne işaret eder.")
    print()


# ---------------------------------------------------------------------------
# Ana fonksiyon
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Homojen-β ablasyonu — empirical / homo_mean / no_anchor × N seed."
    )
    parser.add_argument(
        "--seeds", type=int, default=DEFAULT_N_SEEDS, metavar="N",
        help=f"Kol başına seed sayısı: range(N). Varsayılan: {DEFAULT_N_SEEDS}.",
    )
    parser.add_argument(
        "--fresh", action="store_true", default=False,
        help="Mevcut CSV'yi timestamp'li yedeğe taşı, sıfırdan başla.",
    )
    args = parser.parse_args()

    seeds = list(range(args.seeds))
    scenarios = [(v, s) for v in VARIANTS for s in seeds]
    total = len(scenarios)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.fresh and OUTPUT_FILE.exists():
        ts = datetime.now().strftime("%Y%m%d_%H%M")
        backup = OUTPUT_FILE.with_name(OUTPUT_FILE.stem + f"_backup_{ts}" + OUTPUT_FILE.suffix)
        OUTPUT_FILE.rename(backup)
        logger.info("--fresh: %s -> %s", OUTPUT_FILE, backup)

    est_h = total * _EST_RUN_S / 3600
    logger.info(
        "=== HOMOJEN-BETA ABLASYONU START === kollar=%s seeds=%d toplam=%d "
        "tahmini_sure=%.1f saat (pilot baz ~%ds/kosu)",
        ",".join(VARIANTS), args.seeds, total, est_h, int(_EST_RUN_S),
    )
    logger.info("Baseline hücre: conformity/SBM/marginal_legacy 0.27/0.40/1.2 T=%d", _T)
    logger.info("Çıktı: %s", OUTPUT_FILE)

    wall: list[float] = []
    t_start = time.perf_counter()

    for idx, (variant, seed) in enumerate(scenarios, start=1):
        t0 = time.perf_counter()
        records = _run_single(variant, seed)
        elapsed = time.perf_counter() - t0
        wall.append(elapsed)
        _append_records(records)

        avg = sum(wall) / len(wall)
        remaining = avg * (total - idx)
        logger.info(
            "[%d/%d] variant=%s seed=%d — %.1fs (kalan ~%.1f dk)",
            idx, total, variant, seed, elapsed, remaining / 60,
        )

    logger.info(
        "=== TAMAMLANDI === toplam=%.1f dk  ortalama=%.1fs  cikti=%s",
        (time.perf_counter() - t_start) / 60,
        sum(wall) / len(wall) if wall else 0,
        OUTPUT_FILE,
    )

    _print_summary_table()


if __name__ == "__main__":
    main()
