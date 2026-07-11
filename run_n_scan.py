# =============================================================================
# ARAŞTIRMACI NOTU: Bu script ajanlar tarafından ÇALIŞTIRILMAZ.
# Sadece araştırmacı (Volkan Aşkun) kendi yerel Python ortamında çalıştırır.
# RESEARCHER NOTE: This script is run by the researcher in their local
# environment, NOT by any agent or automated system (CLAUDE.md §HiTL rule).
#
# Örnek kullanım / Example usage:
#   python run_n_scan.py                    # tüm 80 koşu (20 seed × 4 N değeri)
#   python run_n_scan.py --seeds 5          # 5 seed × 4 N = 20 koşu (hızlı ön tarama)
#   python run_n_scan.py --fresh            # mevcut CSV'yi yedekle, sıfırdan başla
# =============================================================================

"""
run_n_scan.py — Sonlu-boyut taraması (Appendix A2).

Araştırma sorusu: Bulgular (P(high), kutuplaşma endeksi F) N=200 seçimine
ne ölçüde bağlıdır?  N=100→800 aralığında seyreklik sabitlenirken ne değişir?
===========================================================================

KRİTİK ÖLÇEKLEME KURALI (docstring):
  Sabit p (yoğunluk) ile N arttırılması iki şeyi aynı anda değiştirir:
  popülasyon büyüklüğü VE ortalama derece (E[k] = p × N).  Bu durumda gözlenen
  N etkisi ağ yoğunluğu etkisinden ayırt edilemez — sonlu-boyut sorusu yanlış
  sorulmuş olur.

  Bu nedenle sbm_p_intra ve sbm_p_inter (200/N) çarpanıyla ölçeklenir:
    p_intra(N) = BASE_PARAMS["sbm_p_intra"] × (200 / N)
    p_inter(N) = BASE_PARAMS["sbm_p_inter"] × (200 / N)

  Bu kural ortalama dereceyi N=200 baseline'da sabitler (E[k] ≈ sabit).
  N=800'de p'ler 1/4'e iner — ağ seyrekleşir ama derece sabit.
  n_sample=3 tüm N değerlerinde sabit (makale referansı: Fig.1 n=3).

Tasarım:
  N ∈ {100, 200, 400, 800}
  seeds 0-19 → 4 N değeri × 20 seed = 80 koşu
  Study 1 baseline: conformity, SBM, marginal_legacy, shock_targeting=lowest_x,
  shock_target_share=0.27, shock_magnitude=0.40, d_post=1.2, T=1000.

Şok ölçeklemesi:
  n_shocked = max(1, round(0.27 × N)) — model içinde zaten böyle hesaplanır,
  burada override gerekmez.  sbm_n_blocks=4 tüm N'lerde sabit.

Çıktı:
  data/processed/n_scan_results.csv

  Ek kolon: n_agents (N değeri), p_intra_eff, p_inter_eff (kullanılan gerçek p).

Koşu sonu özet tablo:
  N başına (seed'ler üzerinde):
    - P(high): son 100 adım mean_x > 0.5 olan koşu payı (piyango keskinliği)
    - mean_x spread (seed'ler-arası SS): yüksek SS = piyango geniş, düşük SS = havza güçlü
    - Ortalama final F
  Tablo stdout'a basar — sonlu-boyut kararlılığı tek bakışta görülür.

Süre tahmini:
  Conformity adım maliyeti N ile yaklaşık doğrusal ölçeklenir.
  N=200 baseline: ~168s @ T=1000.
  N=100 → ~84s, N=400 → ~336s, N=800 → ~672s.
  80 koşu toplam: (84+168+336+672)×20 ≈ 25600s ≈ 7.1 saat.
  --seeds 5 ile: ~1.8 saat (tarama için yeterli).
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

# BASE_PARAMS run_experiment.py'den — tek kaynak
from run_experiment import BASE_PARAMS  # noqa: E402

# ---------------------------------------------------------------------------
# Konfigürasyon
# ---------------------------------------------------------------------------

_N_VALUES       = [100, 200, 400, 800]
_N_BASELINE     = 200               # p ölçekleme referansı
_UPDATE_RULE    = "conformity"
_NETWORK_TYPE   = "sbm"
_SAMPLING_MODE  = "marginal_legacy"
_SHOCK_SHARE    = 0.27
_SHOCK_MAG      = 0.40
_D_POST         = 1.2
_SHOCK_STEP     = 100
_T              = 1000
_SBM_N_BLOCKS   = 4                 # tüm N'lerde sabit

# N=200 baseline p değerleri — ölçekleme referansı
_P_INTRA_BASE   = BASE_PARAMS["sbm_p_intra"]   # 0.30
_P_INTER_BASE   = BASE_PARAMS["sbm_p_inter"]   # 0.03

# N-doğrusal maliyet tahmini: N=200 → 168s; diğerleri N/200 × 168s
_EST_S_PER_N = {n: 168.0 * (n / _N_BASELINE) for n in _N_VALUES}

DEFAULT_N_SEEDS = 20

OUTPUT_DIR  = Path("data/processed")
OUTPUT_FILE = OUTPUT_DIR / "n_scan_results.csv"

# Havza sınıflaması için son N adım
_BASIN_WINDOW = 100
_HIGH_THRESH  = 0.5


# ---------------------------------------------------------------------------
# Ölçekleme yardımcısı
# ---------------------------------------------------------------------------

def _scaled_ps(n: int) -> tuple[float, float]:
    """
    Ortalama dereceyi N=200'de sabitlemek için p'leri (200/N) çarpanıyla ölçekle.

    N=100 → p'ler 2× büyür (daha yoğun ama N küçük → derece sabit).
    N=800 → p'ler 1/4'e iner (seyrek ama N büyük → derece sabit).
    p_intra'nın 1.0'ı geçmemesi için kırp (N=100 durumunda 0.30×2=0.60 < 1.0, güvenli).
    """
    scale   = _N_BASELINE / n
    p_intra = min(_P_INTRA_BASE * scale, 1.0)
    p_inter = min(_P_INTER_BASE * scale, 1.0)
    return p_intra, p_inter


# ---------------------------------------------------------------------------
# Senaryo listesi
# ---------------------------------------------------------------------------

def _build_scenarios(seeds: list[int]) -> list[dict]:
    """
    N dışta, seed içte — aynı N'in tüm seed'leri arka arkaya koşulur.
    Bu sıra ilerleme logunda N başına duvar-süresi tahminini basitleştirir.
    """
    scenarios = []
    for n in _N_VALUES:
        p_intra, p_inter = _scaled_ps(n)
        for seed in seeds:
            scenarios.append({
                "n_agents":   n,
                "seed":       seed,
                "p_intra":    p_intra,
                "p_inter":    p_inter,
            })
    return scenarios


# ---------------------------------------------------------------------------
# Tek koşu
# ---------------------------------------------------------------------------

def _run_single(
    n_agents: int,
    seed: int,
    p_intra: float,
    p_inter: float,
) -> list[dict]:
    """
    N ve ölçeklenmiş p ile bir Study 1 baseline koşusu gerçekleştir.

    p_intra_eff ve p_inter_eff CSV'ye yazılır — post-hoc yoğunluk kontrolü için.
    """
    params = {
        **BASE_PARAMS,
        "n_agents":           n_agents,
        "T":                  _T,
        "seed":               seed,
        "network_type":       _NETWORK_TYPE,
        "update_rule":        _UPDATE_RULE,
        "shock_target_share": _SHOCK_SHARE,
        "shock_magnitude":    _SHOCK_MAG,
        "d_post":             _D_POST,
        "shock_step":         _SHOCK_STEP,
        "sampling_mode":      _SAMPLING_MODE,
        "sbm_n_blocks":       _SBM_N_BLOCKS,
        "sbm_p_intra":        p_intra,
        "sbm_p_inter":        p_inter,
        # n_sample sabit (makale referansı n=3; ajanlar hâlâ komşulardan 3 örnek çeker)
        "n_sample":           BASE_PARAMS["n_sample"],
    }

    model = AnxietyModel(**params)
    model.run()

    df_model = model.datacollector.get_model_vars_dataframe().reset_index()
    df_model.rename(columns={"index": "step"}, inplace=True)

    df_model["experiment"]         = "a2_n_scan"
    df_model["update_rule"]        = _UPDATE_RULE
    df_model["network_type"]       = _NETWORK_TYPE
    df_model["sampling_mode"]      = _SAMPLING_MODE
    df_model["shock_target_share"] = _SHOCK_SHARE
    df_model["d_post"]             = _D_POST
    df_model["shock_magnitude"]    = _SHOCK_MAG
    df_model["n_agents"]           = n_agents
    df_model["seed"]               = seed
    df_model["sbm_n_blocks"]       = _SBM_N_BLOCKS
    df_model["p_intra_eff"]        = round(p_intra, 6)
    df_model["p_inter_eff"]        = round(p_inter, 6)
    df_model["scale_factor"]       = round(_N_BASELINE / n_agents, 4)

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
    N başına P(high), seed'ler-arası mean_x SS ve ortalama final F.
    mean_x SS yüksekse havza piyangosu geniş (piyango keskinliği düşük);
    N büyüdükçe SS düşmesi beklenir (merkezi limit etkisi).
    """
    if not OUTPUT_FILE.exists():
        logger.warning("Özet tablo için %s bulunamadı.", OUTPUT_FILE)
        return

    try:
        df = pd.read_csv(OUTPUT_FILE)
    except Exception as exc:
        logger.error("CSV okunamadı: %s", exc)
        return

    max_step    = df["step"].max()
    window_start = max_step - _BASIN_WINDOW + 1
    df_win      = df[df["step"] >= window_start].copy()

    # Seed başına ortalama mean_x (son pencere)
    seed_means = (
        df_win.groupby(["n_agents", "seed"])["mean_x"].mean().reset_index()
    )

    # P(high) = mean_x > 0.5 olan seed oranı
    p_high = (
        seed_means.groupby("n_agents")["mean_x"]
        .apply(lambda v: (v > _HIGH_THRESH).mean())
        .rename("P(high)")
    )

    # seed'ler-arası mean_x SS (piyango keskinliği)
    mean_x_ss = (
        seed_means.groupby("n_agents")["mean_x"]
        .std()
        .rename("mean_x_std")
    )

    # Ortalama final F
    f_mean = (
        df_win.groupby(["n_agents", "seed"])["F"].mean()
        .reset_index()
        .groupby("n_agents")["F"].mean()
        .rename("mean_F_last100")
    )

    summary = pd.concat([p_high, mean_x_ss, f_mean], axis=1).reset_index()

    print("\n=== SONLU-BOYUT ÖZET TABLO ===")
    print(f"p ölçekleme: p(N) = p_baseline × ({_N_BASELINE}/N)  |  n_sample={BASE_PARAMS['n_sample']} sabit")
    print(f"Havza penceresi: son {_BASIN_WINDOW} adım, eşik mean_x > {_HIGH_THRESH}")
    print(summary.to_string(index=False))
    print()

    # N=200 baseline ile delta
    row_200 = summary[summary["n_agents"] == _N_BASELINE]
    if not row_200.empty:
        ref_p  = row_200["P(high)"].values[0]
        ref_f  = row_200["mean_F_last100"].values[0]
        alt    = summary[summary["n_agents"] != _N_BASELINE].copy()
        if not alt.empty:
            alt["ΔP(high)"] = alt["P(high)"] - ref_p
            alt["ΔF"]       = alt["mean_F_last100"] - ref_f
            print(f"N={_N_BASELINE} baseline'a göre delta:")
            print(alt[["n_agents","ΔP(high)","ΔF","mean_x_std"]].to_string(index=False))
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

    est_per_n = {n: _EST_S_PER_N[n] * n_seeds for n in _N_VALUES}
    est_total = sum(est_per_n.values())

    logger.info(
        "=== A2 SONLU-BOYUT TARAMASI START === "
        "N=%s  seeds=%d  toplam_koşu=%d  tahmini_süre=%s",
        _N_VALUES, n_seeds, n_total, _fmt(est_total),
    )
    logger.info(
        "Ölçekleme: p_intra(N)=%.3f×(200/N), p_inter(N)=%.3f×(200/N)  "
        "n_sample=%d sabit  sbm_n_blocks=%d",
        _P_INTRA_BASE, _P_INTER_BASE,
        BASE_PARAMS["n_sample"], _SBM_N_BLOCKS,
    )
    logger.info("N başına süre tahmini: %s",
        {n: f"~{_fmt(_EST_S_PER_N[n] * n_seeds)}" for n in _N_VALUES})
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
            "Sonlu-boyut taraması (A2) — "
            "N ∈ {100,200,400,800}, sabit ortalama derece."
        )
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=DEFAULT_N_SEEDS,
        metavar="N",
        help=(
            f"Koşu başına seed sayısı: range(N). Varsayılan: {DEFAULT_N_SEEDS}. "
            "--seeds 5 ile ~1.8 saat (hızlı tarama)."
        ),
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

    wall_times_by_n: dict[int, list[float]] = {n: [] for n in _N_VALUES}
    wall_times_all:  list[float] = []
    t_run_start = time.perf_counter()

    for idx, sc in enumerate(scenarios, start=1):
        n    = sc["n_agents"]
        seed = sc["seed"]
        pi   = sc["p_intra"]
        pe   = sc["p_inter"]

        t0 = time.perf_counter()
        records = _run_single(
            n_agents=n,
            seed=seed,
            p_intra=pi,
            p_inter=pe,
        )
        elapsed = time.perf_counter() - t0
        wall_times_by_n[n].append(elapsed)
        wall_times_all.append(elapsed)

        _append_records(records)

        avg_t = sum(wall_times_all) / len(wall_times_all)
        geçen = time.perf_counter() - t_run_start
        kalan = avg_t * (total - idx)
        logger.info(
            "[%d/%d] N=%d seed=%d p_intra=%.4f p_inter=%.5f — %.1fs "
            "(geçen: %.1fdq / kalan: ~%.1fdq)",
            idx, total, n, seed, pi, pe, elapsed,
            geçen / 60, kalan / 60,
        )

    # N başına gerçek ortalama süreleri logla
    for n in _N_VALUES:
        wt = wall_times_by_n[n]
        if wt:
            logger.info("N=%d gerçek ortalama: %.1fs/koşu (tahmindi: %.1fs)", n, sum(wt)/len(wt), _EST_S_PER_N[n])

    logger.info(
        "=== TAMAMLANDI === toplam=%.1fdq  ortalama_koşu=%.1fs  çıktı=%s",
        (time.perf_counter() - t_run_start) / 60,
        sum(wall_times_all) / len(wall_times_all) if wall_times_all else 0,
        OUTPUT_FILE,
    )

    # Koşu sonu özet tablo
    _print_summary_table()


if __name__ == "__main__":
    main()
