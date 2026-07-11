# =============================================================================
# ARAŞTIRMACI NOTU: Bu script ajanlar tarafından ÇALIŞTIRILMAZ.
# Sadece araştırmacı (Volkan Aşkun) kendi yerel Python ortamında çalıştırır.
# RESEARCHER NOTE: This script is run by the researcher in their local
# environment, NOT by any agent or automated system (CLAUDE.md §HiTL rule).
#
# Çalıştırma komutu / Run command:
#   cd "C:\Users\Volkan\Desktop\Santa FE Turkiye"
#   python scan_basins.py
# =============================================================================

"""
scan_basins.py — Seed 15-79 için ısınma-sonu havza taraması.

Amaç:
  Güçlendirme gece koşusu (run_experiment_s2.py --seed-file) için yalnızca
  sakin havzaya (pre_shock_mean < 0.5) oturan seed'leri ayıklamak.

KRİTİK ÖZDEŞLİK GARANTİSİ:
  Bu script run_experiment_s2.py'ın ısınmasını BİREBİR üretir.  Bunu sağlamak
  için model parametreleri doğrudan run_experiment_s2 modülünden import edilir:
  BASE_PARAMS, S2_NETWORK_TYPE, S2_SAMPLING_MODE, S2_UPDATE_RULE ve şok
  parametrelerinin TAMAMI aynı kaynaktan okunur.  Sadece iki parametre
  override edilir:
    T=100            (ısınma penceresi; gece koşusunda T=1000'in 0-100 aralığı)
    shock_step=10**9 (şok hiç ateşlenmez — ısınma saflığını korur)
  Bu iki override şok davranışını devre dışı bırakır ama ağ yapısını,
  β dağılımını, başlangıç fikirlerini ve conformity mekaniğini etkilemez.
  Sonuçta tarama ısınması ile gece koşusu ısınması özdeştir.

  Targeting ve şok parametreleri ısınmayı etkilemez (pilotta doğrulandı):
  aynı seed + aynı demographic_blocks → aynı ağ, aynı β, aynı t=0 fikirleri.
  Bu nedenle her seed yalnızca iki kez (blocks=False, blocks=True) taranır;
  shock_targeting koşulsuz.

Havza sınıflaması:
  pre_shock_mean = t=90..99 mean_x ortalaması (DataCollector step indeksleri
  90-99 arası; analiz raporundaki konvansiyonla aynı — son 10 ısınma adımı).
  calm   : pre_shock_mean < 0.5
  anxious: pre_shock_mean >= 0.5

Çıktılar:
  data/processed/basin_scan.csv   — seed, demographic_blocks, pre_shock_mean, classification
  data/processed/calm_seeds.json  — {"blocks_false": [...], "blocks_true": [...]}
                                    (yapı başına sakin seed'lerin ilk 20'si)

Başa ARAŞTIRMACI NOTU (print istisnası): Bu script araştırmacının göz taraması
için tasarlanmıştır — run_pilot.py precedentiyle plain print() kullanılır.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

# Özdeşlik garantisi: parametre kaynağını doğrudan import et
from run_experiment_s2 import (  # noqa: E402
    BASE_PARAMS,
    S2_NETWORK_TYPE,
    S2_SAMPLING_MODE,
    S2_UPDATE_RULE,
    S2_SHOCK_TARGET_SHARE,
    S2_SHOCK_MAGNITUDE,
    S2_D_POST,
)
from model import AnxietyModel  # noqa: E402

# ---------------------------------------------------------------------------
# Konfigürasyon
# ---------------------------------------------------------------------------

SCAN_SEEDS            = list(range(15, 80))       # 65 seed
SCAN_DEMOGRAPHIC_BLOCKS = [False, True]            # 2 yapı → 130 koşu
SCAN_T                = 100                        # yalnızca ısınma penceresi
SCAN_SHOCK_STEP       = 10 ** 9                    # şok hiç ateşlenmesin
PRE_SHOCK_WINDOW      = list(range(90, 100))       # t=90..99 (10 adım)
CALM_THRESHOLD        = 0.5                        # pre_shock_mean < 0.5 → calm
MAX_CALM_PER_BLOCK    = 20                         # çıktı listesi üst sınırı

# Pilot ölçümü: ~45s@T=300 → T=100'de ~15s (doğrusal ölçek)
_EST_RUN_S = 15.0

OUTPUT_DIR         = Path("data/processed")
OUTPUT_CSV         = OUTPUT_DIR / "basin_scan.csv"
OUTPUT_JSON        = OUTPUT_DIR / "calm_seeds.json"

SEPARATOR = "=" * 72


# ---------------------------------------------------------------------------
# Tek ısınma koşusu
# ---------------------------------------------------------------------------

def _run_warmup(demographic_blocks: bool, seed: int) -> float:
    """
    T=100 adım koş (şoksuz), t=90-99 mean_x ortalamasını döndür.

    Parametre inşası run_experiment_s2._run_single ile özdeş:
    aynı BASE_PARAMS + aynı Study 2 sabitler, yalnızca T ve shock_step override.
    shock_targeting sabittir ("lowest_x" ısınmayı etkilemez) — tarama seed başına
    2 koşuya indirgenmiştir (blocks=False / blocks=True).
    """
    params = {
        **BASE_PARAMS,
        "T":                  SCAN_T,
        "seed":               seed,
        "network_type":       S2_NETWORK_TYPE,
        "update_rule":        S2_UPDATE_RULE,
        "shock_target_share": S2_SHOCK_TARGET_SHARE,
        "shock_magnitude":    S2_SHOCK_MAGNITUDE,
        "d_post":             S2_D_POST,
        "shock_step":         SCAN_SHOCK_STEP,
        "demographic_blocks": demographic_blocks,
        "shock_targeting":    "lowest_x",   # ısınmayı etkilemez — sabit
        "sampling_mode":      S2_SAMPLING_MODE,
    }

    model = AnxietyModel(**params)
    model.run()

    df = model.datacollector.get_model_vars_dataframe().reset_index()
    df.rename(columns={"index": "step"}, inplace=True)

    # t=90..99 mean_x ortalaması
    window_rows = df[df["step"].isin(PRE_SHOCK_WINDOW)]["mean_x"]
    if len(window_rows) == 0:
        # Fallback: son kayıtlı değer (kısa koşularda DataCollector eksik olursa)
        return float(df["mean_x"].iloc[-1])
    return float(window_rows.mean())


# ---------------------------------------------------------------------------
# Ana fonksiyon
# ---------------------------------------------------------------------------

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    n_total   = len(SCAN_SEEDS) * len(SCAN_DEMOGRAPHIC_BLOCKS)
    est_total = n_total * _EST_RUN_S

    def _fmt_time(sec: float) -> str:
        if sec < 120:
            return f"{sec:.0f} saniye"
        if sec < 3600:
            return f"{sec/60:.1f} dakika"
        return f"{sec/3600:.1f} saat"

    print(SEPARATOR)
    print("  BASIN SCAN — seed 15-79, T=100, şoksuz")
    print(f"  {len(SCAN_SEEDS)} seed × 2 yapı = {n_total} koşu")
    print(f"  Tahmini süre: {_fmt_time(est_total)}  (~{_EST_RUN_S:.0f}s/koşu@T=100)")
    print(f"  Calm eşiği: pre_shock_mean < {CALM_THRESHOLD}")
    print(f"  Pencere: t={PRE_SHOCK_WINDOW[0]}..{PRE_SHOCK_WINDOW[-1]}")
    print(f"  Özdeşlik garantisi: BASE_PARAMS run_experiment_s2'den import edildi")
    print(SEPARATOR)

    records:    list[dict] = []
    wall_times: list[float] = []
    idx = 0

    for db in SCAN_DEMOGRAPHIC_BLOCKS:
        for seed in SCAN_SEEDS:
            idx += 1
            t0 = time.perf_counter()
            pre_mean = _run_warmup(demographic_blocks=db, seed=seed)
            elapsed  = time.perf_counter() - t0
            wall_times.append(elapsed)

            clf = "calm" if pre_mean < CALM_THRESHOLD else "anxious"
            records.append({
                "seed":               seed,
                "demographic_blocks": db,
                "pre_shock_mean":     round(pre_mean, 5),
                "classification":     clf,
            })

            # Her 10 koşuda bir ilerleme logu
            if idx % 10 == 0 or idx == n_total:
                avg_s   = float(np.mean(wall_times))
                rem     = n_total - idx
                print(
                    f"  [{idx:3d}/{n_total}] blocks={str(db):<5} seed={seed:3d}  "
                    f"pre_mean={pre_mean:.3f} ({clf})  {elapsed:.1f}s  "
                    f"kalan~{_fmt_time(avg_s * rem)}"
                )

    # -----------------------------------------------------------------------
    # CSV çıktısı
    # -----------------------------------------------------------------------
    df_scan = pd.DataFrame(records)
    df_scan.to_csv(OUTPUT_CSV, index=False)
    print(f"\n  Tarama CSV kaydedildi: {OUTPUT_CSV}  ({len(df_scan)} satır)")

    # -----------------------------------------------------------------------
    # Yapı başına özet + calm_seeds.json
    # -----------------------------------------------------------------------
    calm_seeds_out: dict[str, list[int]] = {}

    print(f"\n{SEPARATOR}")
    print("  SONUÇ ÖZETİ")
    print(SEPARATOR)

    # S2 ansambl bulgusuyla karşılaştırma: seeds 0-14'te P(high)≈%66 → calm≈%34 beklenti
    print("  Not: S2 ansambl bulgusunda P(high)≈0.66 → beklenen calm oranı ~%34")
    print()

    for db in SCAN_DEMOGRAPHIC_BLOCKS:
        subset = df_scan[df_scan["demographic_blocks"] == db]
        n_calm    = int((subset["classification"] == "calm").sum())
        n_anxious = int((subset["classification"] == "anxious").sum())
        calm_rate = n_calm / len(subset) if len(subset) > 0 else float("nan")

        calm_list = subset[subset["classification"] == "calm"]["seed"].tolist()
        # İlk MAX_CALM_PER_BLOCK tanesini al
        selected  = calm_list[:MAX_CALM_PER_BLOCK]

        key = "blocks_true" if db else "blocks_false"
        calm_seeds_out[key] = selected

        label = f"blocks={db}"
        print(f"  {label}:  calm={n_calm}  anxious={n_anxious}  "
              f"calm_oranı={calm_rate:.2f}  (beklenti ~0.34)")

        if n_calm < MAX_CALM_PER_BLOCK:
            print(f"  UYARI: {label} için yalnızca {n_calm} sakin seed bulundu "
                  f"(hedef {MAX_CALM_PER_BLOCK}) — listenin tamamı kullanılıyor.")

        print(f"  Seçilen sakin seed'ler ({len(selected)} adet): {selected}")
        print()

    # JSON çıktısı
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(calm_seeds_out, f, indent=2)
    print(f"  calm_seeds.json kaydedildi: {OUTPUT_JSON}")
    print(f"  blocks_false: {len(calm_seeds_out['blocks_false'])} seed")
    print(f"  blocks_true : {len(calm_seeds_out['blocks_true'])} seed")
    print(SEPARATOR)
    print()
    print("  Sonraki adım:")
    print("    python diagnose_asymmetry.py")
    print("    python run_experiment_s2.py --seed-file data/processed/calm_seeds.json")
    print(SEPARATOR)


if __name__ == "__main__":
    main()
