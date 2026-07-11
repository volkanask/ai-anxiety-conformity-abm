# =============================================================================
# ARAŞTIRMACI NOTU: Bu script ajanlar tarafından ÇALIŞTIRILMAZ.
# Sadece araştırmacı (Volkan Aşkun) kendi yerel Python ortamında çalıştırır.
# RESEARCHER NOTE: This script is run by the researcher in their local
# environment, NOT by any agent or automated system (CLAUDE.md §HiTL rule).
#
# Çalıştırma komutu / Run command:
#   cd "C:\Users\Volkan\Desktop\Santa FE Turkiye"
#   python diagnose_asymmetry.py
# =============================================================================

"""
diagnose_asymmetry.py — Study 2 ısınma yukarı-yanlılığının kaynak izolasyonu.

BAĞLAM:
  Seed 0-14 ansamblinde ısınmaların ~%66'sı kaygılı havzaya (mean_x > 0.5)
  oturuyor; S1'deki %66-high bulgusuyla tutarlı ama SBM+demographic konfigüras-
  yonunda mekanizma belirsiz.  Bu script dört varyantla yukarı-yanlılığın
  kaynağını izole eder.

VARYANTLAR (demographic_blocks=True, joint, şoksuz, T=300):
  (a) control             — standart konfigürasyon.
  (b) mirrored            — model kurulduktan sonra, ilk adımdan ÖNCE tüm ajan
                             x'leri 1−x_i yapılır (post-init mutasyon, model/
                             paketine dokunulmadan — run_diagnostic_ba.py deseni).
                             AYNA TESTİ: eğer dinamik simetrikse bu varyant
                             simetrik biçimde AŞAĞI kaymalı.
  (c) const_beta          — tüm ajanların beta'sı 2.0'a sabitlenir (post-init).
                             β heterojenliği/kovaryansı devre dışı.
  (d) mirrored_const_beta — (b) + (c) birleşimi.

YORUM REHBERİ (bu bulguları nasıl oku):
  1. (b) simetrik aşağı + (a) yukarı  →  asimetri başlangıç konfigürasyonu
     veya β kovaryansından geliyor; güncelleme kuralı/gürültü kendiliğinden
     yanlı değil (mekanizma simetrik).
  2. (b) de yukarı kayıyor            →  güncelleme kuralı veya gürültü içsel
     olarak yukarı yanlı.  Truncated-normal [0,1] sınır davranışı şüphelisi:
     0'a yakın değerler 0'da kırpılır, negatif gürültü emilir → ortalama yukarı
     çekilir (σ=0.08 küçük ama n=3 örneklemede birikir).
  3. (c) asimetriyi öldürüyor          →  sürücü β heterojenliği; eğitim×liyakat
     kovaryansı (joint örneklemeden gelen) havza seçimini etkilemiş.
  4. (d) = (b) + (c) kombinasyonu geri kalan etkileri ayırır.

TASARIM:
  - Post-init mutasyon: model.agents üzerinde doğrudan x / beta mutasyonu;
    model/ paketine dokunulmaz (run_diagnostic_ba.py'daki aynı desen).
  - Şoksuz: shock_step=10**9, şok ateşlenmiyor.
  - Seeds: {15, 16, 17, 18, 19} — scan_basins.py kapsamıyla örtüşür,
    varyant başına seed-ortalama drift karşılaştırması için yeterli n.
  - T=300: ısınma dinamiğini görmek için yeterli, hızlı.

Çıktılar:
  stdout      — tablo + varyant başına seed-ortalama drift
  data/processed/diagnostic_asymmetry.csv — ham per-step seri

print() istisnası: araştırmacı göz taraması; run_pilot.py precedenti.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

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

DIAG_SEEDS        = [15, 16, 17, 18, 19]
DIAG_T            = 300
DIAG_SHOCK_STEP   = 10 ** 9          # şok hiç ateşlenmesin
CONST_BETA_VALUE  = 2.0              # (c) ve (d) varyantlarında sabit β
CHECKPOINT_STEPS  = [0, 50, 100, 200, 300]

OUTPUT_DIR  = Path("data/processed")
OUTPUT_FILE = OUTPUT_DIR / "diagnostic_asymmetry.csv"
SEPARATOR   = "=" * 72

VARIANTS = ["control", "mirrored", "const_beta", "mirrored_const_beta"]


# ---------------------------------------------------------------------------
# Post-init mutasyon yardımcıları (model/ paketine dokunulmaz)
# ---------------------------------------------------------------------------

def _mirror_opinions(model: AnxietyModel) -> None:
    """
    Tüm ajan x'lerini 1 − x_i ile değiştir (post-init, pre-run).

    Başlangıç dağılımının ayna görüntüsü: ortalama korunur (mean → 1−mean),
    varyans ve blok yapısı korunur.  Dinamik simetrikse bu varyant
    orijinalle simetrik biçimde ters yönde kaymalı.
    """
    for agent in model.agents:
        agent.x = float(np.clip(1.0 - agent.x, 0.0, 1.0))


def _set_const_beta(model: AnxietyModel, beta_val: float = CONST_BETA_VALUE) -> None:
    """
    Tüm ajan beta'larını sabit bir değere ayarla (post-init, pre-run).

    β heterojenliği ve eğitim×liyakat kovaryansını devre dışı bırakır.
    Asimetri yok olursa sürücü β kovaryansıdır (joint örneklemeden geliyor).
    """
    for agent in model.agents:
        agent.beta = beta_val


# ---------------------------------------------------------------------------
# Tek varyant koşusu
# ---------------------------------------------------------------------------

def _run_variant(variant: str, seed: int) -> tuple[list[dict], float]:
    """
    Bir varyant × seed koşusu: model kur, post-init mutasyon uygula, koş.

    Parametreler run_experiment_s2 ile özdeş (import garantisi).
    demographic_blocks=True: asimetri Study 2 konfigürasyonunda izole ediliyor.
    """
    params = {
        **BASE_PARAMS,
        "T":                  DIAG_T,
        "seed":               seed,
        "network_type":       S2_NETWORK_TYPE,
        "update_rule":        S2_UPDATE_RULE,
        "shock_target_share": S2_SHOCK_TARGET_SHARE,
        "shock_magnitude":    S2_SHOCK_MAGNITUDE,
        "d_post":             S2_D_POST,
        "shock_step":         DIAG_SHOCK_STEP,
        "demographic_blocks": True,          # Study 2 konfigürasyonu
        "shock_targeting":    "lowest_x",    # ısınmayı etkilemez
        "sampling_mode":      S2_SAMPLING_MODE,
    }

    model = AnxietyModel(**params)

    # Post-init mutasyonlar (model/ paketine dokunulmaz)
    if variant in ("mirrored", "mirrored_const_beta"):
        _mirror_opinions(model)
    if variant in ("const_beta", "mirrored_const_beta"):
        _set_const_beta(model)

    t0 = time.perf_counter()
    model.run()
    elapsed = time.perf_counter() - t0

    df = model.datacollector.get_model_vars_dataframe().reset_index()
    df.rename(columns={"index": "step"}, inplace=True)

    records = []
    for _, row in df.iterrows():
        records.append({
            "variant":  variant,
            "seed":     seed,
            "step":     int(row["step"]),
            "mean_x":   round(float(row.get("mean_x", float("nan"))), 5),
            "F":        round(float(row.get("F",      float("nan"))), 5),
        })
    return records, elapsed


# ---------------------------------------------------------------------------
# Ana fonksiyon
# ---------------------------------------------------------------------------

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    n_total = len(VARIANTS) * len(DIAG_SEEDS)
    print(SEPARATOR)
    print("  ASYMMETRY DIAGNOSIS — Study 2 ısınma yukarı-yanlılığı izolasyonu")
    print(f"  {len(VARIANTS)} varyant × {len(DIAG_SEEDS)} seed = {n_total} koşu")
    print(f"  T={DIAG_T}, şoksuz (shock_step=10**9), demographic_blocks=True")
    print(f"  Seeds: {DIAG_SEEDS}")
    print(f"  Tahmini süre: ~{n_total * 15:.0f}s (~15s/koşu@T=300)")
    print(SEPARATOR)

    all_records: list[dict] = []
    # {variant: {seed: drift}}  — drift = mean_x[t=300] − mean_x[t=0]
    drift_table: dict[str, dict[int, float]] = {v: {} for v in VARIANTS}

    idx = 0
    for variant in VARIANTS:
        print(f"\n>>> Varyant: {variant.upper()}")
        print(f"    {'seed':>4}  {'t=0':>7}  {'t=50':>7}  {'t=100':>7}  "
              f"{'t=200':>7}  {'t=300':>7}  {'drift':>7}  {'sn':>5}")
        print(f"    {'----':>4}  {'-------':>7}  {'-------':>7}  {'-------':>7}  "
              f"{'-------':>7}  {'-------':>7}  {'-------':>7}  {'----':>5}")

        for seed in DIAG_SEEDS:
            idx += 1
            records, elapsed = _run_variant(variant, seed)
            all_records.extend(records)

            # Checkpoint değerlerini çek
            df_v = pd.DataFrame(records)
            def _get(t: int) -> float:
                row = df_v[df_v["step"] == t]["mean_x"]
                return float(row.iloc[0]) if len(row) > 0 else float("nan")

            vals = {t: _get(t) for t in CHECKPOINT_STEPS}
            drift = vals[300] - vals[0]
            drift_table[variant][seed] = drift

            print(
                f"    {seed:>4}  "
                + "  ".join(f"{vals[t]:>7.4f}" for t in CHECKPOINT_STEPS)
                + f"  {drift:>+7.4f}  {elapsed:>4.1f}s"
            )

    # -----------------------------------------------------------------------
    # Varyant başına seed-ortalama drift özeti
    # -----------------------------------------------------------------------
    print(f"\n{SEPARATOR}")
    print("  VARYANT BAŞINA SEED-ORTALAMA DRIFT (mean_x[t=300] − mean_x[t=0])")
    print(SEPARATOR)
    print(f"  {'Varyant':<24}  {'Ort. drift':>10}  {'Yorum'}")
    print(f"  {'-'*24}  {'-'*10}  {'------'}")
    for variant in VARIANTS:
        drifts = list(drift_table[variant].values())
        avg_drift = float(np.mean(drifts)) if drifts else float("nan")
        if variant == "control":
            note = "↑ yüksekse asimetri var"
        elif variant == "mirrored":
            note = "simetrik ↓ beklenti — değilse kural/gürültü yanlı"
        elif variant == "const_beta":
            note = "asimetri düştüyse → sürücü β kovaryansı"
        else:
            note = "(b)+(c) artık etkileri izole eder"
        print(f"  {variant:<24}  {avg_drift:>+10.4f}  {note}")

    print()
    print("  Yorum rehberi için bu dosyanın docstring'ini oku.")
    print(SEPARATOR)

    # -----------------------------------------------------------------------
    # Ham seri CSV
    # -----------------------------------------------------------------------
    df_all = pd.DataFrame(all_records)
    df_all.to_csv(OUTPUT_FILE, index=False)
    print(f"\n  Ham seri kaydedildi: {OUTPUT_FILE}  ({len(df_all)} satır)")
    print(SEPARATOR)


if __name__ == "__main__":
    main()
