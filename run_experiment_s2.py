# =============================================================================
# ARAŞTIRMACI NOTU: Bu script ajanlar tarafından ÇALIŞTIRILMAZ.
# Sadece araştırmacı (Volkan Aşkun) kendi yerel Python ortamında çalıştırır.
# RESEARCHER NOTE: This script is run by the researcher in their local
# environment, NOT by any agent or automated system (CLAUDE.md §HiTL rule).
#
# Örnek kullanım / Example usage:
#   python run_experiment_s2.py                 # tüm 90 koşu (15 seed × 6 hücre)
#   python run_experiment_s2.py --seeds 5       # 5 seed × 6 hücre = 30 koşu
#   python run_experiment_s2.py --fresh         # mevcut CSV'leri yedekle, sıfırdan başla
#   python run_experiment_s2.py --seeds 10 --fresh
# =============================================================================

"""
run_experiment_s2.py — Study 2 tam deney koşucusu.

Deney Tasarımı:
  6 hücre: demographic_blocks ∈ {False, True}
         × shock_targeting    ∈ {"lowest_x", "random", "demographic"}

  Her hücrede sampling_mode="joint" — gerekçe: β dağılımı ve demografik
  attribute'lar tüm hücrelerde aynı yöntemle örneklenmeli.  Örnekleme farkı
  (marginal vs joint) hedefleme ve yapı etkilerini gizleyebilir; izolasyon
  için tüm hücrelerde joint sabitlendi (run_pilot_s2.py docstring §NEDEN).

  Default: 15 seed × 6 hücre = 90 koşu.  --seeds N ile ayarlanabilir.
  T=1000, network_type="sbm", şok baseline (share=0.27, magnitude=0.40, d_post=1.2).

Çıktılar:
  data/processed/experiment_s2_results.csv — per-step metrikler (artımlı append)
  data/processed/experiment_s2_agents.csv  — ajan-düzeyi özet (artımlı append)

Analiz için kritik not (analiz aşaması bu notu görmelidir):
  Pilot gözlemi: bant permütasyonu × eşitsiz blok boyutları nedeniyle ısınma
  sonu durumu (t=99 mean_x, F) seed'ler arasında güçlü değişir.  Analiz
  şok-öncesi duruma (t=99 mean_x) KOŞULLANMALIDIR; aksi hâlde hedefleme
  farkları başlangıç koşuluyla karışır.

  Aynı seed + aynı ağ yapısı (demographic_blocks) hücreleri özdeş ısınma
  paylaşır (joint örnekleme + aynı seed → aynı ağ, aynı β, aynı t=0 fikirleri).
  Bu sayede shock_targeting kontrastı seed-içi EŞLEŞTİRİLMİŞ tasarım olarak
  analiz edilebilir: karıştırıcı ısınma varyansı doğal olarak iptal olur.

Ajan-düzeyi CSV gerekçesi:
  Alt-grup P(high) analizi (eğitim/kohort/istihdam/cinsiyet), doğrudan vurulan
  (shocked=True) vs bulaşma yoluyla kaygılanan ajan ayrımı ve demografik
  assortativity hesaplaması per-step toplu veriden yapılamaz; ajan başına
  x_final + demografik profil gerektiren bu analizler experiment_s2_agents.csv
  olmadan mümkün değildir (CLAUDE.md S2.4).
"""

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

# JSON formatında yapılandırılmış loglama — üretim modülü konvansiyonu
logging.basicConfig(
    level=logging.INFO,
    format='{"time": "%(asctime)s", "level": "%(levelname)s", "msg": "%(message)s"}',
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

# Model paketi proje kökünden import edilebilir olmalı
sys.path.insert(0, str(Path(__file__).parent))

from model import AnxietyModel  # noqa: E402


# ---------------------------------------------------------------------------
# Konfigürasyon — run_experiment.py BASE_PARAMS ile senkronize
# (değişirse orada da güncelle)
# ---------------------------------------------------------------------------

BASE_PARAMS = {
    "n_agents":        200,
    "n_sample":        3,
    "d":               0.8,
    "sigma":           0.08,
    "k":               2,
    "rewiring":        True,
    "rewire_prob":     0.10,
    "shock_step":      100,
    "T":               1000,
    "data_dir":        "data",
    "sbm_n_blocks":    4,
    "sbm_p_intra":     0.30,
    "sbm_p_inter":     0.03,
    "ba_m":            2,
    "beta_scale":      5.0,
    "belief_integration": "paper",
    "wvs_item":        "Q110",
}

# Study 2 sabitleri
S2_NETWORK_TYPE       = "sbm"
S2_SAMPLING_MODE      = "joint"
S2_UPDATE_RULE        = "conformity"
S2_SHOCK_TARGET_SHARE = 0.27
S2_SHOCK_MAGNITUDE    = 0.40
S2_D_POST             = 1.2
S2_SHOCK_STEP         = 100
S2_T                  = 1000

# Pilot ölçümü: ~45s @ T=300 → ~150s @ T=1000 (scale 1000/300 ≈ 3.33×)
_EST_RUN_S = 150.0

DEFAULT_N_SEEDS = 15

OUTPUT_DIR          = Path("data/processed")
OUTPUT_STEPS_FILE   = OUTPUT_DIR / "experiment_s2_results.csv"
OUTPUT_AGENTS_FILE  = OUTPUT_DIR / "experiment_s2_agents.csv"


# ---------------------------------------------------------------------------
# Senaryo listesi
# ---------------------------------------------------------------------------

def _build_scenarios(seeds: list[int]) -> list[dict]:
    """
    6 hücre × n_seeds kombinasyonunu liste olarak döndür.

    Döngü sırası: seed dışta, (db, st) içte — aynı seed'in 6 hücresi arka
    arkaya koşulur.  Eşleştirilmiş analiz perspektifinden bu sıra önemli değil
    (CSV seed kolonu ile sonradan gruplandırılır), ama ilerleme logunda aynı
    seed'in tüm hücrelerini birlikte görmek izlemeyi kolaylaştırır.
    """
    scenarios = []
    for seed in seeds:
        for db, st in product([False, True], ["lowest_x", "random", "demographic"]):
            scenarios.append({
                "demographic_blocks": db,
                "shock_targeting":    st,
                "seed":               seed,
            })
    return scenarios


def _build_scenarios_from_seed_file(seed_file: Path) -> list[dict]:
    """
    calm_seeds.json'dan blok-bağımlı seed listeleri oku ve senaryo listesi oluştur.

    JSON şeması: {"blocks_false": [seed, ...], "blocks_true": [seed, ...]}.
    blocks=False hücreleri blocks_false listesini, blocks=True hücreleri
    blocks_true listesini kullanır — yapı başına farklı seed setleri olabilir.

    Append notu: --seed-file ile koşulan seed'ler (15+) 0-14 aralığındaki
    ilk koşu seed'leriyle çakışmaz; mevcut CSV'lere doğrudan ekleme yapılabilir.

    Döngü sırası: seed dışta, (db, st) içte — aynı seed'in tüm hücreleri
    arka arkaya koşulur (eşleştirilmiş izleme için).
    """
    with open(seed_file, "r", encoding="utf-8") as f:
        seed_map = json.load(f)

    seeds_false: list[int] = seed_map.get("blocks_false", [])
    seeds_true:  list[int] = seed_map.get("blocks_true",  [])

    if not seeds_false and not seeds_true:
        raise ValueError(
            f"--seed-file {seed_file}: hem blocks_false hem blocks_true boş. "
            "Önce scan_basins.py'ı çalıştır."
        )

    targeting_values = ["lowest_x", "random", "demographic"]
    scenarios: list[dict] = []

    # Blok başına seed seti farklı olabilir; ikisinin birleşim-seed'lerini
    # tekrar etmemek için blok döngüsü dışta, seed döngüsü içte değil —
    # bunun yerine iki ayrı döngü.
    for seed in seeds_false:
        for st in targeting_values:
            scenarios.append({
                "demographic_blocks": False,
                "shock_targeting":    st,
                "seed":               seed,
            })

    for seed in seeds_true:
        for st in targeting_values:
            scenarios.append({
                "demographic_blocks": True,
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
    Bir koşu gerçekleştir; per-step ve ajan-düzeyi kayıt listelerini döndür.

    Per-step kayıtlar run_experiment.py şemasıyla uyumlu (experiment, seed,
    şok parametreleri) + Study 2 ek kolonları (demographic_blocks,
    shock_targeting, sampling_mode).

    Ajan kayıtları: model.get_agent_attributes_df() + shocked flag + x_final.
    Bulaşma yoluyla etkilenen ajanlar (shocked=False) da kayıt altına alınır;
    analiz aşaması bu ayrımla doğrudan-vurulan vs yayılma etkisini ölçer.
    """
    params = {
        **BASE_PARAMS,
        "T":                  S2_T,
        "seed":               seed,
        "network_type":       S2_NETWORK_TYPE,
        "update_rule":        S2_UPDATE_RULE,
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
    # Per-step metrikler
    # ------------------------------------------------------------------
    df_model = model.datacollector.get_model_vars_dataframe().reset_index()
    df_model.rename(columns={"index": "step"}, inplace=True)

    # Senaryo metadata — run_experiment.py şemasıyla uyumlu kolonlar önce
    df_model["experiment"]         = "s2"
    df_model["update_rule"]        = S2_UPDATE_RULE
    df_model["network_type"]       = S2_NETWORK_TYPE
    df_model["shock_target_share"] = S2_SHOCK_TARGET_SHARE
    df_model["d_post"]             = S2_D_POST
    df_model["shock_magnitude"]    = S2_SHOCK_MAGNITUDE
    df_model["rewire_prob"]        = BASE_PARAMS["rewire_prob"]
    df_model["sbm_p_inter"]        = BASE_PARAMS["sbm_p_inter"]
    df_model["seed"]               = seed
    # Study 2 ek kolonları
    df_model["demographic_blocks"] = demographic_blocks
    df_model["shock_targeting"]    = shock_targeting
    df_model["sampling_mode"]      = S2_SAMPLING_MODE

    step_records = df_model.to_dict("records")

    # ------------------------------------------------------------------
    # Ajan-düzeyi özet
    # shocked: node_id ∈ model.shocked_node_ids (Dimension A'da doğrudan vurulan)
    # x_final: koşu sonu anlık x değeri
    # ------------------------------------------------------------------
    shocked_set = set(model.shocked_node_ids)
    df_attrs = model.get_agent_attributes_df()   # node_id, x, beta, demografik alanlar

    df_attrs["x_final"]  = df_attrs["x"]         # koşu sonu x (run() bitti, değer kesin)
    df_attrs["shocked"]  = df_attrs["node_id"].isin(shocked_set)
    # Senaryo metadata
    df_attrs["experiment"]         = "s2"
    df_attrs["demographic_blocks"] = demographic_blocks
    df_attrs["shock_targeting"]    = shock_targeting
    df_attrs["sampling_mode"]      = S2_SAMPLING_MODE
    df_attrs["seed"]               = seed
    # Koşu sırasında kullanılan x sütunu artık x_final'e kopyalandı;
    # ham "x" kolonunu tutmak kafa karışıklığı yaratır — düşür
    df_attrs = df_attrs.drop(columns=["x"])

    agent_records = df_attrs.to_dict("records")

    return step_records, agent_records


# ---------------------------------------------------------------------------
# Artımlı CSV append
# ---------------------------------------------------------------------------

def _append_records(records: list[dict], output_file: Path) -> None:
    """Kayıtları output_file'a ekle; dosya yeniyse header yaz."""
    if not records:
        return
    df = pd.DataFrame(records)
    write_header = not output_file.exists()
    df.to_csv(output_file, mode="a", header=write_header, index=False)


# ---------------------------------------------------------------------------
# Başlangıç raporu
# ---------------------------------------------------------------------------

def _print_startup_report(scenarios: list[dict], n_seeds: int) -> None:
    n_cells   = 6
    n_total   = len(scenarios)
    est_total = n_total * _EST_RUN_S

    def _fmt(sec: float) -> str:
        if sec < 120:
            return f"{sec:.0f}s"
        if sec < 3600:
            return f"{sec/60:.1f} dk"
        return f"{sec/3600:.1f} saat"

    logger.info(
        "=== STUDY 2 EXPERIMENT START === "
        "hücreler=6 seeds=%d toplam_koşu=%d "
        "tahmini_süre=%s (pilot baz: ~%ds/koşu@T=1000)",
        n_seeds, n_total, _fmt(est_total), int(_EST_RUN_S),
    )
    logger.info(
        "Faktöriyel: demographic_blocks={False,True} × "
        "shock_targeting={lowest_x, random, demographic}  "
        "sampling_mode=joint (tüm hücrelerde sabit)"
    )
    logger.info(
        "Çıktılar: %s | %s",
        OUTPUT_STEPS_FILE, OUTPUT_AGENTS_FILE,
    )

    # Mevcut satır sayılarını logla (resume kontrolü)
    for fpath in (OUTPUT_STEPS_FILE, OUTPUT_AGENTS_FILE):
        if fpath.exists():
            try:
                n_rows = sum(1 for _ in open(fpath)) - 1
                logger.info("Mevcut dosya: %s (%d satır) — ekleme modunda", fpath, max(n_rows, 0))
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Ana fonksiyon
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Study 2 deney koşucusu — 2×3 faktöriyel × N seed."
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=DEFAULT_N_SEEDS,
        metavar="N",
        help=(
            f"Koşu başına seed sayısı: range(N). Varsayılan: {DEFAULT_N_SEEDS}. "
            "--seed-file verilirse yok sayılır (uyarı loglanır)."
        ),
    )
    parser.add_argument(
        "--seed-file",
        type=str,
        default=None,
        metavar="PATH",
        help=(
            "scan_basins.py çıktısı calm_seeds.json yolu. "
            "Verilirse --seeds yok sayılır; blok başına ayrı seed listesi kullanılır. "
            "Sonuçlar mevcut CSV'lere eklenir (seed'ler 15+ olduğundan 0-14 ile çakışmaz)."
        ),
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        default=False,
        help=(
            "Mevcut çıktı CSV'lerini timestamp'li yedeğe taşı ve sıfırdan başla. "
            "Yoksa mevcut dosyalara ekleme yapılır (kesintiden devam için)."
        ),
    )
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Senaryo listesi — seed-file modu veya standart mod
    # ------------------------------------------------------------------
    if args.seed_file is not None:
        seed_file_path = Path(args.seed_file)
        if not seed_file_path.exists():
            logger.error("--seed-file belirtildi ama dosya bulunamadı: %s", seed_file_path)
            sys.exit(1)
        if args.seeds != DEFAULT_N_SEEDS:
            logger.warning(
                "--seed-file ve --seeds birlikte verildi; --seeds yok sayılıyor. "
                "Seed listesi %s dosyasından okunuyor.", seed_file_path,
            )
        scenarios  = _build_scenarios_from_seed_file(seed_file_path)
        seed_mode  = f"seed-file ({seed_file_path})"
        n_seeds_label = f"dosyadan ({len(set(sc['seed'] for sc in scenarios))} benzersiz)"
    else:
        seeds      = list(range(args.seeds))
        scenarios  = _build_scenarios(seeds)
        seed_mode  = f"range({args.seeds})"
        n_seeds_label = str(args.seeds)

    total = len(scenarios)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --fresh: her iki çıktı dosyasını yedekle
    if args.fresh:
        ts = datetime.now().strftime("%Y%m%d_%H%M")
        for fpath in (OUTPUT_STEPS_FILE, OUTPUT_AGENTS_FILE):
            if fpath.exists():
                backup = fpath.with_name(
                    fpath.stem + f"_backup_{ts}" + fpath.suffix
                )
                fpath.rename(backup)
                logger.info("--fresh: %s → %s", fpath, backup)

    # Başlangıç raporu — seed-file modunda dosyadaki seed'leri de logla
    _print_startup_report(scenarios, n_seeds=len(set(sc["seed"] for sc in scenarios)))
    if args.seed_file:
        with open(args.seed_file, "r", encoding="utf-8") as _sf:
            _seed_map = json.load(_sf)
        logger.info(
            "seed-file modu: blocks_false=%s  blocks_true=%s",
            _seed_map.get("blocks_false", []),
            _seed_map.get("blocks_true",  []),
        )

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
        elapsed_run = time.perf_counter() - t0

        _append_records(step_records,  OUTPUT_STEPS_FILE)
        _append_records(agent_records, OUTPUT_AGENTS_FILE)

        wall_times.append(elapsed_run)

        # İlerleme tahmini — kayan ortalama
        avg_s          = float(np.mean(wall_times))
        remaining      = total - idx
        elapsed_total  = time.perf_counter() - t_run_start
        est_remaining  = avg_s * remaining

        def _fmt_h(sec: float) -> str:
            return f"{sec/3600:.1f}h" if sec >= 3600 else f"{sec/60:.0f}dk"

        logger.info(
            "[%3d/%d] blocks=%-5s targeting=%-11s seed=%2d — %.1fs "
            "(geçen: %s / kalan: ~%s)",
            idx, total,
            str(db), st, seed,
            elapsed_run,
            _fmt_h(elapsed_total),
            _fmt_h(est_remaining),
        )

    logger.info(
        "=== TAMAMLANDI === toplam_koşu=%d adım_csv=%s ajan_csv=%s",
        total, OUTPUT_STEPS_FILE, OUTPUT_AGENTS_FILE,
    )


if __name__ == "__main__":
    main()
