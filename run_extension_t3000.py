# =============================================================================
# ARAŞTIRMACI NOTU: Bu script ajanlar tarafından ÇALIŞTIRILMAZ.
# Sadece araştırmacı (Volkan Aşkun) kendi yerel Python ortamında çalıştırır.
# RESEARCHER NOTE: This script is run by the researcher in their local environment,
# NOT by any agent or automated system (CLAUDE.md Human-in-the-Loop rule).
#
# Çalıştırma / Run:
#   cd "C:\Users\Volkan\Desktop\Santa FE Turkiye"
#   python run_extension_t3000.py                # tüm 3 hücre × 10 seed = 30 koşu
#   python run_extension_t3000.py --seeds 5      # 5 seed → 15 koşu (~2.1 saat)
# =============================================================================

"""
run_extension_t3000.py — Asymptotic behaviour extension (T=3000).

PURPOSE
-------
The main experiment grid (run_experiment.py) uses T=1000.  In three boundary
cells identified through late-drift analysis of Exp2 output, a non-trivial
fraction of runs (≈5/10) were still migrating between basins at t=1000.
This extension reruns those cells with T=3000 to support the long-horizon
claim in the paper and to provide robustness for peer review.

CELL SELECTION RATIONALE (from Exp2 post-hoc analysis, conformity + SBM)
-------------------------------------------------------------------------
Three cells selected by the criterion: ≥5/10 seeds showing |drift(t900→t1000)| > 0.05
(late-period migration still ongoing at T=1000 end of horizon):

  Cell 1: share=0.27, d_post=0.9, magnitude=0.40
          "Loose-lock zone" — weak post-shock conformity pressure; P(high) ≈ 0.57
          at T=1000 but migration ongoing in 5/10 seeds.
          Expected: longer horizon reveals whether convergence is to low or high basin.

  Cell 2: share=0.20, d_post=0.9, magnitude=0.40
          "Loose-lock zone, reduced exposure" — smaller shocked fraction reduces
          initial high-basin pull; 5/10 seeds migrating at T=1000.
          Contrast with Cell 1 isolates share effect at fixed d_post.

  Cell 3: share=0.35, d_post=1.5, magnitude=0.55
          "All-max corner contrast" — maximum shock intensity and pressure.
          Despite strong initial shock, 5/10 seeds still migrating at T=1000.
          Tests whether high conformity pressure truly locks the system faster
          or whether stochastic noise delays convergence even here.

All other parameters: identical to BASE_PARAMS in run_experiment.py (T=1000
→ T=3000 is the only change).  Same seeds 0-9 as the main grid ensure
the extension runs on the same initial conditions and are directly comparable.

RUNTIME ESTIMATE
----------------
Pilot benchmark: conformity+SBM T=300 ≈ 63 s → T=1000 ≈ 209 s.
T=3000 ≈ 3 × 209 ≈ 627 s per run (linear extrapolation; in-place rewiring
optimisation may reduce this; treat as conservative upper bound).
30 runs × 627 s ≈ 5.2 h.   With --seeds 5: 15 × 627 ≈ 2.6 h.
(Pilot reference: run_pilot.py T=300 benchmark 2026-07.)

CHECKPOINTING
-------------
Each completed run is appended immediately to the output CSV so that a
mid-run crash loses at most one run's data — same pattern as run_experiment.py.
"""

import argparse
import logging
import sys
import time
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


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# All values copied from run_experiment.py BASE_PARAMS; T overridden to 3000.
# If BASE_PARAMS changes in run_experiment.py, update here too.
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

EXTENSION_T = 3000
DEFAULT_N_SEEDS = 10

# Three boundary cells (see docstring for selection rationale)
EXTENSION_CELLS = [
    {"shock_target_share": 0.27, "d_post": 0.9, "shock_magnitude": 0.40},
    {"shock_target_share": 0.20, "d_post": 0.9, "shock_magnitude": 0.40},
    {"shock_target_share": 0.35, "d_post": 1.5, "shock_magnitude": 0.55},
]

OUTPUT_DIR = Path("data/processed")
OUTPUT_FILE = OUTPUT_DIR / "extension_results_t3000.csv"

# Conservative per-run estimate (T=3000 linear extrapolation from pilot)
_EST_PER_RUN_S = 627.0


# ---------------------------------------------------------------------------
# CSV append helper
# ---------------------------------------------------------------------------

def _append_records(records: list[dict]) -> None:
    """Append one run's rows; write header only when file does not yet exist."""
    if not records:
        return
    df = pd.DataFrame(records)
    write_header = not OUTPUT_FILE.exists()
    df.to_csv(OUTPUT_FILE, mode="a", header=write_header, index=False)


# ---------------------------------------------------------------------------
# Single run
# ---------------------------------------------------------------------------

def run_single(
    shock_target_share: float,
    d_post: float,
    shock_magnitude: float,
    seed: int,
) -> list[dict]:
    """Run one T=3000 scenario and return per-step records."""
    params = {
        **BASE_PARAMS,
        "T": EXTENSION_T,
        "update_rule": "conformity",
        "network_type": "sbm",
        "shock_target_share": shock_target_share,
        "d_post": d_post,
        "shock_magnitude": shock_magnitude,
        "seed": seed,
    }

    model = AnxietyModel(**params)
    model.run()

    df = model.datacollector.get_model_vars_dataframe().reset_index()
    df.rename(columns={"index": "step"}, inplace=True)

    # Metadata — schema matches run_experiment.py for easy concatenation
    df["experiment"] = "ext_t3000"
    df["update_rule"] = "conformity"
    df["network_type"] = "sbm"
    df["shock_target_share"] = shock_target_share
    df["d_post"] = d_post
    df["shock_magnitude"] = shock_magnitude
    df["rewire_prob"] = BASE_PARAMS["rewire_prob"]
    df["sbm_p_inter"] = BASE_PARAMS["sbm_p_inter"]
    df["seed"] = seed
    df["T"] = EXTENSION_T

    return df.to_dict("records")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Asymptotic behaviour extension run at T=3000."
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=DEFAULT_N_SEEDS,
        metavar="N",
        help=f"Number of seeds to use (0 to N-1). Default: {DEFAULT_N_SEEDS}.",
    )
    args = parser.parse_args()
    seeds = list(range(args.seeds))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    total_runs = len(EXTENSION_CELLS) * len(seeds)
    est_total_h = total_runs * _EST_PER_RUN_S / 3600.0

    logger.info(
        "=== EXTENSION T=%d START === cells=%d seeds=%d total_runs=%d "
        "est_total=%.1fh (%.0fs/run)",
        EXTENSION_T, len(EXTENSION_CELLS), len(seeds), total_runs,
        est_total_h, _EST_PER_RUN_S,
    )

    if OUTPUT_FILE.exists():
        existing_rows = sum(1 for _ in open(OUTPUT_FILE)) - 1
        logger.info(
            "Output file exists: %s (%d rows) — appending",
            OUTPUT_FILE, max(existing_rows, 0),
        )

    wall_times: list[float] = []
    run_idx = 0
    t_global_start = time.perf_counter()

    for cell in EXTENSION_CELLS:
        share = cell["shock_target_share"]
        d_post = cell["d_post"]
        mag = cell["shock_magnitude"]

        for seed in seeds:
            run_idx += 1
            t0 = time.perf_counter()

            records = run_single(
                shock_target_share=share,
                d_post=d_post,
                shock_magnitude=mag,
                seed=seed,
            )
            _append_records(records)

            elapsed_run = time.perf_counter() - t0
            wall_times.append(elapsed_run)

            avg_s = float(np.mean(wall_times))
            remaining_runs = total_runs - run_idx
            elapsed_total = time.perf_counter() - t_global_start
            est_remaining = avg_s * remaining_runs

            def _fmt(sec: float) -> str:
                return f"{sec/3600:.1f}h" if sec >= 3600 else f"{sec/60:.0f}min"

            logger.info(
                "[%2d/%d] ext_t3000 conformity sbm "
                "share=%.2f d_post=%.1f mag=%.2f seed=%d — %.1fs "
                "(geçen: %s / tahmini kalan: %s)",
                run_idx, total_runs,
                share, d_post, mag, seed,
                elapsed_run,
                _fmt(elapsed_total),
                _fmt(est_remaining),
            )

    logger.info(
        "=== EXTENSION DONE === total_runs=%d output=%s",
        total_runs, OUTPUT_FILE,
    )


if __name__ == "__main__":
    main()
