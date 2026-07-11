# =============================================================================
# ARAŞTIRMACI NOTU: Bu script ajanlar tarafından ÇALIŞTIRILMAZ.
# Sadece araştırmacı (Volkan Aşkun) kendi yerel Python ortamında çalıştırır.
# RESEARCHER NOTE: This script is run by the researcher in their local environment,
# NOT by any agent or automated system (CLAUDE.md Human-in-the-Loop rule).
#
# Örnek kullanım / Example usage:
#   python run_experiment.py                 # tüm deneyler (Exp1+2+3)
#   python run_experiment.py --exp 1 2      # sadece Exp1 ve Exp2
#   python run_experiment.py --exp 3        # sadece Exp3
#   python run_experiment.py --fresh        # mevcut CSV'yi yedekle, sıfırdan başla
#   python run_experiment.py --exp 3 --fresh
# =============================================================================

"""
run_experiment.py — Experiment runner for the AI Job Anxiety ABM.

Three experiments:

  Exp1 — Conformity vs. DeGroot × SBM vs. BA
         Primary hypothesis test.
         2 rules × 2 topologies × 10 seeds = 40 runs.

  Exp2 — Shock parameter sensitivity (conformity + SBM only)
         Grid: shock_target_share ∈ {0.20, 0.27, 0.35}
               d_post             ∈ {0.9, 1.2, 1.5}
               shock_magnitude    ∈ {0.25, 0.40, 0.55}
         Baseline cell (0.27, 1.2, 0.40) skipped (already in Exp1).
         26 cells × 10 seeds = 260 runs.

  Exp3 — Echo-chamber structural sweep (conformity + SBM only)
         Grid: rewire_prob  ∈ {0.10, 0.30, 0.50}
               sbm_p_inter  ∈ {0.005, 0.01, 0.03}
         Baseline cell (0.10, 0.03) skipped (already in Exp1).
         8 cells × 10 seeds = 80 runs.
         Goal: measure whether assortative rewiring can sustain echo chambers
         across levels of initial inter-block connectivity.

Total grid (all three): 40 + 260 + 80 = 380 runs.

Runtime estimate (pilot benchmark, T=300 extrapolated to T=1000):
  conformity run ≈ 168 s, degroot run ≈ 28 s  (see run_pilot.py pilot reference)
  Exp1: 20 conformity × 168 + 20 degroot × 28 ≈ 3920 s ≈ 1.1 h
  Exp2: 260 conformity × 168 ≈ 12.2 h
  Exp3:  80 conformity × 168 ≈ 3.7 h
  Total ≈ 17 h  (upper bound; in-place rewiring optimisation may reduce this)

Checkpointing: each completed scenario (params × seed) is appended to the
output CSV immediately, so a mid-run crash loses at most one run's data.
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

# Structured JSON logging — matches project convention (no print() in production code)
logging.basicConfig(
    level=logging.INFO,
    format='{"time": "%(asctime)s", "level": "%(levelname)s", "msg": "%(message)s"}',
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

# Ensure model package is importable when running from project root
sys.path.insert(0, str(Path(__file__).parent))

from model import AnxietyModel  # noqa: E402


# ---------------------------------------------------------------------------
# Experiment configuration — single source of truth for all three experiments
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
    "T": 1000,
    "data_dir": "data",
    "sbm_n_blocks": 4,
    "sbm_p_intra": 0.30,
    "sbm_p_inter": 0.03,
    "ba_m": 2,
    "beta_scale": 5.0,
    # Literal Sec 1.3.2 personal belief integration (PDF-verified default).
    # Use "two-level" only for sensitivity analysis runs.
    "belief_integration": "paper",
    # WVS Wave 7 item for β mapping: "Q110" (meritocracy/hard-work belief, default)
    # or "Q108" (individual vs government responsibility) for sensitivity analysis.
    "wvs_item": "Q110",
}

N_REPLICATES = 10
SEEDS = list(range(N_REPLICATES))

# Exp2 sensitivity grid values
SHOCK_TARGET_SHARES = [0.20, 0.27, 0.35]
D_POST_VALUES = [0.9, 1.2, 1.5]
SHOCK_MAGNITUDES = [0.25, 0.40, 0.55]

# Exp3 structural echo-chamber sweep
EXP3_REWIRE_PROBS = [0.10, 0.30, 0.50]
EXP3_P_INTER_VALUES = [0.005, 0.01, 0.03]

# Baseline values shared by Exp1/2 — written into every row for CSV consistency
BASELINE_SHOCK_SHARE = 0.27
BASELINE_D_POST = 1.2
BASELINE_SHOCK_MAG = 0.40
BASELINE_REWIRE_PROB = BASE_PARAMS["rewire_prob"]   # 0.10
BASELINE_P_INTER = BASE_PARAMS["sbm_p_inter"]       # 0.03

OUTPUT_DIR = Path("data/processed")
OUTPUT_FILE = OUTPUT_DIR / "experiment_results.csv"

# Per-run wall-clock estimates from pilot benchmark (T=300 → T=1000 extrapolation).
# Pilot measured: conformity 62.7 s @ T=300 → × (1000/300) ≈ 209 s.
# With in-place rewiring optimisation coordinator expects ~168 s; degroot ~28 s.
# These are used only for the startup progress estimate — not hard constraints.
_EST_CONFORMITY_S = 168.0
_EST_DEGROOT_S = 28.0


# ---------------------------------------------------------------------------
# CSV schema helpers
# ---------------------------------------------------------------------------

def _scenario_metadata(
    experiment: str,
    update_rule: str,
    network_type: str,
    shock_target_share: float,
    d_post: float,
    shock_magnitude: float,
    rewire_prob: float,
    sbm_p_inter: float,
    seed: int,
) -> dict:
    """Return the fixed metadata columns attached to every per-step row."""
    return {
        "experiment": experiment,
        "update_rule": update_rule,
        "network_type": network_type,
        "shock_target_share": shock_target_share,
        "d_post": d_post,
        "shock_magnitude": shock_magnitude,
        "rewire_prob": rewire_prob,
        "sbm_p_inter": sbm_p_inter,
        "seed": seed,
    }


# ---------------------------------------------------------------------------
# Single-run function
# ---------------------------------------------------------------------------

def run_single(
    experiment: str,
    update_rule: str,
    network_type: str,
    shock_target_share: float,
    d_post: float,
    shock_magnitude: float,
    rewire_prob: float,
    sbm_p_inter: float,
    seed: int,
) -> list[dict]:
    """
    Execute one full simulation and return per-step metric records.

    All scenario metadata (including rewire_prob and sbm_p_inter) are written
    to every row so that the CSV schema is uniform across Exp1/2/3.
    """
    params = {
        **BASE_PARAMS,
        "update_rule": update_rule,
        "network_type": network_type,
        "shock_target_share": shock_target_share,
        "d_post": d_post,
        "shock_magnitude": shock_magnitude,
        "rewire_prob": rewire_prob,
        "sbm_p_inter": sbm_p_inter,
        "seed": seed,
    }

    model = AnxietyModel(**params)
    model.run()

    df_model = model.datacollector.get_model_vars_dataframe().reset_index()
    df_model.rename(columns={"index": "step"}, inplace=True)

    meta = _scenario_metadata(
        experiment=experiment,
        update_rule=update_rule,
        network_type=network_type,
        shock_target_share=shock_target_share,
        d_post=d_post,
        shock_magnitude=shock_magnitude,
        rewire_prob=rewire_prob,
        sbm_p_inter=sbm_p_inter,
        seed=seed,
    )
    for col, val in meta.items():
        df_model[col] = val

    return df_model.to_dict("records")


# ---------------------------------------------------------------------------
# Checkpointing: append one scenario's records to the output CSV
# ---------------------------------------------------------------------------

def _append_records(records: list[dict]) -> None:
    """Append one scenario's rows to OUTPUT_FILE; write header only if file is new."""
    if not records:
        return
    df = pd.DataFrame(records)
    write_header = not OUTPUT_FILE.exists()
    df.to_csv(OUTPUT_FILE, mode="a", header=write_header, index=False)


# ---------------------------------------------------------------------------
# Scenario lists
# ---------------------------------------------------------------------------

def _build_exp1_scenarios() -> list[dict]:
    """Conformity vs. DeGroot × SBM vs. BA — 40 runs."""
    scenarios = []
    for update_rule, network_type in product(
        ["conformity", "degroot"],
        ["sbm", "ba"],
    ):
        for seed in SEEDS:
            scenarios.append(dict(
                experiment="exp1",
                update_rule=update_rule,
                network_type=network_type,
                shock_target_share=BASELINE_SHOCK_SHARE,
                d_post=BASELINE_D_POST,
                shock_magnitude=BASELINE_SHOCK_MAG,
                rewire_prob=BASELINE_REWIRE_PROB,
                sbm_p_inter=BASELINE_P_INTER,
                seed=seed,
            ))
    return scenarios


def _build_exp2_scenarios() -> list[dict]:
    """Shock sensitivity grid — 260 runs (baseline cell excluded)."""
    scenarios = []
    for target_share, d_post_val, shock_mag in product(
        SHOCK_TARGET_SHARES, D_POST_VALUES, SHOCK_MAGNITUDES
    ):
        if (target_share, d_post_val, shock_mag) == (BASELINE_SHOCK_SHARE, BASELINE_D_POST, BASELINE_SHOCK_MAG):
            continue  # already covered by Exp1
        for seed in SEEDS:
            scenarios.append(dict(
                experiment="exp2",
                update_rule="conformity",
                network_type="sbm",
                shock_target_share=target_share,
                d_post=d_post_val,
                shock_magnitude=shock_mag,
                rewire_prob=BASELINE_REWIRE_PROB,
                sbm_p_inter=BASELINE_P_INTER,
                seed=seed,
            ))
    return scenarios


def _build_exp3_scenarios() -> list[dict]:
    """Echo-chamber structural sweep — 80 runs (baseline cell excluded)."""
    scenarios = []
    for rewire_prob, p_inter in product(EXP3_REWIRE_PROBS, EXP3_P_INTER_VALUES):
        if (rewire_prob, p_inter) == (BASELINE_REWIRE_PROB, BASELINE_P_INTER):
            continue  # already covered by Exp1
        for seed in SEEDS:
            scenarios.append(dict(
                experiment="exp3",
                update_rule="conformity",
                network_type="sbm",
                shock_target_share=BASELINE_SHOCK_SHARE,
                d_post=BASELINE_D_POST,
                shock_magnitude=BASELINE_SHOCK_MAG,
                rewire_prob=rewire_prob,
                sbm_p_inter=p_inter,
                seed=seed,
            ))
    return scenarios


# ---------------------------------------------------------------------------
# Startup report
# ---------------------------------------------------------------------------

def _print_startup_report(scenarios: list[dict], selected_exps: list[int]) -> None:
    """Log a human-readable plan before the long run begins."""
    exp_counts = {}
    for s in scenarios:
        e = s["experiment"]
        exp_counts[e] = exp_counts.get(e, 0) + 1

    # Estimate total wall-clock based on pilot benchmark
    total_est_s = 0.0
    for s in scenarios:
        if s["update_rule"] == "conformity":
            total_est_s += _EST_CONFORMITY_S
        else:
            total_est_s += _EST_DEGROOT_S

    def _fmt(sec: float) -> str:
        if sec < 120:
            return f"{sec:.0f}s"
        if sec < 3600:
            return f"{sec/60:.1f} min"
        return f"{sec/3600:.1f} h"

    logger.info(
        "=== EXPERIMENT START === "
        "selected=%s total_scenarios=%d %s est_total=%s "
        "(pilot benchmark: conformity~%ss degroot~%ss @T=1000)",
        selected_exps,
        len(scenarios),
        " ".join(f"{k}:{v}" for k, v in sorted(exp_counts.items())),
        _fmt(total_est_s),
        int(_EST_CONFORMITY_S),
        int(_EST_DEGROOT_S),
    )

    if OUTPUT_FILE.exists():
        existing_rows = sum(1 for _ in open(OUTPUT_FILE)) - 1  # subtract header
        logger.info(
            "Output file exists: %s (%d existing rows) — appending",
            OUTPUT_FILE, max(existing_rows, 0),
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run AI Job Anxiety ABM experiment grid."
    )
    parser.add_argument(
        "--exp",
        nargs="+",
        type=int,
        choices=[1, 2, 3],
        default=[1, 2, 3],
        metavar="N",
        help="Which experiments to run (1, 2, 3 or any combination). Default: all.",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        default=False,
        help=(
            "If set, move any existing output CSV to a timestamped backup before "
            "starting, ensuring a clean slate.  Without --fresh, records are appended "
            "to the existing file (safe for resuming interrupted runs)."
        ),
    )
    args = parser.parse_args()
    selected_exps: list[int] = sorted(set(args.exp))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --fresh: backup existing output before starting
    if args.fresh and OUTPUT_FILE.exists():
        ts = datetime.now().strftime("%Y%m%d_%H%M")
        backup = OUTPUT_FILE.with_name(f"experiment_results_backup_{ts}.csv")
        OUTPUT_FILE.rename(backup)
        logger.info("--fresh: backed up existing CSV to %s", backup)

    # Build scenario list for selected experiments
    all_scenarios: list[dict] = []
    if 1 in selected_exps:
        all_scenarios.extend(_build_exp1_scenarios())
    if 2 in selected_exps:
        all_scenarios.extend(_build_exp2_scenarios())
    if 3 in selected_exps:
        all_scenarios.extend(_build_exp3_scenarios())

    total = len(all_scenarios)
    _print_startup_report(all_scenarios, selected_exps)

    wall_times: list[float] = []
    t_run_start = time.perf_counter()

    for idx, scenario in enumerate(all_scenarios, start=1):
        t0 = time.perf_counter()

        records = run_single(**scenario)
        _append_records(records)

        elapsed_run = time.perf_counter() - t0
        wall_times.append(elapsed_run)

        # Progress estimate: rolling mean of completed run times × remaining runs
        avg_s = float(np.mean(wall_times))
        remaining = total - idx
        elapsed_total = time.perf_counter() - t_run_start
        est_remaining = avg_s * remaining

        def _fmt_h(sec: float) -> str:
            return f"{sec/3600:.1f}h" if sec >= 3600 else f"{sec/60:.0f}min"

        logger.info(
            "[%3d/%d] %s %s %s share=%.2f d_post=%.1f mag=%.2f "
            "rp=%.2f pi=%.3f seed=%d — %.1fs "
            "(geçen: %s / tahmini kalan: %s)",
            idx, total,
            scenario["experiment"],
            scenario["update_rule"],
            scenario["network_type"],
            scenario["shock_target_share"],
            scenario["d_post"],
            scenario["shock_magnitude"],
            scenario["rewire_prob"],
            scenario["sbm_p_inter"],
            scenario["seed"],
            elapsed_run,
            _fmt_h(elapsed_total),
            _fmt_h(est_remaining),
        )

    logger.info(
        "=== ALL DONE === total_runs=%d output=%s",
        total, OUTPUT_FILE,
    )


if __name__ == "__main__":
    main()
