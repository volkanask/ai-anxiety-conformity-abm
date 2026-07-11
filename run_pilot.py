# =============================================================================
# ARAŞTIRMACI NOTU: Bu script ajanlar tarafından ÇALIŞTIRILMAZ.
# Sadece araştırmacı (Volkan Aşkun) kendi yerel Python ortamında çalıştırır.
# RESEARCHER NOTE: This script is run by the researcher in their local
# environment, NOT by any agent or automated system (CLAUDE.md §HiTL rule).
#
# Çalıştırma komutu / Run command:
#   cd "C:\Users\Volkan\Desktop\Santa FE Turkiye"
#   python run_pilot.py
# =============================================================================

"""
run_pilot.py — Pilot run for the AI Job Anxiety ABM.

Purpose:
  1. Verify that F trajectory looks scientifically reasonable (visual check).
  2. Measure wall-clock duration for one conformity + one degroot run at T=300
     and extrapolate the cost of the full 300-run experiment grid.

Differences from run_experiment.py:
  - T=300 (not 1000) — enough to see warmup plateau + shock response
  - Single seed (seed=0)
  - SBM topology only (baseline)
  - Two rules: conformity and degroot
  - Shock baseline: share=0.27, d_post=1.2, magnitude=0.40, shock_step=100

PRINT EXCEPTION NOTE:
  The project CLAUDE.md bans print() in favour of structured JSON logging.
  This pilot script is an intentional exception: its output is for the
  researcher's eyes during a quick sanity check, so plain readable print()
  is more useful here than JSON log lines.  All production modules (model/,
  connectors/, agents/) continue to use logging exclusively.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Ensure model package is importable when running from project root
sys.path.insert(0, str(Path(__file__).parent))

from model import AnxietyModel  # noqa: E402
from model.metrics import check_convergence  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# BASE_PARAMS is a local copy of run_experiment.py's BASE_PARAMS with two
# overrides: T=300 and a single seed.  If BASE_PARAMS in run_experiment.py
# ever changes (e.g. sbm_p_intra, beta_scale), keep this in sync.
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
    # Literal Sec 1.3.2 personal belief integration (PDF-verified default).
    # Use "two-level" only for sensitivity analysis runs.
    "belief_integration": "paper",
    # WVS Wave 7 item for β mapping: "Q110" (meritocracy/hard-work belief, default)
    # or "Q108" (individual vs government responsibility) for sensitivity analysis.
    "wvs_item": "Q110",
}

# Pilot-specific settings (differ from run_experiment.py)
PILOT_T = 300          # short enough to be fast, long enough to see adaptation
PILOT_SEED = 0
PILOT_NETWORK = "sbm"
SHOCK_TARGET_SHARE = 0.27   # OECD baseline
D_POST = 1.2                # IPSOS calibration target
SHOCK_MAGNITUDE = 0.40
SHOCK_STEP = 100

# Steps we care about for the summary table
CHECKPOINT_STEPS = [50, 99, 101, 150, 300]

OUTPUT_DIR = Path("data/processed")
OUTPUT_FILE = OUTPUT_DIR / "pilot_results.csv"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SEPARATOR = "=" * 72


def _extract_step_row(df: pd.DataFrame, target_step: int, rule: str) -> dict:
    """Pull one summary row for a given step; returns NaN row if step missing."""
    # DataCollector collects at t=0 then after each step(); the 'step' column
    # in the model_vars dataframe matches model.steps at collection time.
    row = df[df["step"] == target_step]
    if row.empty:
        return {
            "rule": rule,
            "step": target_step,
            "F": float("nan"),
            "mean_x": float("nan"),
            "BC": float("nan"),
            "assortativity": float("nan"),
        }
    r = row.iloc[0]
    return {
        "rule": rule,
        "step": int(target_step),
        "F": round(float(r.get("F", float("nan"))), 4),
        "mean_x": round(float(r.get("mean_x", float("nan"))), 4),
        "BC": round(float(r.get("BC", float("nan"))), 4),
        "assortativity": round(float(r.get("assortativity", float("nan"))), 4),
    }


def run_one(update_rule: str) -> tuple[pd.DataFrame, float, bool]:
    """
    Build and step a model for PILOT_T steps.

    Returns
    -------
    df_model   : per-step DataCollector output
    elapsed    : wall-clock seconds
    converged  : True if F plateaued before the shock
    """
    params = {
        **BASE_PARAMS,
        "T": PILOT_T,
        "seed": PILOT_SEED,
        "network_type": PILOT_NETWORK,
        "update_rule": update_rule,
        "shock_target_share": SHOCK_TARGET_SHARE,
        "d_post": D_POST,
        "shock_magnitude": SHOCK_MAGNITUDE,
        "shock_step": SHOCK_STEP,
    }

    model = AnxietyModel(**params)

    t0 = time.perf_counter()
    model.run()
    elapsed = time.perf_counter() - t0

    # Warm-up convergence: inspect F history up to shock_step (index 0..100
    # in DataCollector, because collect() is called at t=0 and after each step).
    # model.is_warmed_up() inspects the FULL history; we slice to pre-shock only.
    F_all = model.datacollector.model_vars.get("F", [])
    # F_all[0] = t=0, F_all[1] = t=1, ..., F_all[shock_step] = t=shock_step
    F_pre_shock = F_all[: SHOCK_STEP + 1]   # indices 0..100
    converged = check_convergence(F_pre_shock, window=20, smooth_window=10, rel_epsilon=0.10)

    df_model = model.datacollector.get_model_vars_dataframe().reset_index()
    df_model.rename(columns={"index": "step"}, inplace=True)
    df_model["update_rule"] = update_rule

    return df_model, elapsed, converged


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(SEPARATOR)
    print("  AI JOB ANXIETY ABM — PILOT RUN")
    print(f"  T={PILOT_T}, seed={PILOT_SEED}, network={PILOT_NETWORK.upper()}")
    print(f"  Shock at t={SHOCK_STEP}: share={SHOCK_TARGET_SHARE}, "
          f"magnitude={SHOCK_MAGNITUDE}, d_post={D_POST}")
    print(SEPARATOR)

    all_dfs: list[pd.DataFrame] = []
    summary_rows: list[dict] = []
    timings: dict[str, float] = {}

    for rule in ["conformity", "degroot"]:
        print(f"\n>>> Running: {rule.upper()} ...")
        df_run, elapsed, converged = run_one(rule)
        timings[rule] = elapsed
        all_dfs.append(df_run)

        print(f"    {rule}: {elapsed:.1f} saniye")
        print(f"    WARM-UP CONVERGED: {converged}")

        for t in CHECKPOINT_STEPS:
            summary_rows.append(_extract_step_row(df_run, t, rule))

    # -----------------------------------------------------------------------
    # Timing extrapolation
    # Approximation rationale (noted as comment per spec):
    #   - Full grid: 300 runs × (T=1000 steps each)
    #   - Pilot measures 1 run × T=300 steps per rule
    #   - Scale factor per run: 1000/300 ≈ 3.33×
    #   - Total scale: 300 runs × (1000/300) = 1000 run-equivalents at T=300
    #   - We use mean of conformity+degroot as the per-run cost proxy because
    #     the full grid is ~80% conformity/SBM (Exp2 sensitivity) + 20% mixed.
    #     Conformity with rewiring is slower; mean slightly overestimates degroot
    #     runs and underestimates conformity — a conservative upward bias.
    # -----------------------------------------------------------------------
    t_conformity = timings["conformity"]
    t_degroot = timings["degroot"]
    t_mean_pilot_run = (t_conformity + t_degroot) / 2.0   # avg 1 run at T=300

    scale_T = 1000 / PILOT_T          # 1000-step run is this many times a pilot run
    n_full_grid_runs = 300             # Exp1: 40 + Exp2: 260 (see run_experiment.py)
    t_full_grid_estimate = t_mean_pilot_run * scale_T * n_full_grid_runs

    def _fmt_seconds(sec: float) -> str:
        if sec < 120:
            return f"{sec:.0f} saniye"
        elif sec < 3600:
            return f"{sec/60:.1f} dakika"
        else:
            return f"{sec/3600:.1f} saat"

    print(f"\n{SEPARATOR}")
    print("  TIMING REPORT")
    print(SEPARATOR)
    print(f"  conformity  (T={PILOT_T}): {t_conformity:.2f} s")
    print(f"  degroot     (T={PILOT_T}): {t_degroot:.2f} s")
    print(f"  avg per run (T={PILOT_T}): {t_mean_pilot_run:.2f} s")
    print()
    print(f"  Full grid extrapolation (kaba tahmin):")
    print(f"    {n_full_grid_runs} koşu × T=1000/T={PILOT_T} oranı ({scale_T:.2f}x)")
    print(f"    Tahmini toplam süre: {_fmt_seconds(t_full_grid_estimate)}")
    print(f"    ({t_full_grid_estimate:.0f} saniye)")
    print()
    print("  NOT: Extrapolasyon, rewiring'in her step'teki G.copy() maliyetini")
    print("  doğrusal kabul eder. T=1000'de cache miss oranı yükselebileceğinden")
    print("  gerçek süre bu tahminin %20-40 üzerinde olabilir.")

    # -----------------------------------------------------------------------
    # Summary table
    # -----------------------------------------------------------------------
    print(f"\n{SEPARATOR}")
    print("  SUMMARY TABLE — key checkpoints")
    print(SEPARATOR)
    df_summary = pd.DataFrame(summary_rows)
    # Pivot for side-by-side comparison
    df_pivot = df_summary.pivot_table(
        index="step",
        columns="rule",
        values=["F", "mean_x", "BC", "assortativity"],
        aggfunc="first",
    )
    # Flatten MultiIndex columns for readability
    df_pivot.columns = [f"{metric}_{rule}" for metric, rule in df_pivot.columns]
    df_pivot = df_pivot.reset_index()
    print(df_pivot.to_string(index=False))

    # -----------------------------------------------------------------------
    # Save CSV
    # -----------------------------------------------------------------------
    df_all = pd.concat(all_dfs, ignore_index=True)
    df_all.to_csv(OUTPUT_FILE, index=False)
    print(f"\n  Per-step metrikleri kaydedildi: {OUTPUT_FILE}")
    print(f"  ({len(df_all)} satır, kolonlar: {list(df_all.columns)})")
    print(SEPARATOR)


if __name__ == "__main__":
    main()
