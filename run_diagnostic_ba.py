# =============================================================================
# ARAŞTIRMACI NOTU: Bu script ajanlar tarafından ÇALIŞTIRILMAZ.
# Sadece araştırmacı (Volkan Aşkun) kendi yerel Python ortamında çalıştırır.
# RESEARCHER NOTE: This script is run by the researcher in their local environment,
# NOT by any agent or automated system (CLAUDE.md Human-in-the-Loop rule).
#
# Çalıştırma / Run:
#   cd "C:\Users\Volkan\Desktop\Santa FE Turkiye"
#   python run_diagnostic_ba.py
# =============================================================================

"""
run_diagnostic_ba.py — BA hub drift diagnosis.

HYPOTHESIS
----------
In conformity + BA runs, mean_x climbs from ~0.50 to ~0.72 even without a
shock (observed in pilot and Exp1 data; documented in CLAUDE.md §4b).

Proposed causal chain:
  network.py assign_opinions_assortative (BA branch) maps degree rank to
  opinion band: sorted_nodes goes low- to high-degree, block_means =
  linspace(0.1, 0.9, n_blocks=4).  The highest-degree hubs therefore receive
  the highest opinion band (~0.9).  In a BA network every agent samples
  at least one high-degree hub per step (preferential attachment makes hubs
  universally reachable).  Conformity scoring then pulls the population toward
  the hub cluster, producing a structural upward drift that is an artefact of
  the degree-rank opinion assignment, not a substantive social phenomenon.

PREDICTIONS
-----------
  (a) control   — standard assignment (hubs = high band): upward drift expected.
  (b) inverted  — hubs get the LOW band (degree rank reversed before band
                  assignment): downward drift expected.
  (c) shuffled  — opinions are randomly permuted across agents after assignment
                  (marginal distribution identical to control, degree-opinion
                  correlation zeroed out): no systematic drift expected.

If (a) ↑, (b) ↓, (c) ≈ flat, the hub-assignment mechanism is confirmed as
the sole driver of the drift and will be reported as a known design consequence
in the paper's methods section (CLAUDE.md §4b).

DESIGN CHOICE: no shock (shock_step set beyond T so it never fires), T=300,
seeds {0,1,2}.  Post-init reassignment mutates agent .x values directly on
the AnxietyModel object before the first step — the model package is not
modified.

NOTE on print():
  Output is intended for the researcher's eyes during a short diagnostic run.
  Plain readable print() is used here (same intentional exception as run_pilot.py).
"""

import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from model import AnxietyModel  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration — all non-overridden values copied from run_experiment.py
# BASE_PARAMS; kept in sync by comment (single source change requires update here).
# ---------------------------------------------------------------------------
BASE_PARAMS = {
    "n_agents": 200,
    "n_sample": 3,
    "d": 0.8,
    "sigma": 0.08,
    "k": 2,
    "rewiring": True,
    "rewire_prob": 0.10,
    "data_dir": "data",
    "sbm_n_blocks": 4,
    "sbm_p_intra": 0.30,
    "sbm_p_inter": 0.03,
    "ba_m": 2,
    "beta_scale": 5.0,
    "belief_integration": "paper",
    "wvs_item": "Q110",
}

DIAGNOSTIC_T = 300
DIAGNOSTIC_SEEDS = [0, 1, 2]
CHECKPOINT_STEPS = [0, 50, 100, 150, 200, 250, 300]
N_BLOCKS = BASE_PARAMS["sbm_n_blocks"]   # 4 — used for band means

OUTPUT_DIR = Path("data/processed")
OUTPUT_FILE = OUTPUT_DIR / "diagnostic_ba.csv"
SEPARATOR = "=" * 72


# ---------------------------------------------------------------------------
# Reassignment helpers — mutate agent .x values in-place on a built model
# ---------------------------------------------------------------------------

def _node_to_agent_map(model: AnxietyModel) -> dict[int, object]:
    """Return {node_id: agent} from a built AnxietyModel."""
    return {a.node_id: a for a in model.agents}


def reassign_inverted(model: AnxietyModel, rng: np.random.Generator) -> None:
    """
    Invert the degree-rank → opinion-band mapping.

    Original: sorted by degree ascending, last quintile gets band mean 0.9.
    Inverted: sorted by degree DESCENDING, so highest-degree hubs get band 0.1.
    Noise (σ=0.15) is re-drawn to match the original assignment stochasticity.
    """
    n = model.n_agents
    node_agent = _node_to_agent_map(model)
    degrees = dict(model.G.degree())
    # Sort high-degree → low-degree (opposite of original assignment)
    sorted_nodes = sorted(node_agent.keys(), key=lambda nd: degrees[nd], reverse=True)
    block_means = np.linspace(0.1, 0.9, N_BLOCKS)
    quintile_size = max(1, n // N_BLOCKS)

    for rank, node_id in enumerate(sorted_nodes):
        quintile = min(rank // quintile_size, N_BLOCKS - 1)
        mu = block_means[quintile]
        val = float(np.clip(rng.normal(mu, 0.15), 0.0, 1.0))
        node_agent[node_id].x = val


def reassign_shuffled(model: AnxietyModel, rng: np.random.Generator) -> None:
    """
    Randomly permute opinions across agents.

    The marginal distribution of x values is identical to the control;
    the degree-opinion correlation is set to zero.  Any drift in this variant
    cannot be attributed to the hub-assignment mechanism.
    """
    node_agent = _node_to_agent_map(model)
    nodes = list(node_agent.keys())
    opinions = [node_agent[nd].x for nd in nodes]
    rng.shuffle(opinions)
    for nd, val in zip(nodes, opinions):
        node_agent[nd].x = val


# ---------------------------------------------------------------------------
# Single-run logic
# ---------------------------------------------------------------------------

def run_variant(
    variant: str,
    seed: int,
) -> tuple[list[dict], float]:
    """
    Build an AnxietyModel, optionally reassign opinions, run for DIAGNOSTIC_T
    steps, and return (per-step records, elapsed_seconds).
    """
    rng_reassign = np.random.default_rng(seed + 1000)  # independent from model seed

    params = {
        **BASE_PARAMS,
        "update_rule": "conformity",
        "network_type": "ba",
        "T": DIAGNOSTIC_T,
        "seed": seed,
        # Shock disabled: shock_step far beyond T so it never fires.
        "shock_step": 10 ** 9,
        "shock_target_share": 0.27,
        "d_post": 1.2,
        "shock_magnitude": 0.40,
    }

    model = AnxietyModel(**params)

    # Apply reassignment BEFORE any steps (post-init, pre-run)
    if variant == "inverted":
        reassign_inverted(model, rng_reassign)
    elif variant == "shuffled":
        reassign_shuffled(model, rng_reassign)
    # "control" → no reassignment

    t0 = time.perf_counter()
    model.run()
    elapsed = time.perf_counter() - t0

    df = model.datacollector.get_model_vars_dataframe().reset_index()
    df.rename(columns={"index": "step"}, inplace=True)
    df["variant"] = variant
    df["seed"] = seed

    return df.to_dict("records"), elapsed


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(SEPARATOR)
    print("  BA HUB DRIFT DIAGNOSTIC")
    print(f"  T={DIAGNOSTIC_T}, seeds={DIAGNOSTIC_SEEDS}")
    print("  Hypothesis: degree-rank opinion assignment drives structural upward drift")
    print("  Prediction: (a) control ↑  (b) inverted ↓  (c) shuffled ≈ flat")
    print(SEPARATOR)

    all_records: list[dict] = []
    summary_rows: list[dict] = []

    for variant in ["control", "inverted", "shuffled"]:
        print(f"\n>>> Variant: {variant.upper()}")
        variant_drifts: list[float] = []

        for seed in DIAGNOSTIC_SEEDS:
            records, elapsed = run_variant(variant, seed)
            all_records.extend(records)

            df_run = pd.DataFrame(records)

            # t=0 sanity check (log initial mean — should be ~equal across variants)
            mean_t0 = float(df_run.loc[df_run["step"] == 0, "mean_x"].iloc[0]) if not df_run.empty else float("nan")
            # t=300 mean for drift calculation
            mean_t300_rows = df_run.loc[df_run["step"] == DIAGNOSTIC_T, "mean_x"]
            mean_t300 = float(mean_t300_rows.iloc[0]) if not mean_t300_rows.empty else float("nan")
            drift = mean_t300 - mean_t0

            print(f"    seed={seed}: t=0 mean_x={mean_t0:.3f}  t={DIAGNOSTIC_T} mean_x={mean_t300:.3f}  drift={drift:+.3f}  ({elapsed:.1f}s)")
            variant_drifts.append(drift)

            # Collect checkpoint rows for the summary table
            for t in CHECKPOINT_STEPS:
                row_data = df_run.loc[df_run["step"] == t, "mean_x"]
                mx = float(row_data.iloc[0]) if not row_data.empty else float("nan")
                summary_rows.append({
                    "variant": variant,
                    "seed": seed,
                    "step": t,
                    "mean_x": round(mx, 4),
                })

        mean_drift = float(np.nanmean(variant_drifts))
        print(f"    --> seed-average drift: {mean_drift:+.4f}")

    # -----------------------------------------------------------------
    # Summary table: variant × seed, mean_x at checkpoints
    # -----------------------------------------------------------------
    print(f"\n{SEPARATOR}")
    print("  SUMMARY TABLE — mean_x at checkpoint steps")
    print(SEPARATOR)
    df_summary = pd.DataFrame(summary_rows)
    if not df_summary.empty:
        df_pivot = df_summary.pivot_table(
            index=["variant", "seed"],
            columns="step",
            values="mean_x",
            aggfunc="first",
        )
        df_pivot.columns = [f"t={c}" for c in df_pivot.columns]
        df_pivot["drift"] = df_pivot[f"t={DIAGNOSTIC_T}"] - df_pivot["t=0"]
        print(df_pivot.to_string())

        print(f"\n  Seed-averaged drift per variant:")
        drift_avg = df_pivot.groupby("variant")["drift"].mean()
        for var, d in drift_avg.items():
            print(f"    {var:10s}: {d:+.4f}")

    # -----------------------------------------------------------------
    # Interpretation guide (mechanistic prediction vs result)
    # -----------------------------------------------------------------
    print(f"\n{SEPARATOR}")
    print("  INTERPRETATION GUIDE")
    print("  Hub hypothesis confirmed if:")
    print("    control  drift >> 0  (hub dominance → upward pull)")
    print("    inverted drift << 0  (inverted hubs → downward pull)")
    print("    shuffled drift ≈ 0   (no degree-opinion correlation → no directional bias)")
    print("  If confirmed: report as known design consequence in methods section.")
    print("  If disconfirmed: alternative mechanism search required.")
    print(SEPARATOR)

    # -----------------------------------------------------------------
    # Save CSV
    # -----------------------------------------------------------------
    df_all = pd.DataFrame(all_records)
    df_all.to_csv(OUTPUT_FILE, index=False)
    print(f"\n  Per-step verileri kaydedildi: {OUTPUT_FILE}")
    print(f"  ({len(df_all)} satır)")


if __name__ == "__main__":
    main()
