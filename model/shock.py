# Two-dimensional shock applied at t=100 (CLAUDE.md Sec 3).
# Dimension A — OECD 27%: a structural sub-population's x_i jumps upward.
# Dimension B — IPSOS 63%: the system-wide conformity parameter d increases.
# Both share and magnitude parameters are kept in the spec for sensitivity analysis.
#
# SHOCK ABSORPTION NOTE (do not treat as a bug):
# apply_shock() modifies agent opinions directly.  However, because the shock
# fires at the START of a model.step() call and the conformity update runs in
# the SAME step, the shocked minority (~27%) may be pulled back toward the
# dense majority cluster by k-dispersal social learning within that single step.
# This is the expected, scientifically meaningful behaviour: the conformity
# mechanism acts as a social buffer against sudden external shocks.
# Its magnitude is measurable via the F(t) trajectory in the adaptation phase
# and is a core result of the simulation — NOT a defect to be corrected.

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .model import AnxietyModel

logger = logging.getLogger(__name__)


def apply_shock(
    model: "AnxietyModel",
    shock_target_share: float = 0.27,
    shock_magnitude: float = 0.40,
    d_post: float = 1.2,
    targeting: str = "lowest_x",
) -> None:
    """
    Apply the two-dimensional external shock at t=100.

    Dimension A — OECD automation risk (shock_target_share = 0.27 default):
      A fraction `shock_target_share` of agents is selected as the "directly hit"
      structural sub-population. Their anxiety x_i jumps by `shock_magnitude`
      (clipped to [0, 1]).  n_shocked = max(1, round(share × N)) in ALL regimes.

    Targeting regimes (Study 2 experimental factor):
      "lowest_x"   : Study 1 default — the n_shocked agents with lowest current x_i.
                     These are currently calm workers who discover automation risk.
      "random"     : seed-controlled random draw from the FULL population.
      "demographic": draw from agents with risk_pool=True only (employed & low-edu).
                     Raises ValueError if the risk_pool is smaller than n_shocked
                     (silent pool shrinkage is disallowed — CLAUDE.md S2.1).

    Dimension B — IPSOS social signal (d_post):
      Raises the conformity intensity d for ALL agents to `d_post`.
      Calibration rationale: IPSOS (2023) reports 63% of Turkish workers worry AI
      will take their job — this elevated system-wide anxiety amplifies peer-
      imitation pressure (transmission bias increases with perceived threat).
      The link between %63 survey share and d_post is a CALIBRATION TARGET,
      not a direct mapping.  Sensitivity analysis over d_post is mandatory.
      TODO: calibrate d_post so that post-shock equilibrium mean opinion ≈ 0.63
            in the conformity model (to be done in run_experiment.py).

    Args:
        model:               the running AnxietyModel instance
        shock_target_share:  fraction of agents receiving the direct OECD shock
        shock_magnitude:     additive jump to x_i for shocked agents
        d_post:              new system-wide conformity intensity after shock
        targeting:           selection regime — "lowest_x" | "random" | "demographic"
    """
    agents = list(model.agents)  # Mesa 3.x AgentSet iteration
    n_total = len(agents)
    # n_shocked is always computed relative to FULL population, regardless of targeting
    n_shocked = max(1, round(n_total * shock_target_share))

    if targeting == "lowest_x":
        # Study 1 legacy behaviour: select the n_shocked agents with lowest x_i
        # Why lowest-x_i: currently calm workers face sudden revelation of automation
        # exposure — the most psychologically impactful shock trajectory.
        agents_sorted_by_x = sorted(agents, key=lambda a: a.x)
        shocked_agents = agents_sorted_by_x[:n_shocked]

    elif targeting == "random":
        # Seed-controlled uniform random draw — no structural selection
        chosen_indices = model.numpy_rng.choice(n_total, size=n_shocked, replace=False)
        shocked_agents = [agents[i] for i in chosen_indices]

    elif targeting == "demographic":
        # Draw only from the risk_pool (employed & low-edu per CLAUDE.md S2.1)
        # Unemployed agents (risk_pool=False) receive shock only via social contagion
        pool = [a for a in agents if getattr(a, "risk_pool", False)]
        n_pool = len(pool)
        if n_pool < n_shocked:
            raise ValueError(
                f"apply_shock(targeting='demographic'): risk_pool has {n_pool} agents "
                f"but n_shocked={n_shocked} are required "
                f"(shock_target_share={shock_target_share}, N={n_total}). "
                "Increase population size or reduce shock_target_share."
            )
        chosen_indices = model.numpy_rng.choice(n_pool, size=n_shocked, replace=False)
        shocked_agents = [pool[i] for i in chosen_indices]

    else:
        raise ValueError(
            f"apply_shock: unknown targeting='{targeting}'. "
            "Choose 'lowest_x', 'random', or 'demographic'."
        )

    before_mean = np.mean([a.x for a in agents])

    # Dimension A: direct opinion shock
    # Record node_ids before mutating x — downstream scripts (run_pilot_s2.py) use
    # this list for exact composition analysis instead of Δx inference, which would
    # give false positives because σ=0.08 noise shifts ALL agents in the same step.
    model.shocked_node_ids = [a.node_id for a in shocked_agents]
    for agent in shocked_agents:
        agent.x = float(np.clip(agent.x + shock_magnitude, 0.0, 1.0))

    # Dimension B: raise conformity pressure system-wide
    for agent in agents:
        agent.d = d_post

    after_mean = np.mean([a.x for a in agents])

    logger.info(
        "Shock applied",
        extra={
            "step": model.steps,
            "targeting": targeting,
            "n_shocked": n_shocked,
            "shock_magnitude": shock_magnitude,
            "d_post": d_post,
            "mean_x_before": round(float(before_mean), 4),
            "mean_x_after": round(float(after_mean), 4),
        },
    )
