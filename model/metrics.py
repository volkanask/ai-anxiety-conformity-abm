# Metrics computed each step and stored by Mesa's DataCollector.
# All functions are pure (no side effects) and receive the model instance.
# F = Var(x) / [Mean(x) * (1 - Mean(x))]  as defined in Denton 2026, Sec 3
# and originally from Leimar et al. 2022 (ref [61]).

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .model import AnxietyModel

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Polarization index F
# ---------------------------------------------------------------------------

def polarization_index(model: "AnxietyModel") -> float:
    """
    F = Var(x) / [Mean(x) * (1 - Mean(x))]

    F=0 → no polarization (all opinions identical).
    F=1 → maximum polarization.

    Edge case: if Mean(x) == 0 or == 1 (all agents agree at extremes),
    denominator is 0.  We return float('nan') to signal degenerate state
    rather than masking the convergence event.
    """
    opinions = np.array([a.x for a in model.agents])
    mu = opinions.mean()
    denom = mu * (1.0 - mu)
    if np.isclose(denom, 0.0):
        return float("nan")
    return float(opinions.var() / denom)


# ---------------------------------------------------------------------------
# Mean opinion
# ---------------------------------------------------------------------------

def mean_opinion(model: "AnxietyModel") -> float:
    """Mean x_i across all agents."""
    return float(np.mean([a.x for a in model.agents]))


# ---------------------------------------------------------------------------
# Standard deviation of opinions
# ---------------------------------------------------------------------------

def std_opinion(model: "AnxietyModel") -> float:
    """Standard deviation of opinions (spread measure)."""
    return float(np.std([a.x for a in model.agents]))


# ---------------------------------------------------------------------------
# Bimodality coefficient (Pfister et al. 2013)
# ---------------------------------------------------------------------------

def bimodality_coefficient(model: "AnxietyModel") -> float:
    """
    BC = (skewness^2 + 1) / (kurtosis + 3 * (n-1)^2 / ((n-2)(n-3)))

    BC > 0.555 suggests bimodal distribution (uniform reference = 5/9 ≈ 0.555).
    Why this metric: Denton 2026 finds conformity can push populations toward
    bimodal opinion distributions faster than DeGroot — BC tracks this tendency.

    Returns nan if n < 4 (kurtosis undefined).
    """
    opinions = np.array([a.x for a in model.agents], dtype=float)
    n = len(opinions)
    if n < 4:
        return float("nan")

    mu = opinions.mean()
    sigma = opinions.std()
    if np.isclose(sigma, 0.0):
        return float("nan")

    skewness = float(np.mean(((opinions - mu) / sigma) ** 3))
    # Excess kurtosis
    kurt = float(np.mean(((opinions - mu) / sigma) ** 4)) - 3.0

    # Sample-size correction for kurtosis denominator
    correction = 3.0 * (n - 1) ** 2 / ((n - 2) * (n - 3))
    bc = (skewness ** 2 + 1.0) / (kurt + correction)
    return float(bc)


# ---------------------------------------------------------------------------
# Network opinion assortativity
# ---------------------------------------------------------------------------

def opinion_assortativity(model: "AnxietyModel") -> float:
    """
    Pearson correlation of opinions across directed edges (i → j):
    r = corr(x_i, x_j) for all edges (i, j) in the current network.

    Positive r → echo chambers (similar-opinion nodes connected).
    Negative r → bridging connections.
    Returns nan if the network has no edges.

    Why track this: measures whether homophilic rewiring is successfully
    concentrating same-opinion agents into connected clusters over time.
    """
    import networkx as nx

    G = model.G
    edges = list(G.edges())
    if not edges:
        return float("nan")

    # Graph edges reference node_id (0..N-1), not Mesa's unique_id (1..N)
    opinions = {a.node_id: a.x for a in model.agents}
    src_ops = np.array([opinions.get(u, 0.5) for u, _ in edges])
    dst_ops = np.array([opinions.get(v, 0.5) for _, v in edges])

    if src_ops.std() < 1e-9 or dst_ops.std() < 1e-9:
        return float("nan")

    return float(np.corrcoef(src_ops, dst_ops)[0, 1])


# ---------------------------------------------------------------------------
# dF/dt (discrete time derivative of polarization)
# ---------------------------------------------------------------------------

def delta_F(model: "AnxietyModel") -> float:
    """
    First-order finite difference of F: ΔF = F(t) - F(t-1).

    A large positive ΔF signals an emerging cascade toward polarization;
    a large negative ΔF signals rapid consensus formation.
    Returns nan at t=0 (no prior value).
    Used for cascade/tipping detection in the adaptation phase.
    """
    history = model.datacollector.model_vars.get("F", [])
    if len(history) < 2:
        return float("nan")
    # history[-1] is the value just recorded, history[-2] is previous
    prev = history[-2]
    curr = history[-1]
    if prev is None or np.isnan(prev) or curr is None or np.isnan(curr):
        return float("nan")
    return float(curr - prev)


# ---------------------------------------------------------------------------
# Convergence checker (plateau detection for warm-up phase)
# ---------------------------------------------------------------------------

def check_convergence(
    F_history: list[float],
    window: int = 20,
    epsilon: float = 0.005,
    smooth_window: int = 10,
    rel_epsilon: float = 0.10,
) -> bool:
    """
    Return True if the polarization index F has plateaued.

    Why the old absolute-ε criterion failed in practice:
        With N=200 agents, stochastic opinion updates produce a natural F
        fluctuation amplitude of ~0.02-0.03 even at a true plateau.  An
        absolute ε=0.005 sits below that noise floor, so the criterion
        never fires regardless of how flat the trajectory actually is.
        The threshold must scale with the local F level, not be hardcoded.

    Algorithm (two-stage, noise-robust):
      1. Rolling mean over `smooth_window` steps on the valid F history
         removes high-frequency stochastic jitter while preserving any
         genuine upward or downward trend.
      2. Within the last `window` smoothed values, compute the relative
         range: (max - min) / mean.  If this is below `rel_epsilon` the
         trajectory is judged to have plateaued.
      Special case: if the smoothed mean is effectively zero (F < 1e-6),
         the population has reached full consensus — return True immediately.

    Backward compatibility:
        The `epsilon` argument is kept for callers that pass it positionally
        or by name, but when `rel_epsilon` is provided (non-default value or
        explicitly) the relative criterion takes priority.  In practice,
        callers should migrate to `rel_epsilon`.

    Args:
        F_history    : time-series of F values (None / nan entries are skipped)
        window       : number of smoothed values to inspect for the plateau test
        epsilon      : legacy absolute tolerance (kept for backward compat; not
                       used when rel_epsilon drives the decision)
        smooth_window: rolling-mean width applied before the range test
        rel_epsilon  : relative range threshold — plateau if
                       (max-min)/mean < rel_epsilon within the last `window`
                       smoothed values; default 0.10 (10% relative variation)
    """
    valid = [f for f in F_history if f is not None and not np.isnan(f)]

    # Need enough history to compute at least `window` smoothed values
    # (smooth_window - 1 extra values are consumed by the rolling mean)
    min_required = window + smooth_window - 1
    if len(valid) < min_required:
        return False

    # Rolling mean over smooth_window: each smoothed[i] = mean(valid[i:i+smooth_window])
    smoothed = [
        float(np.mean(valid[i: i + smooth_window]))
        for i in range(len(valid) - smooth_window + 1)
    ]

    # Inspect the last `window` smoothed values for plateau
    recent = smoothed[-window:]
    r_max = max(recent)
    r_min = min(recent)
    r_mean = float(np.mean(recent))

    # Full-consensus shortcut: F ≈ 0 means all agents agree — unconditionally converged
    if r_mean < 1e-6:
        return True

    # Relative range criterion (primary)
    relative_range = (r_max - r_min) / r_mean
    # Wrap in bool() to convert np.bool_ → Python bool (assert x is False fails on np.bool_)
    return bool(relative_range < rel_epsilon)
