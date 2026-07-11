# Pure functions for the Denton et al. (2026) conformity update rule.
# Kept framework-free so they can be unit-tested without Mesa.
# Reference: Section 1.2 (k-dispersal, Eq. 3-4), Section 1.3.2 (personal belief),
#            Eq. 5 (DeGroot noise scaling).

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Step 1 — k-dispersal  (Denton 2026, Sec 1.2, definition 2 from ref [50])
# ---------------------------------------------------------------------------

def k_dispersal(x_i: float, others: Sequence[float], k: int = 2) -> float:
    """
    Sum of the k *smallest* absolute distances from x_i to every other opinion.

    Why: Denton's model treats "popularity" as proximity to a cluster —
    lower dispersal means x_i sits inside a cluster, not isolated.

    Edge cases handled:
    - len(others) == 0  → returns 0.0 (no peers, no dispersal information)
    - k >= len(others)  → use all distances (sort and take minimum len(others))
    """
    others_arr = np.asarray(others, dtype=float)
    if others_arr.size == 0:
        return 0.0
    dists = np.abs(others_arr - x_i)
    k_eff = min(k, len(dists))
    return float(np.sort(dists)[:k_eff].sum())


# ---------------------------------------------------------------------------
# Step 2 — g_i,k  (Eq. 4 in Denton 2026)
# ---------------------------------------------------------------------------

def compute_g(
    x_i: float,
    sample: Sequence[float],
    k: int = 2,
) -> float:
    """
    Normalized dispersal deviation for x_i within `sample` (which includes x_i).

    Eq. 4 piecewise logic:
      Row 1: f_i,k > f_k  (x_i more dispersed than average)  → g is negative
             g = -f_i,k / sum_{z: z > f_k} f_z,k    (normalised within Group I)
      Row 2: 0 < f_i,k < f_k  (x_i less dispersed than average)  → g is positive
             g = (1/f_i,k) / sum_{z ∈ II} (1/f_z,k)   (inverse weight in Group II)
      Row 3: f_i,k = 0 and f_k > 0  → g = 1  (x_i is exactly a cluster centre)
      Row 4: f_i,k > 0, ∀j f_j,k = 0 and 0 < f_i,k ≤ f_k  → g = 0 (degenerate)
      Row 5: f_i,k = f_k (tied at average)  → g = 0

    Why these edge cases: avoids division by zero when all dispersals are equal
    or when x_i is the lone outlier among identical opinions.
    """
    sample_arr = np.asarray(sample, dtype=float)
    n = len(sample_arr)
    if n == 0:
        return 0.0

    # Compute dispersals for every element treated as focal within the full sample
    # Each element's dispersal is computed against all *other* elements (excluding itself)
    dispersals = np.array([
        k_dispersal(x, np.delete(sample_arr, idx), k)
        for idx, x in enumerate(sample_arr)
    ])

    # Identify the position of x_i in the sample.
    # We find the index of the closest match to x_i (handles float equality safely).
    idx_i = int(np.argmin(np.abs(sample_arr - x_i)))
    f_i = dispersals[idx_i]
    f_mean = dispersals.mean()

    # Row 5: tied at average
    if np.isclose(f_i, f_mean):
        return 0.0

    # Row 3: x_i has zero dispersal and there is a positive mean
    if np.isclose(f_i, 0.0) and f_mean > 0:
        return 1.0

    if f_i > f_mean:
        # Row 1: x_i is more dispersed than average → negative g
        group_I = dispersals[dispersals > f_mean]
        denom = group_I.sum()
        if np.isclose(denom, 0.0):
            return 0.0
        return float(-f_i / denom)
    else:
        # f_i < f_mean → x_i is closer to cluster centre → positive g
        group_II_mask = (dispersals > 0) & (dispersals < f_mean)
        group_II = dispersals[group_II_mask]

        # Row 4: all other f_j,k == 0 and f_i is between 0 and f_mean
        if group_II.size == 0:
            # Only x_i with 0 < f_i < f_mean and all others are 0 — degenerate
            return 0.0

        inv_group_II = 1.0 / group_II
        inv_i = 1.0 / f_i
        denom = inv_group_II.sum()
        if np.isclose(denom, 0.0):
            return 0.0
        return float(inv_i / denom)


# ---------------------------------------------------------------------------
# Step 2 — adoption probability vector  (Eq. 3, corrected)
# ---------------------------------------------------------------------------

def adoption_probabilities(
    sample: Sequence[float],
    d: float,
    k: int = 2,
) -> np.ndarray:
    """
    Return probability vector P(x_i | sample) for each opinion in `sample`.

    Eq. 3 (Denton 2026, verified from PDF p.3-4):
        P_k(x_i | x) = (1 + d * g_{i,k}(x)) / n

    Both the base probability AND the conformity correction are divided by n.
    This ensures that d=0 gives uniform 1/n, and that for d ≤ 1 probabilities
    are guaranteed non-negative (since g ∈ [-1, 1] and 1 + d*g ≥ 0 when d ≤ 1).

    For d > 1 (post-shock regime; a deliberate extrapolation beyond the paper's
    parameter range), g = -1 can yield (1 - d)/n < 0.  Clipping to [0, 1] then
    renormalizing acts as a safeguard and is reported in methods.

    Why clip-then-normalize: preserves relative ordering and produces a valid
    probability distribution even in the extrapolated d > 1 regime.
    """
    sample_arr = np.asarray(sample, dtype=float)
    n = len(sample_arr)
    if n == 0:
        return np.array([])

    g_vals = np.array([compute_g(x, sample_arr, k) for x in sample_arr])
    # Corrected Eq. 3: both terms divided by n
    probs = (1.0 + d * g_vals) / n
    probs = np.clip(probs, 0.0, 1.0)

    total = probs.sum()
    if np.isclose(total, 0.0):
        # Degenerate: all probs clipped to 0 → uniform fallback
        return np.full(n, 1.0 / n)
    return probs / total


# ---------------------------------------------------------------------------
# Step 3 — stochastic opinion selection + truncated-normal error
# ---------------------------------------------------------------------------

def sample_new_opinion(
    probs: np.ndarray,
    candidates: Sequence[float],
    sigma: float,
    rng: np.random.Generator,
) -> float:
    """
    Draw one candidate opinion according to `probs`, then add truncated-normal noise.

    Truncation to [0, 1] follows Denton 2026 Section 1.2 Step 3.
    We use rejection sampling (bounded iterations) for truncation to avoid scipy dep.
    Why rejection: simpler dependency footprint; sigma is small (≈0.08) so
    rejection rarely exceeds 5 draws.
    """
    candidates_arr = np.asarray(candidates, dtype=float)
    chosen_idx = rng.choice(len(candidates_arr), p=probs)
    mu = candidates_arr[chosen_idx]

    if np.isclose(sigma, 0.0):
        return float(mu)

    # Rejection sampling for truncated normal on [0,1]
    for _ in range(200):
        val = rng.normal(mu, sigma)
        if 0.0 <= val <= 1.0:
            return float(val)
    # Fallback: clip (very rare with sigma=0.08 and mu in [0,1])
    return float(np.clip(rng.normal(mu, sigma), 0.0, 1.0))


# ---------------------------------------------------------------------------
# Full conformity update (Steps 1-3 + personal belief integration)
# Two mechanisms selectable via belief_integration parameter:
#   "paper"     — literal Section 1.3.2: s_i inserted into extended sample,
#                 k-dispersal + g + Eq.3 runs on n+1 vector, then P(s_i) is
#                 multiplied by β (≡ α in paper) and renormalized.  DEFAULT.
#   "two-level" — sensitivity variant (NOT in paper): β controls a first-level
#                 coin flip between personal vs social branch; social branch
#                 runs adoption_probabilities on neighbors only.  Used only
#                 for sensitivity analysis; known deviation from paper.
# ---------------------------------------------------------------------------

def conformity_update(
    x_personal: float,
    x_neighbors: Sequence[float],
    beta: float,
    d: float,
    sigma: float,
    k: int = 2,
    rng: np.random.Generator | None = None,
    belief_integration: str = "paper",
) -> float:
    """
    Execute one full conformity update step for a focal agent.

    belief_integration="paper" (default, Denton Sec 1.3.2 literal):
        Extended sample x_i = (s_i, x_1, ..., x_n) of length n+1.
        Steps 1-3 (k-dispersal, g via Eq. 4, adoption prob via Eq. 3) run on
        this extended vector with uniform base 1/(n+1).
        After computing raw probabilities, P(s_i) is multiplied by β (the paper
        calls this weight α; we use β ≡ α throughout the project per CLAUDE.md).
        The vector is renormalized to sum to 1, then one opinion is sampled and
        σ noise is added.

        For d ≤ 1, P(s_i) ≥ (1-d)/(n+1) > 0 before multiplication, so the β
        anchor always has positive weight — this removes the "β×0 failure mode"
        that motivated the two-level variant.

    belief_integration="two-level" (sensitivity-only, bilinçli sapma from paper):
        First-level coin flip: P(personal) = β/(β+n), P(social) = n/(β+n).
        Social branch runs adoption_probabilities on neighbors only.
        This variant is retained for sensitivity comparison only.

    Args:
        x_personal        : agent's own current opinion (s_i in the paper)
        x_neighbors       : opinions sampled from network neighbors
        beta              : personal-belief weight (≡ α in Denton 2026, ≥0)
        d                 : conformity intensity (>0 conformist, =0 random)
        sigma             : truncated-normal error SD
        k                 : dispersal parameter
        rng               : numpy Generator (seeded externally for reproducibility)
        belief_integration: "paper" (default) or "two-level" (sensitivity only)

    Returns:
        Updated opinion in [0, 1].
    """
    if rng is None:
        rng = np.random.default_rng()

    neighbors_arr = np.asarray(x_neighbors, dtype=float)
    n_social = len(neighbors_arr)

    if n_social == 0:
        # No social information at all — stay with personal belief + noise
        return sample_new_opinion(np.array([1.0]), [x_personal], sigma, rng)

    # ------------------------------------------------------------------
    # "paper" path — literal Section 1.3.2
    # ------------------------------------------------------------------
    if belief_integration == "paper":
        # Build extended sample: personal opinion first, then neighbors
        extended = np.concatenate([[x_personal], neighbors_arr])  # length n+1
        n_ext = len(extended)

        # Steps 1-3 on the extended sample (base uniform = 1/(n+1))
        g_vals = np.array([compute_g(x, extended, k) for x in extended])
        raw_probs = (1.0 + d * g_vals) / n_ext   # Eq. 3 with n = n+1
        raw_probs = np.clip(raw_probs, 0.0, 1.0)

        # Multiply personal opinion slot (index 0) by β (≡ α in paper)
        # β=0 → personal gets zero weight; β=1 → treated like one neighbor;
        # β>>1 → personal dominates.
        raw_probs[0] *= beta

        total = raw_probs.sum()
        if np.isclose(total, 0.0):
            # Full degenerate fallback: treat personal with unit weight
            raw_probs[0] = 1.0
            total = 1.0
        probs = raw_probs / total

        return sample_new_opinion(probs, extended.tolist(), sigma, rng)

    # ------------------------------------------------------------------
    # "two-level" path — sensitivity-only variant (not in paper)
    # Bilinçli sapma: two-level sabit-β/(β+n) coin flip.  Yalnızca
    # duyarlılık kontrolünde kullanılır; ana sonuçlar "paper" modundadır.
    # ------------------------------------------------------------------
    elif belief_integration == "two-level":
        weight_personal = float(beta)
        weight_social = float(n_social)
        total_weight = weight_personal + weight_social

        if np.isclose(total_weight, 0.0):
            return float(x_personal)

        p_choose_personal = weight_personal / total_weight

        if rng.random() < p_choose_personal:
            return sample_new_opinion(np.array([1.0]), [x_personal], sigma, rng)
        else:
            social_probs = adoption_probabilities(neighbors_arr, d, k)
            return sample_new_opinion(social_probs, neighbors_arr.tolist(), sigma, rng)

    else:
        raise ValueError(
            f"Unknown belief_integration='{belief_integration}'. "
            "Use 'paper' (default) or 'two-level' (sensitivity only)."
        )


# ---------------------------------------------------------------------------
# DeGroot null-model update (one-stage weighted average + Eq. 5 noise)
# ---------------------------------------------------------------------------

def degroot_update(
    x_personal: float,
    x_neighbors: Sequence[float],
    beta: float,
    sigma: float,
    rng: np.random.Generator | None = None,
) -> float:
    """
    One-stage French-DeGroot update: weighted average with personal belief weight β.

    x_new = (β * x_personal + Σ x_j) / (β + n)   then + truncated-normal noise.

    Noise scaling follows Denton 2026 Eq. 5: the effective SD of the noise is
        σ_x̄ = σ * sqrt(Σ w_i²)
    where weights w_i are normalised: w_personal = β/(β+n), w_j = 1/(β+n) each.
    For equal-weight case this gives σ_x̄ = σ * sqrt(β²+n) / (β+n).
    When n=0 (isolated agent), σ_x̄ = σ (weight on personal = 1.0).

    Why include beta: mirrors the conformity model's β parameterisation so
    that both models are directly comparable at the same β value (Denton Sec 1.1).

    Eq. 5 reference: Denton et al. 2026 Section 1.1, Equation 5.
    """
    if rng is None:
        rng = np.random.default_rng()

    neighbors_arr = np.asarray(x_neighbors, dtype=float)
    n = len(neighbors_arr)

    if n > 0:
        mu = (beta * x_personal + neighbors_arr.sum()) / (beta + n)
        # Eq. 5 noise scaling: σ_x̄ = σ * sqrt(Σ w_i²) with w_i = 1/(β+n), w_self = β/(β+n)
        sum_w_sq = (beta ** 2 + n) / (beta + n) ** 2
        sigma_eff = sigma * float(np.sqrt(sum_w_sq))
    else:
        mu = x_personal
        sigma_eff = sigma  # isolated agent: weight on personal = 1.0

    mu = float(np.clip(mu, 0.0, 1.0))

    return sample_new_opinion(np.array([1.0]), [mu], sigma_eff, rng)
