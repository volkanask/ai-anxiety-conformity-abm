# Tests for model/conformity.py — pure functions, no Mesa dependency.
# Each test corresponds to a specific claim in Denton 2026 Sec 1.2 / 1.3.

import numpy as np
import pytest

from model.conformity import (
    adoption_probabilities,
    conformity_update,
    degroot_update,
    k_dispersal,
    compute_g,
    sample_new_opinion,
)


# ---------------------------------------------------------------------------
# k_dispersal
# ---------------------------------------------------------------------------

class TestKDispersal:
    def test_paper_example_k2(self):
        """Denton 2026 Sec 1.2: k-dispersal of 0.5 in sample (0.5,0.75,0.71,0.9) is 0.46."""
        x_i = 0.5
        others = [0.75, 0.71, 0.9]
        result = k_dispersal(x_i, others, k=2)
        # Two smallest distances: |0.5-0.71|=0.21, |0.5-0.75|=0.25 → sum=0.46
        assert abs(result - 0.46) < 1e-9

    def test_paper_example_k2_center(self):
        """k-dispersal of 0.71 in sample (0.5,0.75,0.71,0.9) with k=2 is 0.23."""
        x_i = 0.71
        others = [0.5, 0.75, 0.9]
        result = k_dispersal(x_i, others, k=2)
        # Two smallest: |0.71-0.75|=0.04, |0.71-0.9|=0.19 → sum=0.23
        assert abs(result - 0.23) < 1e-9

    def test_empty_others_returns_zero(self):
        assert k_dispersal(0.5, [], k=2) == 0.0

    def test_k_larger_than_others_uses_all(self):
        """When k >= len(others), use all distances."""
        result = k_dispersal(0.5, [0.8], k=5)
        assert abs(result - 0.3) < 1e-9

    def test_identical_opinions_dispersal_zero(self):
        result = k_dispersal(0.5, [0.5, 0.5], k=2)
        assert result == 0.0


# ---------------------------------------------------------------------------
# compute_g
# ---------------------------------------------------------------------------

class TestComputeG:
    def test_center_opinion_gets_positive_g(self):
        """The most central opinion should have positive g (conformist prefers it)."""
        # x=(0.5, 0.75, 0.71, 0.9): 0.71 is most central
        sample = [0.5, 0.75, 0.71, 0.9]
        g_center = compute_g(0.71, sample, k=2)
        g_outlier = compute_g(0.5, sample, k=2)
        assert g_center > 0, f"Expected g(0.71) > 0, got {g_center}"
        assert g_outlier < 0, f"Expected g(0.5) < 0, got {g_outlier}"

    def test_all_identical_returns_zero(self):
        """If all opinions are identical, all g values should be 0 (edge case row 5)."""
        sample = [0.5, 0.5, 0.5]
        g = compute_g(0.5, sample, k=2)
        assert g == 0.0

    def test_g_zero_dispersal_positive_mean(self):
        """x_i with zero dispersal and positive mean dispersal → g = 1 (row 3, Eq. 4).

        With k=2 and sample=[0.5, 0.5, 0.5, 0.9], when x_i=0.5 (index 0) is focal,
        others=[0.5, 0.5, 0.9].  k=2 smallest dists = [0, 0] → f_i = 0.
        Meanwhile 0.9's dispersal is |0.9-0.5|+|0.9-0.5|=0.8 > 0, so f_mean > 0.
        Row 3 condition (f_i=0 AND ∃j: f_j,k>0) fires → g = 1.
        """
        sample = [0.5, 0.5, 0.5, 0.9]
        g = compute_g(0.5, sample, k=2)
        assert g == 1.0


# ---------------------------------------------------------------------------
# adoption_probabilities  — Eq. 3 (corrected: (1 + d*g) / n)
# ---------------------------------------------------------------------------

class TestAdoptionProbabilities:
    def test_probabilities_sum_to_one(self):
        sample = [0.5, 0.75, 0.71]
        probs = adoption_probabilities(sample, d=0.8, k=2)
        assert abs(probs.sum() - 1.0) < 1e-9

    def test_probabilities_non_negative(self):
        sample = [0.1, 0.5, 0.9]
        probs = adoption_probabilities(sample, d=0.8, k=2)
        assert np.all(probs >= 0.0)

    def test_conformist_prefers_central(self):
        """With d>0, the most central opinion gets higher probability."""
        sample = [0.5, 0.71, 0.75, 0.9]
        probs = adoption_probabilities(sample, d=0.8, k=2)
        idx_central = sample.index(0.71)
        idx_outlier = sample.index(0.5)
        assert probs[idx_central] > probs[idx_outlier]

    def test_d_zero_uniform(self):
        """With d=0, Eq. 3 reduces to (1+0)/n = 1/n — uniform distribution.

        This is unchanged by the Eq. 3 correction: when d=0, the g term vanishes
        and each probability is exactly 1/n regardless of sample values.
        """
        sample = [0.1, 0.5, 0.9]
        probs = adoption_probabilities(sample, d=0.0, k=2)
        assert np.allclose(probs, [1 / 3, 1 / 3, 1 / 3], atol=1e-9)

    def test_single_opinion(self):
        probs = adoption_probabilities([0.5], d=0.8, k=2)
        assert abs(probs[0] - 1.0) < 1e-9

    def test_eq3_regression_paper_example(self):
        """Hand-computed regression: sample=(0.5,0.75,0.71,0.9), k=2, d=0.8.

        Step 1 — k-dispersals (each focal, k=2 smallest from others):
          f(0.5)  vs [0.75,0.71,0.9]:  |−0.75|=0.25, |−0.71|=0.21, |−0.9|=0.4
                  → 2 smallest = 0.21+0.25 = 0.46
          f(0.75) vs [0.5,0.71,0.9]:   |−0.5|=0.25, |−0.71|=0.04, |−0.9|=0.15
                  → 2 smallest = 0.04+0.15 = 0.19
          f(0.71) vs [0.5,0.75,0.9]:   |−0.5|=0.21, |−0.75|=0.04, |−0.9|=0.19
                  → 2 smallest = 0.04+0.19 = 0.23
          f(0.9)  vs [0.5,0.75,0.71]:  |−0.5|=0.4, |−0.75|=0.15, |−0.71|=0.19
                  → 2 smallest = 0.15+0.19 = 0.34
          f_mean = (0.46+0.19+0.23+0.34)/4 = 0.305

        Step 2 — g values (Eq. 4):
          g(0.5):  f_i=0.46 > f_mean → Row 1, Group I={0.46,0.34}, denom=0.80
                   g = −0.46/0.80 = −0.575
          g(0.75): f_i=0.19 < f_mean → Row 2, Group II={0.19,0.23},
                   inv_sum = 1/0.19+1/0.23 ≈ 5.2632+4.3478 = 9.6110
                   g = (1/0.19)/9.6110 ≈ 0.5476
          g(0.71): f_i=0.23 < f_mean → Row 2, same Group II,
                   g = (1/0.23)/9.6110 ≈ 0.4523
          g(0.9):  f_i=0.34 > f_mean → Row 1, Group I={0.46,0.34}, denom=0.80
                   g = −0.34/0.80 = −0.425

        Step 3 — Eq. 3 corrected: P_k = (1 + d*g) / n  with n=4, d=0.8:
          P(0.5)  = (1 + 0.8*(−0.575))/4 = (1 − 0.46)/4 = 0.54/4 = 0.1350
          P(0.75) = (1 + 0.8*0.5476)/4  = 1.4381/4       ≈ 0.3595
          P(0.71) = (1 + 0.8*0.4523)/4  = 1.3618/4       ≈ 0.3405
          P(0.9)  = (1 + 0.8*(−0.425))/4 = (1 − 0.34)/4 = 0.66/4 = 0.1650
          Sum = 1.000  (no clipping needed: d ≤ 1 guarantees all P ≥ 0)
        """
        sample = [0.5, 0.75, 0.71, 0.9]
        probs = adoption_probabilities(sample, d=0.8, k=2)
        assert abs(probs.sum() - 1.0) < 1e-9
        # Exact values from hand computation above
        expected = np.array([0.1350, 0.3595, 0.3405, 0.1650])
        assert np.allclose(probs, expected, atol=1e-3), (
            f"Eq. 3 regression failed: got {probs}, expected ≈ {expected}"
        )
        # Ordering: central (0.71) > (0.75) > outliers
        assert probs[2] > probs[0], "Central opinion must dominate outlier"
        assert probs[2] > probs[3], "Central opinion must dominate far outlier"


# ---------------------------------------------------------------------------
# sample_new_opinion
# ---------------------------------------------------------------------------

class TestSampleNewOpinion:
    def test_output_in_unit_interval(self):
        rng = np.random.default_rng(0)
        for _ in range(100):
            val = sample_new_opinion(
                np.array([1.0]), [0.5], sigma=0.08, rng=rng
            )
            assert 0.0 <= val <= 1.0

    def test_sigma_zero_exact_copy(self):
        rng = np.random.default_rng(0)
        val = sample_new_opinion(np.array([1.0]), [0.7], sigma=0.0, rng=rng)
        assert val == pytest.approx(0.7)

    def test_extreme_candidates_truncated(self):
        """Even if candidate is at boundary, noise must stay in [0,1]."""
        rng = np.random.default_rng(123)
        for _ in range(50):
            val = sample_new_opinion(np.array([1.0]), [0.0], sigma=0.08, rng=rng)
            assert 0.0 <= val <= 1.0
        for _ in range(50):
            val = sample_new_opinion(np.array([1.0]), [1.0], sigma=0.08, rng=rng)
            assert 0.0 <= val <= 1.0


# ---------------------------------------------------------------------------
# conformity_update (integration tests — "paper" mode default)
# ---------------------------------------------------------------------------

class TestConformityUpdate:
    def test_output_in_unit_interval(self):
        rng = np.random.default_rng(42)
        for _ in range(50):
            x_new = conformity_update(
                x_personal=0.5,
                x_neighbors=[0.4, 0.45, 0.9],
                beta=2.0,
                d=0.8,
                sigma=0.08,
                k=2,
                rng=rng,
                belief_integration="paper",
            )
            assert 0.0 <= x_new <= 1.0, f"Out of bounds: {x_new}"

    def test_high_beta_anchors_to_personal(self):
        """Very high β means personal opinion dominates — output clusters near personal.

        Literal Sec 1.3.2 mechanism with β=100, x_personal=0.1, neighbors=[0.8,0.9,0.85]:
          Extended sample: (0.1, 0.8, 0.9, 0.85), n_ext=4.
          Dispersal of 0.1 within this sample (k=2 from [0.8,0.9,0.85]):
            2 smallest: |0.1-0.8|=0.7, |0.1-0.85|=0.75 → f(0.1) ≈ 1.45
          f_mean ≈ 0.4625 → g(0.1) = −1.0 (most dispersed, Row 1).
          raw_prob[0] = (1+0.8*(−1.0))/4 = 0.05  then ×100 = 5.0.
          Social probs each ≈ 0.31−0.34.  After renorm P(personal) ≈ 0.84.
          With σ=0, mean output ≈ 0.84×0.1 + 0.16×0.84 ≈ 0.22 << 0.4.
        """
        rng = np.random.default_rng(7)
        results = []
        for _ in range(200):
            x_new = conformity_update(
                x_personal=0.1,
                x_neighbors=[0.8, 0.9, 0.85],
                beta=100.0,
                d=0.8,
                sigma=0.0,
                k=2,
                rng=rng,
                belief_integration="paper",
            )
            results.append(x_new)
        mean_result = np.mean(results)
        # High β → P(personal) ≈ 0.84, mean stays near 0.1
        assert mean_result < 0.4, f"Expected mean near 0.1, got {mean_result}"

    def test_zero_beta_uses_only_social(self):
        """β=0 → personal opinion slot gets weight 0 after multiplication → only social.

        With β=0 in "paper" mode: raw_probs[0] *= 0 → P(personal) = 0 exactly.
        The agent always copies from the social cluster (0.8, 0.82, 0.85).
        """
        rng = np.random.default_rng(99)
        results = []
        for _ in range(200):
            x_new = conformity_update(
                x_personal=0.1,
                x_neighbors=[0.8, 0.82, 0.85],
                beta=0.0,
                d=0.8,
                sigma=0.0,
                k=2,
                rng=rng,
                belief_integration="paper",
            )
            results.append(x_new)
        mean_result = np.mean(results)
        # Social cluster is around 0.82 — agent should converge there
        assert mean_result > 0.5, f"Expected mean near social cluster, got {mean_result}"

    def test_two_level_sensitivity_variant(self):
        """belief_integration='two-level' (sensitivity-only variant) still functions.

        Two-level: P(personal) = β/(β+n). With β=100, n=3: P(personal)=100/103≈0.971.
        Mean output must cluster near x_personal=0.1.
        This variant is NOT the paper mechanism — tested only to confirm the
        sensitivity pathway remains usable after the Eq.3/Sec1.3.2 refactor.
        """
        rng = np.random.default_rng(11)
        results = []
        for _ in range(200):
            x_new = conformity_update(
                x_personal=0.1,
                x_neighbors=[0.8, 0.9, 0.85],
                beta=100.0,
                d=0.8,
                sigma=0.0,
                k=2,
                rng=rng,
                belief_integration="two-level",
            )
            results.append(x_new)
        mean_result = np.mean(results)
        assert mean_result < 0.3, (
            f"Two-level: high β should anchor near personal=0.1, got {mean_result}"
        )

    def test_two_level_zero_beta_social_only(self):
        """Two-level variant, β=0 → P(social)=1, ignores personal opinion."""
        rng = np.random.default_rng(55)
        results = []
        for _ in range(200):
            x_new = conformity_update(
                x_personal=0.1,
                x_neighbors=[0.8, 0.82, 0.85],
                beta=0.0,
                d=0.8,
                sigma=0.0,
                k=2,
                rng=rng,
                belief_integration="two-level",
            )
            results.append(x_new)
        mean_result = np.mean(results)
        assert mean_result > 0.5, (
            f"Two-level β=0: should copy social cluster ~0.82, got {mean_result}"
        )

    def test_invalid_belief_integration_raises(self):
        """Unknown belief_integration value must raise ValueError."""
        rng = np.random.default_rng(0)
        with pytest.raises(ValueError, match="belief_integration"):
            conformity_update(
                x_personal=0.5,
                x_neighbors=[0.4, 0.6],
                beta=1.0,
                d=0.8,
                sigma=0.0,
                k=2,
                rng=rng,
                belief_integration="unknown_mode",
            )


# ---------------------------------------------------------------------------
# degroot_update  — includes Eq. 5 noise scaling
# ---------------------------------------------------------------------------

class TestDeGrootUpdate:
    def test_output_in_unit_interval(self):
        rng = np.random.default_rng(0)
        for _ in range(50):
            val = degroot_update(
                x_personal=0.3,
                x_neighbors=[0.6, 0.7, 0.8],
                beta=2.0,
                sigma=0.0,
                rng=rng,
            )
            assert 0.0 <= val <= 1.0

    def test_weighted_average_formula(self):
        """With sigma=0, output equals (β*x_self + sum(neighbors)) / (β + n)."""
        rng = np.random.default_rng(0)
        x_personal = 0.2
        neighbors = [0.8, 0.8, 0.8]
        beta = 2.0
        expected = (beta * x_personal + sum(neighbors)) / (beta + len(neighbors))
        result = degroot_update(x_personal, neighbors, beta=beta, sigma=0.0, rng=rng)
        assert abs(result - expected) < 1e-9

    def test_eq5_noise_scaling_isolated_agent(self):
        """Isolated agent (no neighbors): sigma_eff = sigma (weight on personal = 1.0).

        Eq. 5: sigma_x̄ = sigma * sqrt(sum(w_i²)).  With n=0, w_personal=1.0,
        sum(w²) = 1.0 → sigma_eff = sigma.  With sigma=0 output = x_personal.
        """
        rng = np.random.default_rng(0)
        result = degroot_update(
            x_personal=0.5, x_neighbors=[], beta=2.0, sigma=0.0, rng=rng
        )
        assert abs(result - 0.5) < 1e-9

    def test_eq5_noise_scaling_reduced_vs_raw_sigma(self):
        """Eq. 5: effective noise SD is sqrt((β²+n)/(β+n)²) × sigma < sigma for n>0.

        With β=2, n=3: sum(w²) = (4+3)/25 = 7/25, sigma_eff = sigma*sqrt(7/25).
        This ensures DeGroot noise is reduced relative to single-point sampling —
        a correctly weighted average is less noisy than any single sample.
        """
        beta = 2.0
        n = 3
        sigma = 0.5   # large sigma to make the effect visible
        sum_w_sq = (beta ** 2 + n) / (beta + n) ** 2   # = 7/25 = 0.28
        sigma_eff_expected = sigma * np.sqrt(sum_w_sq)  # ≈ 0.2646

        # Verify the theoretical sigma_eff < sigma
        assert sigma_eff_expected < sigma, (
            "Eq. 5: effective sigma for n>0 must be less than raw sigma"
        )

        # Empirical check: run many draws at sigma=0.5 vs sigma_eff and confirm
        # spread is consistent with sigma_eff, not sigma
        rng = np.random.default_rng(42)
        outputs = [
            degroot_update(
                x_personal=0.5,
                x_neighbors=[0.5, 0.5, 0.5],
                beta=beta,
                sigma=sigma,
                rng=rng,
            )
            for _ in range(2000)
        ]
        empirical_std = float(np.std(outputs))
        # Generous tolerance: empirical SD should be much closer to sigma_eff than sigma
        # sigma_eff ≈ 0.265, sigma = 0.5.  Midpoint = 0.383.
        midpoint = (sigma_eff_expected + sigma) / 2.0
        assert empirical_std < midpoint, (
            f"Eq. 5: empirical std={empirical_std:.3f} should be < midpoint={midpoint:.3f} "
            f"(sigma_eff={sigma_eff_expected:.3f}, sigma={sigma:.3f})"
        )
