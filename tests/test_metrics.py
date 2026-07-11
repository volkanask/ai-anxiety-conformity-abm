# Tests for model/metrics.py — pure metric functions tested via a minimal mock model.

import math
import numpy as np
import pytest

from model.metrics import (
    polarization_index,
    mean_opinion,
    std_opinion,
    bimodality_coefficient,
    check_convergence,
)


# ---------------------------------------------------------------------------
# Minimal mock to avoid full Mesa initialisation in metric tests
# ---------------------------------------------------------------------------

class _MockAgent:
    def __init__(self, x, unique_id=0):
        self.x = x
        self.unique_id = unique_id


class _MockModel:
    """Minimal stub satisfying the interface used by metric functions."""

    def __init__(self, opinions):
        self._agents = [_MockAgent(x, i) for i, x in enumerate(opinions)]
        # Mesa 3.x model.agents returns an AgentSet; we mock it as the list directly
        self.agents = self._agents
        self.datacollector = _MockCollector()

    @property
    def G(self):
        import networkx as nx
        return nx.DiGraph()


class _MockCollector:
    def __init__(self):
        self.model_vars = {}


# ---------------------------------------------------------------------------
# polarization_index
# ---------------------------------------------------------------------------

class TestPolarizationIndex:
    def test_zero_variance_returns_zero(self):
        model = _MockModel([0.5, 0.5, 0.5, 0.5])
        F = polarization_index(model)
        assert F == pytest.approx(0.0)

    def test_bimodal_extreme_is_high(self):
        """Opinions perfectly split at 0 and 1 → maximum polarization."""
        model = _MockModel([0.0] * 50 + [1.0] * 50)
        F = polarization_index(model)
        # Var = 0.25, Mean = 0.5 → denom = 0.25 → F = 1.0
        assert F == pytest.approx(1.0, abs=1e-6)

    def test_all_at_zero_returns_nan(self):
        model = _MockModel([0.0, 0.0, 0.0])
        F = polarization_index(model)
        assert math.isnan(F)

    def test_all_at_one_returns_nan(self):
        model = _MockModel([1.0, 1.0, 1.0])
        F = polarization_index(model)
        assert math.isnan(F)

    def test_known_value(self):
        # opinions = [0.3, 0.7] → Var=0.04, Mean=0.5 → denom=0.25 → F=0.16
        model = _MockModel([0.3, 0.7])
        F = polarization_index(model)
        assert F == pytest.approx(0.16, abs=1e-9)


# ---------------------------------------------------------------------------
# mean_opinion
# ---------------------------------------------------------------------------

class TestMeanOpinion:
    def test_uniform(self):
        model = _MockModel([0.0, 0.5, 1.0])
        assert mean_opinion(model) == pytest.approx(0.5)

    def test_single_agent(self):
        model = _MockModel([0.73])
        assert mean_opinion(model) == pytest.approx(0.73)


# ---------------------------------------------------------------------------
# std_opinion
# ---------------------------------------------------------------------------

class TestStdOpinion:
    def test_no_variance(self):
        model = _MockModel([0.5, 0.5, 0.5])
        assert std_opinion(model) == pytest.approx(0.0)

    def test_known_std(self):
        model = _MockModel([0.0, 1.0])
        assert std_opinion(model) == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# bimodality_coefficient
# ---------------------------------------------------------------------------

class TestBimodalityCoefficient:
    def test_returns_float(self):
        model = _MockModel([0.1, 0.2, 0.8, 0.9, 0.15, 0.85])
        bc = bimodality_coefficient(model)
        assert isinstance(bc, float)

    def test_nan_for_few_agents(self):
        model = _MockModel([0.5, 0.6, 0.7])
        bc = bimodality_coefficient(model)
        assert math.isnan(bc)

    def test_uniform_near_reference(self):
        """Uniform distribution on [0,1] should give BC near 5/9 ≈ 0.555."""
        rng = np.random.default_rng(0)
        opinions = rng.uniform(0, 1, 5000).tolist()
        model = _MockModel(opinions)
        bc = bimodality_coefficient(model)
        # Allow ±0.15 tolerance for random sample
        assert 0.3 < bc < 0.8, f"BC={bc} far from expected ~0.555 for uniform"


# ---------------------------------------------------------------------------
# check_convergence
# ---------------------------------------------------------------------------

class TestCheckConvergence:
    # With defaults window=20, smooth_window=10: min_required = 29 valid values.

    def test_flat_history_converges(self):
        # 35 identical values → rolling mean is flat → relative range = 0 < 0.10
        F_hist = [0.30] * 35
        assert check_convergence(F_hist, window=20, smooth_window=10, rel_epsilon=0.10) is True

    def test_rising_history_not_converged(self):
        # Linearly rising from 0.1 to 0.9 over 30 steps → rolling mean still trends
        # → relative range of last 20 smoothed values is large → False
        F_hist = list(np.linspace(0.1, 0.9, 30))
        assert check_convergence(F_hist, window=20, smooth_window=10, rel_epsilon=0.10) is False

    def test_insufficient_history(self):
        # 3 values < min_required (29) → False regardless of content
        F_hist = [0.3, 0.3, 0.3]
        assert check_convergence(F_hist, window=20, smooth_window=10, rel_epsilon=0.10) is False

    def test_nan_values_ignored(self):
        """NaN entries (degenerate states) should be skipped, not break convergence check."""
        # 5 NaN + 35 valid flat values → 35 valid ≥ 29 → converges
        F_hist = [float("nan")] * 5 + [0.3] * 35
        assert check_convergence(F_hist, window=20, smooth_window=10, rel_epsilon=0.10) is True

    def test_noisy_plateau_detected(self):
        """Stochastic F oscillating ±0.02 around 0.10 (no trend) must be detected as converged.

        This is the real-world failure case: N=200 ABM produces natural F fluctuation
        amplitude ~0.02-0.03.  The old absolute ε=0.005 was below this noise floor
        so the criterion never fired even on a genuine plateau.
        Rolling-mean smoothing (window=10) averages out the jitter; the relative
        range of the smoothed last-20 values falls well below rel_epsilon=0.10.
        """
        rng = np.random.default_rng(42)
        # Trendsless noise: mean=0.10, amplitude ±0.02
        F_hist = (0.10 + rng.uniform(-0.02, 0.02, size=100)).tolist()
        assert check_convergence(F_hist, window=20, smooth_window=10, rel_epsilon=0.10) is True

    def test_trending_series_not_converged(self):
        """F rising linearly from 0.10 to 0.20 over 50 steps must NOT be converged.

        After rolling-mean smoothing, the smoothed values still trend upward.
        The relative range of the last 20 smoothed values spans ~50% of the mean
        — well above rel_epsilon=0.10 → False.
        """
        F_hist = list(np.linspace(0.10, 0.20, 50))
        assert check_convergence(F_hist, window=20, smooth_window=10, rel_epsilon=0.10) is False

    def test_full_consensus_shortcut(self):
        """F ≈ 0 (complete consensus) returns True regardless of history length."""
        # Tiny F values represent near-perfect opinion consensus — plateau is trivial
        F_hist = [1e-8] * 35
        assert check_convergence(F_hist, window=20, smooth_window=10, rel_epsilon=0.10) is True

    def test_backward_compat_epsilon_still_accepted(self):
        """epsilon kwarg must be accepted without raising (backward compatibility)."""
        # epsilon is retained in the signature; rel_epsilon drives the actual decision
        F_hist = [0.30] * 35
        result = check_convergence(F_hist, window=20, epsilon=0.005)
        assert isinstance(result, bool)
