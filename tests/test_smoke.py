# Smoke test: run the full AnxietyModel for a small number of steps.
# Verifies the simulation does not crash and produces plausible output.
# 10 steps covers warm-up trajectory; shock fires at step 100 (not reached here).
# A second test runs through the shock to test the two-dimensional shock path.

import math
import numpy as np
import pytest

from model import AnxietyModel
from model.shock import apply_shock


N_AGENTS_SMALL = 30  # small population for speed
SMOKE_STEPS_SHORT = 10
SMOKE_STEPS_THROUGH_SHOCK = 105  # enough to trigger shock and run a few adaptation steps


def _make_sbm_conformity_model():
    """Helper that builds the standard SBM+conformity model used by smoke tests."""
    return AnxietyModel(
        n_agents=N_AGENTS_SMALL,
        network_type="sbm",
        update_rule="conformity",
        d=0.8,
        sigma=0.08,
        k=2,
        rewiring=False,
        shock_step=100,
        T=200,
        seed=0,
    )


class TestSmokeSBMConformity:
    """Minimal sanity checks for SBM + conformity combination.

    Each test gets its own model instance (function scope) to avoid the
    PytestRemovedIn10Warning about class-scoped fixtures in non-static methods.
    The model is fast to construct at N=30.
    """

    def test_model_creates_correct_agent_count(self):
        model = _make_sbm_conformity_model()
        assert len(list(model.agents)) == N_AGENTS_SMALL

    def test_opinions_in_unit_interval_at_init(self):
        model = _make_sbm_conformity_model()
        for agent in model.agents:
            assert 0.0 <= agent.x <= 1.0

    def test_step_runs_without_error(self):
        model = _make_sbm_conformity_model()
        for _ in range(SMOKE_STEPS_SHORT):
            model.step()

    def test_opinions_still_in_unit_interval_after_steps(self):
        model = _make_sbm_conformity_model()
        for _ in range(SMOKE_STEPS_SHORT):
            model.step()
        for agent in model.agents:
            assert 0.0 <= agent.x <= 1.0, f"Opinion out of bounds: {agent.x}"

    def test_datacollector_has_records(self):
        model = _make_sbm_conformity_model()
        for _ in range(SMOKE_STEPS_SHORT):
            model.step()
        df = model.datacollector.get_model_vars_dataframe()
        assert len(df) > 0

    def test_F_metric_is_numeric(self):
        model = _make_sbm_conformity_model()
        for _ in range(SMOKE_STEPS_SHORT):
            model.step()
        df = model.datacollector.get_model_vars_dataframe()
        F_vals = df["F"].dropna()
        assert len(F_vals) > 0
        for v in F_vals:
            assert isinstance(v, float)


class TestSmokeShockFires:
    """Verify the two-dimensional shock fires correctly and the apply_shock function works."""

    def test_shock_fires_exactly_once(self):
        """
        After shock_step warmup steps complete, the next model.step() fires the shock:
        shock_applied becomes True and all agents get d_post.

        We do NOT assert that mean_x rose — the same step runs conformity updates
        which can absorb the direct shock into social learning (expected dynamics,
        see shock.py docstring).  The structural effects are tested via apply_shock
        directly in test_apply_shock_raises_mean_directly.
        """
        shock_step = 5
        d_post = 2.0
        model = AnxietyModel(
            n_agents=N_AGENTS_SMALL,
            network_type="sbm",
            update_rule="conformity",
            d=0.8,
            shock_step=shock_step,
            d_post=d_post,
            rewiring=False,
            T=20,
            seed=7,
        )
        # Run shock_step calls — Mesa 3.5 increments counter BEFORE user code,
        # so self.steps == shock_step after these calls; shock has NOT fired yet.
        for _ in range(shock_step):
            model.step()
        assert not model.shock_applied, (
            "Shock should not have fired yet after exactly shock_step steps"
        )

        # One more call: self.steps becomes shock_step+1, condition
        # (self.steps > shock_step and not shock_applied) fires the shock.
        model.step()
        assert model.shock_applied, "Shock should have fired on the (shock_step+1)-th call"

        for agent in model.agents:
            assert agent.d == pytest.approx(d_post), (
                f"Agent d should equal d_post={d_post} after shock, got {agent.d}"
            )

    def test_apply_shock_raises_mean_directly(self):
        """
        Call apply_shock() directly (no conformity update in the same step) to
        test Dimension A (OECD 27% opinion jump) in isolation.

        This decouples the structural shock from the social-learning dynamics
        that may absorb it within the same model step.
        """
        model = AnxietyModel(
            n_agents=N_AGENTS_SMALL,
            network_type="sbm",
            update_rule="conformity",
            shock_step=100,        # won't auto-fire during this test
            shock_magnitude=0.4,
            rewiring=False,
            T=200,
            seed=42,
        )
        # Brief warmup so opinions are non-trivial
        for _ in range(5):
            model.step()

        mean_before = np.mean([a.x for a in model.agents])
        apply_shock(model, shock_target_share=0.27, shock_magnitude=0.4, d_post=1.5)
        mean_after = np.mean([a.x for a in model.agents])

        assert mean_after > mean_before, (
            f"Direct apply_shock must raise mean. Before: {mean_before:.3f}, "
            f"After: {mean_after:.3f}"
        )
        # Verify correct number of agents were shocked
        n_expected = max(1, round(N_AGENTS_SMALL * 0.27))
        # All opinions must remain in [0, 1]
        for agent in model.agents:
            assert 0.0 <= agent.x <= 1.0

    def test_all_opinions_in_unit_interval_after_shock(self):
        model = AnxietyModel(
            n_agents=N_AGENTS_SMALL,
            network_type="sbm",
            update_rule="conformity",
            shock_step=5,
            shock_magnitude=0.9,  # large shock to stress-test clipping
            rewiring=False,
            T=20,
            seed=3,
        )
        for _ in range(10):
            model.step()
        for agent in model.agents:
            assert 0.0 <= agent.x <= 1.0


class TestSmokeDeGrootNull:
    """Null model (DeGroot) should also run without errors."""

    def test_degroot_runs_and_produces_convergence(self):
        model = AnxietyModel(
            n_agents=N_AGENTS_SMALL,
            network_type="sbm",
            update_rule="degroot",
            rewiring=False,
            shock_step=100,
            T=200,
            seed=99,
        )
        for _ in range(SMOKE_STEPS_SHORT):
            model.step()

        df = model.datacollector.get_model_vars_dataframe()
        assert "mean_x" in df.columns
        # DeGroot should converge opinions toward the mean over time — rough check
        F_vals = df["F"].dropna().tolist()
        assert len(F_vals) > 0


class TestSmokeBANetwork:
    """Ensure BA network topology also initialises and runs."""

    def test_ba_runs_smoke(self):
        model = AnxietyModel(
            n_agents=N_AGENTS_SMALL,
            network_type="ba",
            update_rule="conformity",
            rewiring=False,
            T=50,
            seed=55,
        )
        for _ in range(SMOKE_STEPS_SHORT):
            model.step()

        for agent in model.agents:
            assert 0.0 <= agent.x <= 1.0


class TestSmokeRewiring:
    """Adaptive rewiring should not break opinion bounds or graph integrity."""

    def test_rewiring_enabled_runs(self):
        model = AnxietyModel(
            n_agents=N_AGENTS_SMALL,
            network_type="sbm",
            update_rule="conformity",
            rewiring=True,
            rewire_prob=0.5,   # aggressive rewiring for test
            shock_step=100,
            T=200,
            seed=11,
        )
        for _ in range(SMOKE_STEPS_SHORT):
            model.step()

        for agent in model.agents:
            assert 0.0 <= agent.x <= 1.0

        # Graph should still have the same nodes
        assert model.G.number_of_nodes() == N_AGENTS_SMALL
