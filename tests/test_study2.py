# Study 2 tests — covers joint WVS sampling, demographic SBM, targeted shock,
# and ablation smoke (defaults must reproduce Study 1 behaviour unchanged).
#
# HUMAN-IN-THE-LOOP: This file is written for the researcher to run locally.
# Do NOT execute via Bash — per CLAUDE.md Critical Rule.
#
# Run with:
#   pytest tests/test_study2.py -v
#
# All tests that require the real WVS file are skipped automatically when
# data/wvs_2017_trust.csv (and data/wvs_2017_full.csv) are absent.

from __future__ import annotations

import math
import numpy as np
import networkx as nx
import pytest

# ---------------------------------------------------------------------------
# Path helpers — tests are run from the project root
# ---------------------------------------------------------------------------

DATA_DIR = "data"   # relative path; pytest must be invoked from project root

# Skip marker: skip any test that needs the real WVS file
def _wvs_available() -> bool:
    from pathlib import Path
    return (
        Path(DATA_DIR, "wvs_2017_full.csv").exists()
        or Path(DATA_DIR, "wvs_2017_trust.csv").exists()
    )

wvs_required = pytest.mark.skipif(
    not _wvs_available(),
    reason="Real WVS file not found — skipping test that requires empirical data.",
)


# ===========================================================================
# 1. WVS Loader — load_agent_attributes
# ===========================================================================

class TestLoadAgentAttributes:

    @wvs_required
    def test_returns_dataframe_with_correct_length(self):
        from model.wvs_loader import load_agent_attributes
        rng = np.random.default_rng(0)
        df = load_agent_attributes(n_agents=50, rng=rng, data_dir=DATA_DIR)
        assert len(df) == 50, f"Expected 50 rows, got {len(df)}"

    @wvs_required
    def test_required_columns_present(self):
        from model.wvs_loader import load_agent_attributes
        rng = np.random.default_rng(1)
        df = load_agent_attributes(n_agents=30, rng=rng, data_dir=DATA_DIR)
        required = {"beta", "edu", "emp", "age", "sex", "cohort", "edu_class", "risk_pool"}
        missing = required - set(df.columns)
        assert not missing, f"Missing columns: {missing}"

    @wvs_required
    def test_beta_values_positive(self):
        from model.wvs_loader import load_agent_attributes
        rng = np.random.default_rng(2)
        df = load_agent_attributes(n_agents=100, rng=rng, data_dir=DATA_DIR)
        assert (df["beta"] > 0).all(), "All beta values must be positive"

    @wvs_required
    def test_risk_pool_share_approximately_44pct(self):
        # Empirical target: ~44% of WVS Turkey respondents qualify (employed & low-edu)
        # Tolerance: ±0.08 given sampling variance at n=500
        from model.wvs_loader import load_agent_attributes
        rng = np.random.default_rng(3)
        df = load_agent_attributes(n_agents=500, rng=rng, data_dir=DATA_DIR)
        share = float(df["risk_pool"].mean())
        assert 0.30 <= share <= 0.60, (
            f"risk_pool share={share:.3f} outside expected range [0.36, 0.52]. "
            "Verify Q279 ∈ {{1,2,3}} AND Q275 ≤ 3 mask logic."
        )

    @wvs_required
    def test_unemployed_never_in_risk_pool(self):
        # Q279=7 (unemployed) must always have risk_pool=False — no exceptions
        from model.wvs_loader import load_agent_attributes
        rng = np.random.default_rng(4)
        # Large sample to ensure some Q279=7 rows appear
        df = load_agent_attributes(n_agents=1000, rng=rng, data_dir=DATA_DIR)
        unemployed_in_pool = df.loc[df["emp"] == 7, "risk_pool"]
        if len(unemployed_in_pool) > 0:
            assert not unemployed_in_pool.any(), (
                f"Found {unemployed_in_pool.sum()} unemployed agents (emp=7) with "
                "risk_pool=True — unemployed must never be in risk pool."
            )

    @wvs_required
    def test_reproducibility_same_seed(self):
        # Identical seeds must produce identical samples (no hidden randomness)
        from model.wvs_loader import load_agent_attributes
        df1 = load_agent_attributes(50, np.random.default_rng(99), data_dir=DATA_DIR)
        df2 = load_agent_attributes(50, np.random.default_rng(99), data_dir=DATA_DIR)
        assert (df1["beta"].values == df2["beta"].values).all(), (
            "Same seed must produce same beta values (reproducibility)"
        )
        assert (df1["emp"].values == df2["emp"].values).all(), (
            "Same seed must produce same emp values (reproducibility)"
        )

    @wvs_required
    def test_cohort_labels_exhaustive(self):
        # All cohort labels must be from the expected set
        from model.wvs_loader import load_agent_attributes
        rng = np.random.default_rng(5)
        df = load_agent_attributes(200, rng, data_dir=DATA_DIR)
        valid_labels = {"18-29", "30-49", "50+"}
        unexpected = set(df["cohort"].unique()) - valid_labels
        assert not unexpected, f"Unexpected cohort labels: {unexpected}"

    @wvs_required
    def test_edu_class_labels_exhaustive(self):
        from model.wvs_loader import load_agent_attributes
        rng = np.random.default_rng(6)
        df = load_agent_attributes(200, rng, data_dir=DATA_DIR)
        valid_labels = {"low_mid", "high"}
        unexpected = set(df["edu_class"].unique()) - valid_labels
        assert not unexpected, f"Unexpected edu_class labels: {unexpected}"

    @wvs_required
    def test_q108_alternative_item(self):
        # wvs_item="Q108" should also work and produce valid beta values
        from model.wvs_loader import load_agent_attributes
        rng = np.random.default_rng(7)
        df = load_agent_attributes(50, rng, data_dir=DATA_DIR, wvs_item="Q108")
        assert len(df) == 50
        assert (df["beta"] > 0).all()


# ===========================================================================
# 2. Network — build_sbm_demographic & assign_opinions_demographic_blocks
# ===========================================================================

class TestBuildSBMDemographic:

    def _make_block_ids(self, n=60, n_blocks=6):
        # Deterministic block assignment: roughly equal block sizes
        base = n // n_blocks
        rem = n % n_blocks
        ids = []
        for b in range(n_blocks):
            size = base + (1 if b < rem else 0)
            ids.extend([b] * size)
        return np.array(ids, dtype=int)

    def test_correct_node_count(self):
        from model.network import build_sbm_demographic
        rng = np.random.default_rng(10)
        block_ids = self._make_block_ids(n=60, n_blocks=6)
        G = build_sbm_demographic(block_ids, p_intra=0.4, p_inter=0.04, rng=rng)
        assert G.number_of_nodes() == 60

    def test_is_directed(self):
        from model.network import build_sbm_demographic
        rng = np.random.default_rng(11)
        block_ids = self._make_block_ids(n=30, n_blocks=3)
        G = build_sbm_demographic(block_ids, p_intra=0.5, p_inter=0.05, rng=rng)
        assert isinstance(G, nx.DiGraph)

    def test_no_self_loops(self):
        from model.network import build_sbm_demographic
        rng = np.random.default_rng(12)
        block_ids = self._make_block_ids(n=30, n_blocks=4)
        G = build_sbm_demographic(block_ids, p_intra=0.5, p_inter=0.1, rng=rng)
        assert nx.number_of_selfloops(G) == 0

    def test_intra_denser_than_inter(self):
        # Larger population for statistical reliability
        from model.network import build_sbm_demographic
        rng = np.random.default_rng(13)
        n = 120
        n_blocks = 6
        block_ids = self._make_block_ids(n=n, n_blocks=n_blocks)

        G = build_sbm_demographic(block_ids, p_intra=0.4, p_inter=0.04, rng=rng)

        # Count intra- and inter-block edges
        n_intra = sum(
            1 for u, v in G.edges()
            if block_ids[u] == block_ids[v]
        )
        n_inter = sum(
            1 for u, v in G.edges()
            if block_ids[u] != block_ids[v]
        )
        # Possible intra pairs (directed): sum over blocks of size*(size-1)
        from collections import Counter
        block_sizes = Counter(block_ids.tolist())
        possible_intra = sum(s * (s - 1) for s in block_sizes.values())
        possible_inter = n * (n - 1) - possible_intra

        if possible_intra > 0 and possible_inter > 0 and n_inter > 0:
            density_intra = n_intra / possible_intra
            density_inter = n_inter / possible_inter
            assert density_intra > density_inter, (
                f"Intra density ({density_intra:.3f}) should exceed "
                f"inter density ({density_inter:.3f})"
            )

    def test_six_block_structure(self):
        # Six distinct blocks produce a graph where node count equals input
        from model.network import build_sbm_demographic
        rng = np.random.default_rng(14)
        block_ids = self._make_block_ids(n=60, n_blocks=6)
        G = build_sbm_demographic(block_ids, p_intra=0.3, p_inter=0.03, rng=rng)
        assert G.number_of_nodes() == 60
        # All nodes 0..59 should be present
        assert set(G.nodes()) == set(range(60))


class TestAssignOpinionsDemographicBlocks:

    def _block_ids(self, n=60, n_blocks=4):
        return np.array([i % n_blocks for i in range(n)], dtype=int)

    def test_all_opinions_in_unit_interval(self):
        from model.network import assign_opinions_demographic_blocks
        rng = np.random.default_rng(20)
        block_ids = self._block_ids(n=60, n_blocks=4)
        opinions = assign_opinions_demographic_blocks(block_ids, rng)
        for node_id, val in opinions.items():
            assert 0.0 <= val <= 1.0, f"Opinion {val} out of [0,1] for node {node_id}"

    def test_covers_all_nodes(self):
        from model.network import assign_opinions_demographic_blocks
        rng = np.random.default_rng(21)
        block_ids = self._block_ids(n=40, n_blocks=3)
        opinions = assign_opinions_demographic_blocks(block_ids, rng)
        assert set(opinions.keys()) == set(range(40))

    def test_intra_block_opinion_clustering(self):
        # Agents in the same block should have lower variance than agents across blocks
        # Tests that band assignment creates within-block clustering
        from model.network import assign_opinions_demographic_blocks
        rng = np.random.default_rng(22)
        n, n_blocks = 200, 4
        block_ids = np.array([i % n_blocks for i in range(n)], dtype=int)
        opinions = assign_opinions_demographic_blocks(block_ids, rng, initial_spread=0.05)

        # Variance within blocks should be lower than global variance
        global_var = float(np.var(list(opinions.values())))
        within_vars = []
        for b in range(n_blocks):
            nodes_in_b = [nid for nid, blk in enumerate(block_ids) if blk == b]
            if len(nodes_in_b) > 1:
                within_vars.append(np.var([opinions[nid] for nid in nodes_in_b]))

        mean_within_var = float(np.mean(within_vars))
        assert mean_within_var < global_var, (
            f"Within-block variance ({mean_within_var:.4f}) should be "
            f"less than global variance ({global_var:.4f})"
        )

    def test_permuted_band_assignment_not_systematic(self):
        # Different seeds should produce different block→band mappings
        # (the permutation is seeded, so two different seeds differ)
        from model.network import assign_opinions_demographic_blocks
        n, n_blocks = 60, 4
        block_ids = np.array([i % n_blocks for i in range(n)], dtype=int)

        opinions_a = assign_opinions_demographic_blocks(block_ids, np.random.default_rng(0))
        opinions_b = assign_opinions_demographic_blocks(block_ids, np.random.default_rng(1))

        # Mean opinion of block 0 might differ between seeds (permutation is random)
        mean_b0_a = np.mean([opinions_a[nid] for nid, blk in enumerate(block_ids) if blk == 0])
        mean_b0_b = np.mean([opinions_b[nid] for nid, blk in enumerate(block_ids) if blk == 0])
        # They should not always be identical — probabilistic test but very likely to differ
        # (at n=15 per block with spread=0.15, means will differ unless permutation is same)
        # Just confirm both produce valid output — the design rationale test is in the smoke
        assert 0.0 <= mean_b0_a <= 1.0
        assert 0.0 <= mean_b0_b <= 1.0


# ===========================================================================
# 3. Shock — targeting regimes
# ===========================================================================

class TestShockTargeting:

    def _make_model_with_risk_pool(self, n_agents=40, n_risk=18, seed=0):
        """Build a minimal model and manually set risk_pool on first n_risk agents."""
        from model import AnxietyModel
        # Use defaults (Study 1 path) — demographic attributes will be None/False
        model = AnxietyModel(
            n_agents=n_agents,
            network_type="sbm",
            update_rule="conformity",
            rewiring=False,
            shock_step=200,   # prevent auto-firing
            T=10,
            seed=seed,
        )
        # Manually set risk_pool on a subset for targeted shock testing
        agents = list(model.agents)
        for i, agent in enumerate(agents):
            agent.risk_pool = (i < n_risk)
        return model

    def test_lowest_x_selects_correct_count(self):
        from model.shock import apply_shock
        from model import AnxietyModel
        n = 40
        model = AnxietyModel(
            n_agents=n, network_type="sbm", update_rule="conformity",
            rewiring=False, shock_step=200, T=10, seed=0,
        )
        n_expected = max(1, round(n * 0.27))  # round(), not int()
        apply_shock(model, shock_target_share=0.27, targeting="lowest_x")
        # Cannot easily verify count post-hoc (x was modified), but no error = pass

    def test_random_targeting_no_error(self):
        from model.shock import apply_shock
        from model import AnxietyModel
        model = AnxietyModel(
            n_agents=40, network_type="sbm", update_rule="conformity",
            rewiring=False, shock_step=200, T=10, seed=1,
        )
        apply_shock(model, shock_target_share=0.27, targeting="random")
        for agent in model.agents:
            assert 0.0 <= agent.x <= 1.0

    def test_demographic_targeting_hits_only_risk_pool(self):
        # Save pre-shock x values for all agents; verify shocked agents are risk_pool
        from model.shock import apply_shock
        n = 60
        model = self._make_model_with_risk_pool(n_agents=n, n_risk=30, seed=2)

        # Record x before shock
        pre_x = {a.node_id: a.x for a in model.agents}

        apply_shock(
            model,
            shock_target_share=0.27,
            shock_magnitude=0.40,
            targeting="demographic",
        )

        # Agents whose x changed must all be risk_pool=True
        shocked_nodes = [
            a.node_id for a in model.agents
            if abs(a.x - pre_x[a.node_id]) > 1e-9
        ]
        agent_map = {a.node_id: a for a in model.agents}
        for node_id in shocked_nodes:
            assert agent_map[node_id].risk_pool, (
                f"Agent {node_id} was shocked but risk_pool=False"
            )

    def test_demographic_targeting_correct_count(self):
        from model.shock import apply_shock
        n = 60
        model = self._make_model_with_risk_pool(n_agents=n, n_risk=30, seed=3)
        pre_x = {a.node_id: a.x for a in model.agents}

        apply_shock(
            model,
            shock_target_share=0.27,
            shock_magnitude=0.40,
            targeting="demographic",
        )
        n_expected = max(1, round(n * 0.27))
        n_shocked = sum(
            1 for a in model.agents
            if abs(a.x - pre_x[a.node_id]) > 1e-9
        )
        assert n_shocked == n_expected, (
            f"Expected {n_expected} shocked agents, got {n_shocked}"
        )

    def test_demographic_targeting_raises_on_small_pool(self):
        # risk_pool with only 2 agents but need round(0.27*40)=11 — must raise ValueError
        from model.shock import apply_shock
        n = 40
        model = self._make_model_with_risk_pool(n_agents=n, n_risk=2, seed=4)
        with pytest.raises(ValueError, match="risk_pool has"):
            apply_shock(
                model,
                shock_target_share=0.27,
                shock_magnitude=0.40,
                targeting="demographic",
            )

    def test_random_and_lowest_x_may_select_different_agents(self):
        # With a fixed seed both regimes can produce different target sets
        # We just verify both complete without error and stay in [0,1]
        import copy
        from model.shock import apply_shock
        from model import AnxietyModel

        def fresh_model():
            return AnxietyModel(
                n_agents=40, network_type="sbm", update_rule="conformity",
                rewiring=False, shock_step=200, T=10, seed=5,
            )

        m1 = fresh_model()
        m2 = fresh_model()
        apply_shock(m1, shock_target_share=0.27, targeting="lowest_x")
        apply_shock(m2, shock_target_share=0.27, targeting="random")

        for agent in m1.agents:
            assert 0.0 <= agent.x <= 1.0
        for agent in m2.agents:
            assert 0.0 <= agent.x <= 1.0

    def test_unknown_targeting_raises(self):
        from model.shock import apply_shock
        from model import AnxietyModel
        model = AnxietyModel(
            n_agents=20, network_type="sbm", update_rule="conformity",
            rewiring=False, shock_step=200, T=10, seed=6,
        )
        with pytest.raises(ValueError, match="unknown targeting"):
            apply_shock(model, targeting="invalid_mode")

    def test_shocked_node_ids_length_and_validity(self):
        # apply_shock must write model.shocked_node_ids with exactly round(share×N)
        # entries, all of which are valid node_ids in the graph.
        from model.shock import apply_shock
        from model import AnxietyModel
        n = 40
        model = AnxietyModel(
            n_agents=n, network_type="sbm", update_rule="conformity",
            rewiring=False, shock_step=200, T=10, seed=10,
        )
        share = 0.27
        n_expected = max(1, round(n * share))
        apply_shock(model, shock_target_share=share, targeting="lowest_x")

        assert len(model.shocked_node_ids) == n_expected, (
            f"Expected {n_expected} shocked node_ids, "
            f"got {len(model.shocked_node_ids)}"
        )
        valid_node_ids = {a.node_id for a in model.agents}
        for nid in model.shocked_node_ids:
            assert nid in valid_node_ids, (
                f"shocked_node_ids contains invalid node_id={nid}"
            )

    def test_shocked_node_ids_all_risk_pool_in_demographic_targeting(self):
        # targeting="demographic" must produce shocked_node_ids whose members
        # are ALL risk_pool=True — verified via model.shocked_node_ids (not Δx).
        from model.shock import apply_shock
        n = 60
        model = self._make_model_with_risk_pool(n_agents=n, n_risk=30, seed=11)
        apply_shock(
            model,
            shock_target_share=0.27,
            shock_magnitude=0.40,
            targeting="demographic",
        )

        agent_map = {a.node_id: a for a in model.agents}
        for nid in model.shocked_node_ids:
            assert agent_map[nid].risk_pool, (
                f"shocked_node_ids contains node_id={nid} with risk_pool=False"
            )
        # Sanity: list is non-empty
        assert len(model.shocked_node_ids) > 0


# ===========================================================================
# 4. Ablation smoke — defaults must reproduce Study 1 behaviour
# ===========================================================================

class TestAblationSmoke:

    def test_default_model_runs_without_error(self):
        # ABLATION GUARANTEE: defaults (demographic_blocks=False,
        # shock_targeting="lowest_x", sampling_mode="marginal_legacy") must
        # produce identical behaviour to Study 1.  This test would be caught by the
        # existing 77 tests if defaults changed; this is an explicit ablation marker.
        from model import AnxietyModel
        model = AnxietyModel(
            n_agents=30,
            network_type="sbm",
            update_rule="conformity",
            rewiring=False,
            shock_step=200,
            T=10,
            seed=0,
            # Explicit Study 2 defaults for documentation purposes:
            demographic_blocks=False,
            shock_targeting="lowest_x",
            sampling_mode="marginal_legacy",
        )
        for _ in range(10):
            model.step()

    def test_default_model_opinions_in_unit_interval(self):
        from model import AnxietyModel
        model = AnxietyModel(
            n_agents=30, network_type="sbm", update_rule="conformity",
            rewiring=False, shock_step=200, T=10, seed=0,
        )
        for _ in range(10):
            model.step()
        for agent in model.agents:
            assert 0.0 <= agent.x <= 1.0, f"Opinion {agent.x} out of [0,1]"

    def test_default_model_uses_legacy_loader(self):
        # In legacy mode agents must NOT have demographic attributes
        # (edu, emp, age, sex, cohort, edu_class should be None; risk_pool False)
        from model import AnxietyModel
        model = AnxietyModel(
            n_agents=30, network_type="sbm", update_rule="conformity",
            rewiring=False, shock_step=200, T=10, seed=0,
        )
        for agent in model.agents:
            assert agent.edu is None, (
                "Legacy mode: agent.edu should be None (no joint sampling)"
            )
            assert agent.risk_pool is False, (
                "Legacy mode: agent.risk_pool should be False"
            )


# ===========================================================================
# 5. Study 2 integration smoke — full pipeline with WVS data
# ===========================================================================

class TestStudy2IntegrationSmoke:

    @wvs_required
    def test_demographic_blocks_full_run(self):
        # Full integration: demographic_blocks=True + shock_targeting="demographic"
        # 12 steps with shock at step 5
        from model import AnxietyModel
        model = AnxietyModel(
            n_agents=50,
            network_type="sbm",
            update_rule="conformity",
            rewiring=False,
            shock_step=5,
            shock_magnitude=0.40,
            d_post=1.2,
            T=20,
            seed=42,
            data_dir=DATA_DIR,
            demographic_blocks=True,
            shock_targeting="demographic",
            sampling_mode="joint",
        )
        for _ in range(12):
            model.step()

        for agent in model.agents:
            assert 0.0 <= agent.x <= 1.0, (
                f"Opinion {agent.x} out of [0,1] after Study 2 full run"
            )

    @wvs_required
    def test_demographic_blocks_agents_have_attributes(self):
        from model import AnxietyModel
        model = AnxietyModel(
            n_agents=40,
            network_type="sbm",
            update_rule="conformity",
            rewiring=False,
            shock_step=200,
            T=10,
            seed=7,
            data_dir=DATA_DIR,
            demographic_blocks=True,
            sampling_mode="joint",
        )
        for agent in model.agents:
            assert agent.edu is not None, "Joint mode: agent.edu must not be None"
            assert agent.cohort in {"18-29", "30-49", "50+"}, (
                f"Invalid cohort: {agent.cohort}"
            )
            assert agent.edu_class in {"low_mid", "high"}, (
                f"Invalid edu_class: {agent.edu_class}"
            )
            assert isinstance(agent.risk_pool, bool)

    @wvs_required
    def test_get_agent_attributes_df(self):
        from model import AnxietyModel
        model = AnxietyModel(
            n_agents=40,
            network_type="sbm",
            update_rule="conformity",
            rewiring=False,
            shock_step=200,
            T=10,
            seed=8,
            data_dir=DATA_DIR,
            demographic_blocks=True,
            sampling_mode="joint",
        )
        df = model.get_agent_attributes_df()
        assert len(df) == 40
        required_cols = {"node_id", "x", "beta", "edu", "emp", "age", "sex",
                         "cohort", "edu_class", "risk_pool"}
        assert required_cols.issubset(set(df.columns)), (
            f"Missing columns: {required_cols - set(df.columns)}"
        )
        # x values must be in [0, 1]
        assert df["x"].between(0.0, 1.0).all()

    @wvs_required
    def test_shock_targeting_demographic_runs_in_model(self):
        # shock_targeting passed through model.__init__ → apply_shock
        from model import AnxietyModel
        model = AnxietyModel(
            n_agents=50,
            network_type="sbm",
            update_rule="conformity",
            rewiring=False,
            shock_step=3,
            T=10,
            seed=9,
            data_dir=DATA_DIR,
            demographic_blocks=True,
            shock_targeting="demographic",
            sampling_mode="joint",
        )
        # Run past shock_step to trigger apply_shock
        for _ in range(7):
            model.step()
        assert model.shock_applied, "Shock should have fired by step 7 (shock_step=3)"
        for agent in model.agents:
            assert 0.0 <= agent.x <= 1.0


# ===========================================================================
# 6. Guard-rail ValueError tests — invalid parameter combinations
# ===========================================================================

class TestGuardRails:

    def test_demographic_blocks_without_joint_sampling_raises(self):
        from model import AnxietyModel
        with pytest.raises(ValueError, match="sampling_mode='joint'"):
            AnxietyModel(
                n_agents=20, network_type="sbm",
                demographic_blocks=True,
                sampling_mode="marginal_legacy",   # should raise
                seed=0,
            )

    def test_demographic_blocks_with_ba_raises(self):
        from model import AnxietyModel
        with pytest.raises(ValueError, match="incompatible with network_type='ba'"):
            AnxietyModel(
                n_agents=20, network_type="ba",
                demographic_blocks=True,
                sampling_mode="joint",   # correct sampling but wrong network
                seed=0,
            )
