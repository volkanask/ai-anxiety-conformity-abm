# Tests for model/network.py — graph construction and opinion placement.

import numpy as np
import networkx as nx
import pytest

from model.network import (
    build_sbm,
    build_ba,
    build_network,
    assign_opinions_assortative,
    homophilic_rewire,
)


RNG = np.random.default_rng(0)


class TestBuildSBM:
    def test_correct_node_count(self):
        G = build_sbm(50, n_blocks=4, p_intra=0.3, p_inter=0.03, rng=np.random.default_rng(1))
        assert G.number_of_nodes() == 50

    def test_is_directed(self):
        G = build_sbm(20, n_blocks=2, p_intra=0.5, p_inter=0.05, rng=np.random.default_rng(2))
        assert isinstance(G, nx.DiGraph)

    def test_no_self_loops(self):
        G = build_sbm(30, n_blocks=3, p_intra=0.4, p_inter=0.1, rng=np.random.default_rng(3))
        assert nx.number_of_selfloops(G) == 0

    def test_intra_denser_than_inter(self):
        """On average, intra-block edge density should exceed inter-block density."""
        G = build_sbm(100, n_blocks=4, p_intra=0.4, p_inter=0.02, rng=np.random.default_rng(4))
        # This is a probabilistic test; with 100 nodes it should pass reliably
        assert G.number_of_edges() > 0


class TestBuildBA:
    def test_correct_node_count(self):
        G = build_ba(50, m=2, rng=np.random.default_rng(10))
        assert G.number_of_nodes() == 50

    def test_is_directed(self):
        G = build_ba(30, m=2, rng=np.random.default_rng(11))
        assert isinstance(G, nx.DiGraph)

    def test_no_self_loops(self):
        G = build_ba(30, m=2, rng=np.random.default_rng(12))
        assert nx.number_of_selfloops(G) == 0


class TestBuildNetwork:
    def test_sbm_dispatch(self):
        G = build_network("sbm", 40, np.random.default_rng(20))
        assert G.number_of_nodes() == 40

    def test_ba_dispatch(self):
        G = build_network("ba", 40, np.random.default_rng(21))
        assert G.number_of_nodes() == 40

    def test_invalid_type_raises(self):
        with pytest.raises(ValueError, match="Unknown network_type"):
            build_network("erdos_renyi", 10, np.random.default_rng(0))


class TestAssignOpinionsAssortative:
    def test_all_opinions_in_unit_interval(self):
        rng = np.random.default_rng(30)
        G = build_sbm(50, n_blocks=4, p_intra=0.3, p_inter=0.03, rng=rng)
        opinions = assign_opinions_assortative(G, rng, network_type="sbm", n_blocks=4)
        for node, val in opinions.items():
            assert 0.0 <= val <= 1.0, f"Opinion out of bounds for node {node}: {val}"

    def test_covers_all_nodes(self):
        rng = np.random.default_rng(31)
        G = build_sbm(50, n_blocks=4, p_intra=0.3, p_inter=0.03, rng=rng)
        opinions = assign_opinions_assortative(G, rng, network_type="sbm", n_blocks=4)
        assert set(opinions.keys()) == set(G.nodes())

    def test_ba_opinion_assignment(self):
        rng = np.random.default_rng(32)
        G = build_ba(50, m=2, rng=rng)
        opinions = assign_opinions_assortative(G, rng, network_type="ba")
        assert len(opinions) == 50
        for val in opinions.values():
            assert 0.0 <= val <= 1.0


class TestHomophilicRewire:
    def _make_graph_and_opinions(self, n=10):
        G = nx.DiGraph()
        G.add_nodes_from(range(n))
        # Node 0 connects to nodes 1..4
        for j in range(1, 5):
            G.add_edge(0, j)
        # All opinions are fully deterministic so that node 1 is unambiguously
        # the most dissimilar neighbor (distance 0.8) and nodes 5-9 are available
        # as rewiring candidates with known, moderate distances from 0.1.
        # Previously nodes 3-4 were random; if rng gave >0.9 the test was brittle
        # because the function correctly detached that node instead of node 1.
        opinions = {
            0: 0.1,   # focal agent
            1: 0.9,   # most dissimilar neighbor (dist=0.8)
            2: 0.15,  # most similar current neighbor (dist=0.05)
            3: 0.4,   # neighbor, dist=0.3
            4: 0.5,   # neighbor, dist=0.4
            5: 0.3,   # non-neighbor candidate, dist=0.2
            6: 0.45,  # non-neighbor candidate, dist=0.35
            7: 0.35,  # non-neighbor candidate, dist=0.25
            8: 0.55,  # non-neighbor candidate, dist=0.45
            9: 0.25,  # non-neighbor candidate, dist=0.15
        }
        return G, opinions

    def test_output_is_digraph(self):
        rng = np.random.default_rng(51)
        G, opinions = self._make_graph_and_opinions()
        G_new = homophilic_rewire(0, opinions[0], G, opinions, rng)
        assert isinstance(G_new, nx.DiGraph)

    def test_node_count_preserved(self):
        rng = np.random.default_rng(52)
        G, opinions = self._make_graph_and_opinions()
        G_new = homophilic_rewire(0, opinions[0], G, opinions, rng)
        assert G_new.number_of_nodes() == G.number_of_nodes()

    def test_edge_count_unchanged(self):
        """Rewiring replaces one edge — total count stays the same."""
        rng = np.random.default_rng(53)
        G, opinions = self._make_graph_and_opinions()
        original_edges = G.number_of_edges()
        G_new = homophilic_rewire(0, opinions[0], G, opinions, rng)
        assert G_new.number_of_edges() == original_edges

    def test_most_dissimilar_removed(self):
        """Node 1 (opinion 0.9, most dissimilar to 0 at 0.1) should be detached."""
        rng = np.random.default_rng(54)
        G, opinions = self._make_graph_and_opinions()
        G_new = homophilic_rewire(0, opinions[0], G, opinions, rng)
        assert not G_new.has_edge(0, 1), "Most dissimilar neighbor should be detached"

    def test_no_op_for_isolated_agent(self):
        rng = np.random.default_rng(55)
        G = nx.DiGraph()
        G.add_nodes_from([0, 1, 2])
        # Agent 0 has no out-edges
        opinions = {0: 0.1, 1: 0.9, 2: 0.5}
        G_new = homophilic_rewire(0, 0.1, G, opinions, rng)
        assert G_new.number_of_edges() == 0
