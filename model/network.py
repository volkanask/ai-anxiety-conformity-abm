# Network construction: Stochastic Block Model (SBM) and Barabási-Albert (BA).
# Erdős-Rényi is PROHIBITED per project architecture (CLAUDE.md).
# Assortative opinion placement: agents with similar x_i are placed in the
# same block/hub so that initial opinions cluster by community — not iid uniform.
# Adaptive homophilic rewiring: detach from most-dissimilar neighbor,
# attach to most-similar candidate (no accuracy/ground-truth concept used).

from __future__ import annotations

import logging
from typing import Literal

import networkx as nx
import numpy as np

logger = logging.getLogger(__name__)

NetworkType = Literal["sbm", "ba"]


# ---------------------------------------------------------------------------
# SBM construction
# ---------------------------------------------------------------------------

def build_sbm(
    n_agents: int,
    n_blocks: int,
    p_intra: float,
    p_inter: float,
    rng: np.random.Generator,
) -> nx.DiGraph:
    """
    Build a directed Stochastic Block Model with `n_blocks` communities.

    Why SBM over ER: Homophilic echo-chamber dynamics require pre-existing
    community structure; ER lacks that structural scaffolding.

    Sizes are as equal as possible; remainder agents go to the first block.
    Directed edges allow asymmetric influence (A observes B but not vice versa).
    """
    base_size, rem = divmod(n_agents, n_blocks)
    sizes = [base_size + (1 if i < rem else 0) for i in range(n_blocks)]

    # Build adjacency via block membership
    G = nx.DiGraph()
    G.add_nodes_from(range(n_agents))

    boundaries = np.cumsum([0] + sizes)
    for src in range(n_agents):
        for dst in range(n_agents):
            if src == dst:
                continue
            # Determine block membership
            src_block = next(b for b in range(n_blocks) if boundaries[b] <= src < boundaries[b + 1])
            dst_block = next(b for b in range(n_blocks) if boundaries[b] <= dst < boundaries[b + 1])
            p = p_intra if src_block == dst_block else p_inter
            if rng.random() < p:
                G.add_edge(src, dst)

    logger.info(
        "SBM built",
        extra={"n_nodes": G.number_of_nodes(), "n_edges": G.number_of_edges(), "n_blocks": n_blocks}
    )
    return G


# ---------------------------------------------------------------------------
# BA construction
# ---------------------------------------------------------------------------

def build_ba(
    n_agents: int,
    m: int,
    rng: np.random.Generator,
) -> nx.DiGraph:
    """
    Build a directed Barabási-Albert preferential-attachment graph.

    Why BA: Türkiye's social media landscape shows power-law degree distribution
    (hubs = key influencers); BA captures this structural feature.

    networkx's barabasi_albert_graph returns undirected; we convert to directed
    by treating each undirected edge as a symmetric pair of directed edges.
    """
    seed = int(rng.integers(0, 2**31))
    G_undirected = nx.barabasi_albert_graph(n_agents, m, seed=seed)
    G = nx.DiGraph(G_undirected)  # bidirectional from undirected

    logger.info(
        "BA built",
        extra={"n_nodes": G.number_of_nodes(), "n_edges": G.number_of_edges(), "m": m}
    )
    return G


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_network(
    network_type: NetworkType,
    n_agents: int,
    rng: np.random.Generator,
    *,
    # SBM params
    n_blocks: int = 4,
    p_intra: float = 0.3,
    p_inter: float = 0.03,
    # BA params
    ba_m: int = 2,
) -> nx.DiGraph:
    """Dispatch to SBM or BA builder based on `network_type`."""
    if network_type == "sbm":
        return build_sbm(n_agents, n_blocks, p_intra, p_inter, rng)
    elif network_type == "ba":
        return build_ba(n_agents, ba_m, rng)
    else:
        raise ValueError(f"Unknown network_type='{network_type}'. Choose 'sbm' or 'ba'.")


# ---------------------------------------------------------------------------
# Assortative opinion placement
# ---------------------------------------------------------------------------

def assign_opinions_assortative(
    G: nx.DiGraph,
    rng: np.random.Generator,
    *,
    network_type: NetworkType = "sbm",
    n_blocks: int = 4,
    initial_spread: float = 0.15,
) -> dict[int, float]:
    """
    Place initial opinions so that structurally similar agents start with similar x_i.

    Why NOT iid: The architecture mandates that "initial opinions are placed
    assortatively (similar x_i's become neighbors)."  We do this by:
      - SBM: infer blocks from community structure (Louvain on undirected projection),
             then assign each block a different mean opinion uniformly spaced in [0,1].
      - BA: rank nodes by degree and use degree-rank quintile as a proxy for
            opinion band (high-degree hubs anchor different opinion clusters).

    Each agent's opinion = block_mean + Gaussian noise (σ=initial_spread, clipped [0,1]).

    Returns:
        dict mapping node id → initial opinion x_i ∈ [0, 1]
    """
    nodes = sorted(G.nodes())
    n = len(nodes)

    if network_type == "sbm":
        # Detect communities from the undirected projection
        G_und = G.to_undirected()
        try:
            # Use greedy modularity as fallback (always available in networkx)
            communities = list(nx.community.greedy_modularity_communities(G_und))
        except Exception:
            communities = [set(nodes)]

        n_comm = len(communities)
        block_means = np.linspace(0.1, 0.9, n_comm)

        opinions: dict[int, float] = {}
        for comm_idx, community in enumerate(communities):
            mu = block_means[comm_idx]
            for node in community:
                val = rng.normal(mu, initial_spread)
                opinions[node] = float(np.clip(val, 0.0, 1.0))

    elif network_type == "ba":
        # Degree-rank → opinion quintile
        degrees = dict(G.degree())  # total degree
        sorted_nodes = sorted(nodes, key=lambda nd: degrees[nd])
        quintile_size = max(1, n // n_blocks)
        block_means = np.linspace(0.1, 0.9, n_blocks)

        opinions = {}
        for rank, node in enumerate(sorted_nodes):
            quintile = min(rank // quintile_size, n_blocks - 1)
            mu = block_means[quintile]
            val = rng.normal(mu, initial_spread)
            opinions[node] = float(np.clip(val, 0.0, 1.0))
    else:
        # Generic fallback: uniform — should not be hit in normal usage
        opinions = {node: float(rng.uniform(0.0, 1.0)) for node in nodes}

    return opinions


# ---------------------------------------------------------------------------
# Study 2: Demographic SBM (education-class × age-cohort blocks)
# ---------------------------------------------------------------------------

def build_sbm_demographic(
    block_ids: np.ndarray,
    p_intra: float,
    p_inter: float,
    rng: np.random.Generator,
) -> nx.DiGraph:
    """
    Build a directed SBM whose blocks come from agent demographic labels.

    block_ids is an integer array of length n_agents where block_ids[i] is
    agent i's block membership (0-indexed integers).  Blocks can be unequal in
    size — sizes are data-driven, not forced to equal fractions.

    Why a separate function instead of reusing build_sbm: Study 2 blocks are
    defined by the researcher's joint WVS sampling (edu_class × cohort → up to 6
    cells), NOT by equal-partition arithmetic.  Mixing the two would either require
    a complex dispatch or would silently override the demographic membership.
    """
    n_agents = len(block_ids)
    G = nx.DiGraph()
    G.add_nodes_from(range(n_agents))

    unique_blocks = np.unique(block_ids)
    n_blocks = len(unique_blocks)

    for src in range(n_agents):
        for dst in range(n_agents):
            if src == dst:
                continue
            p = p_intra if block_ids[src] == block_ids[dst] else p_inter
            if rng.random() < p:
                G.add_edge(src, dst)

    logger.info(
        "SBM-demographic built",
        extra={
            "n_nodes": G.number_of_nodes(),
            "n_edges": G.number_of_edges(),
            "n_blocks": n_blocks,
        },
    )
    return G


def assign_opinions_demographic_blocks(
    block_ids: np.ndarray,
    rng: np.random.Generator,
    initial_spread: float = 0.15,
) -> dict[int, float]:
    """
    Assign initial opinions so that each demographic block starts in a distinct band.

    Opinion bands are linspaced over [0.1, 0.9] and then mapped to blocks via a
    SEEDED RANDOM PERMUTATION — deliberately breaking any systematic
    edu_class → initial_anxiety link.

    Why randomise the mapping: if "high education" were always assigned the low-anxiety
    band, the demographic shock targeting effect (S2.3) would conflate network position
    with initial opinion, making it impossible to isolate the structural shock mechanism
    (CLAUDE.md S2.2: "fikir bantlarının bloklara eşlenmesi seed'li rastgele permütasyonla
    yapılır — eğitim→başlangıç-kaygısı sistematik olarak bağlanmaz").

    Returns dict mapping node index → opinion ∈ [0, 1].
    """
    unique_blocks = np.unique(block_ids)
    n_blocks = len(unique_blocks)

    # Bands are evenly spaced; permutation breaks systematic block→anxiety link
    bands = np.linspace(0.1, 0.9, n_blocks)
    perm = rng.permutation(n_blocks)
    block_to_band = {blk: float(bands[perm[i]]) for i, blk in enumerate(unique_blocks)}

    opinions: dict[int, float] = {}
    for node_id, blk in enumerate(block_ids):
        mu = block_to_band[blk]
        val = rng.normal(mu, initial_spread)
        opinions[node_id] = float(np.clip(val, 0.0, 1.0))

    return opinions


# ---------------------------------------------------------------------------
# Homophilic rewiring (no accuracy concept — opinion similarity only)
# ---------------------------------------------------------------------------

def homophilic_rewire(
    agent_id: int,
    current_opinion: float,
    G: nx.DiGraph,
    all_opinions: dict[int, float],
    rng: np.random.Generator,
    n_candidates: int = 5,
) -> nx.DiGraph:
    """
    One rewiring event for `agent_id`. Mutates G in place and returns the same object.

      1. Detach from the neighbor with maximum |x_i - x_j|.
      2. Sample `n_candidates` non-neighbors; attach to the one with minimum |x_i - x_j|.

    Why in-place: the previous G.copy() on every event was the dominant cost in
    _do_rewiring (O(V+E) per event, ~20 events/step × N steps).  Benchmarked at
    T=300: ~62s → extrapolates to ~17h for the full 300-run grid.  In-place
    mutation is safe because model.py already replaces self.G with the return value
    and rebuilds _node_to_agent only when changed=True.

    Why homophilic not accuracy-based: In an attitude/anxiety domain there is
    no ground truth (θ).  Echo-chamber formation in Turkey arises from
    homophily — people seek out similarly anxious peers (CLAUDE.md Sec 2).

    Rewiring is a no-op if the agent has no outgoing edges.
    """
    # No G.copy() — mutate the passed graph directly
    neighbors = list(G.successors(agent_id))

    if not neighbors:
        return G

    # Step 1: identify and detach from most-dissimilar neighbor
    dists = {nb: abs(current_opinion - all_opinions.get(nb, 0.5)) for nb in neighbors}
    most_dissimilar = max(dists, key=dists.get)
    G.remove_edge(agent_id, most_dissimilar)

    # Step 2: sample non-neighbor candidates and attach to closest.
    # Exclude: self, current successors (post-removal), AND the just-detached node
    # so we never immediately re-attach to the node we just removed.
    remaining_successors = set(G.successors(agent_id))
    excluded = {agent_id, most_dissimilar} | remaining_successors
    all_nodes = set(G.nodes()) - excluded
    if not all_nodes:
        return G

    candidates = rng.choice(
        list(all_nodes),
        size=min(n_candidates, len(all_nodes)),
        replace=False,
    ).tolist()

    best = min(candidates, key=lambda nd: abs(current_opinion - all_opinions.get(nd, 0.5)))
    G.add_edge(agent_id, best)

    return G
