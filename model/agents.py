# AnxietyAgent — Mesa 3.x compatible agent for the AI Job Anxiety ABM.
# State variable: x_i ∈ [0,1]  (0 = no anxiety, 1 = maximum AI job anxiety)
# Personal belief anchor: β_i, fixed for the agent's lifetime (WVS 2017 trust proxy).
# Mesa 3.x uses model.agents (AgentSet) and model.rng; the old mesa.time scheduler
# is removed — we never import mesa.time here.

from __future__ import annotations

import logging

import mesa
import numpy as np

from .conformity import conformity_update, degroot_update

logger = logging.getLogger(__name__)


class AnxietyAgent(mesa.Agent):
    """
    Agent holding an AI job anxiety opinion x_i and a personal-belief weight β_i.

    β_i represents institutionaltrust / meritocracy belief derived from WVS 2017.
    Low institutional trust  → low β  → agent defers more to social information.
    High institutional trust → high β → agent anchors on personal belief.
    β_i is FIXED throughout the simulation (WVS cross-sectional, not dynamic).

    update_rule: "conformity"  — Denton 2026 k-dispersal based selection
                 "degroot"     — one-stage French-DeGroot weighted average (null model)
    """

    def __init__(
        self,
        model: mesa.Model,
        node_id: int,
        x_init: float,
        beta: float,
        update_rule: str = "conformity",
        n_sample: int = 3,
        d: float = 0.8,
        sigma: float = 0.08,
        k: int = 2,
        belief_integration: str = "paper",
        # Study 2 demographic attributes — all None/False in legacy (Study 1) mode
        edu: int | None = None,
        emp: int | None = None,
        age: int | None = None,
        sex: int | None = None,
        cohort: str | None = None,
        edu_class: str | None = None,
        risk_pool: bool = False,
    ) -> None:
        super().__init__(model)
        # node_id is the networkx graph node (0..N-1); unique_id is Mesa-assigned (1..N).
        # We always use node_id for graph lookups — never unique_id.
        self.node_id: int = node_id
        # Core state variable
        self.x: float = float(np.clip(x_init, 0.0, 1.0))
        # Personal belief anchor — immutable after initialisation
        self.beta: float = float(max(0.0, beta))
        # Update rule determines which social learning mechanism is used
        self.update_rule: str = update_rule
        # Social sampling budget (Denton paper: n=3)
        self.n_sample: int = n_sample
        # Conformity intensity
        self.d: float = d
        # Noise level
        self.sigma: float = sigma
        # Dispersal parameter
        self.k: int = k
        # "paper" = literal Sec 1.3.2; "two-level" = sensitivity-only variant
        self.belief_integration: str = belief_integration
        # Demographic attributes (Study 2 — None/False when demographic_blocks=False)
        self.edu: int | None = edu
        self.emp: int | None = emp
        self.age: int | None = age
        self.sex: int | None = sex
        self.cohort: str | None = cohort
        self.edu_class: str | None = edu_class
        self.risk_pool: bool = bool(risk_pool)

    # ------------------------------------------------------------------
    # Mesa 3.x step hook
    # ------------------------------------------------------------------

    def step(self) -> None:
        """
        Sample n neighbors from the network, apply the chosen update rule.

        Network topology lives on the model; we ask the model for a sample
        of neighbors to avoid duplicating graph state inside the agent.
        """
        # Use node_id (graph-aligned, 0..N-1) not unique_id (Mesa-assigned, 1..N)
        neighbors_x = self.model.get_neighbor_opinions(self.node_id, self.n_sample)

        rng: np.random.Generator = self.model.numpy_rng

        if self.update_rule == "conformity":
            x_new = conformity_update(
                x_personal=self.x,
                x_neighbors=neighbors_x,
                beta=self.beta,
                d=self.d,
                sigma=self.sigma,
                k=self.k,
                rng=rng,
                belief_integration=self.belief_integration,
            )
        elif self.update_rule == "degroot":
            x_new = degroot_update(
                x_personal=self.x,
                x_neighbors=neighbors_x,
                beta=self.beta,
                sigma=self.sigma,
                rng=rng,
            )
        else:
            raise ValueError(f"Unknown update_rule='{self.update_rule}'")

        self.x = float(np.clip(x_new, 0.0, 1.0))
