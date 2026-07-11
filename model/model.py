# AnxietyModel — Mesa 3.x Model orchestrating the full AI Job Anxiety ABM.
# Phases: warm-up (t=0..99), shock (t=100), adaptation (t=101..T).
# Mesa 3.x API: mesa.Model, model.agents (AgentSet), model.agents.shuffle_do().
# mesa.time scheduler module is REMOVED in Mesa 3.x — not imported here.

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import mesa
import networkx as nx
import numpy as np

from .agents import AnxietyAgent
from .metrics import (
    bimodality_coefficient,
    check_convergence,
    delta_F,
    mean_opinion,
    opinion_assortativity,
    polarization_index,
    std_opinion,
)
from .network import (
    assign_opinions_assortative,
    assign_opinions_demographic_blocks,
    build_network,
    build_sbm_demographic,
    homophilic_rewire,
)
from .shock import apply_shock
from .wvs_loader import load_agent_attributes, load_beta_values

logger = logging.getLogger(__name__)

NetworkType = Literal["sbm", "ba"]
UpdateRule = Literal["conformity", "degroot"]


def _make_block_ids(agent_attrs_df: "pd.DataFrame") -> np.ndarray:
    """
    Convert edu_class × cohort labels to integer block IDs (0-indexed).

    The cross product of edu_class ("low_mid" | "high") × cohort
    ("18-29" | "30-49" | "50+") yields up to 6 distinct blocks.
    Block IDs are assigned in sorted order of (edu_class, cohort) so that the
    mapping is deterministic regardless of data order.

    Returns integer array of length n_agents.
    """
    import pandas as pd  # local import to avoid circular at module level

    combo = agent_attrs_df["edu_class"].astype(str) + "|" + agent_attrs_df["cohort"].astype(str)
    unique_combos = sorted(combo.unique())  # deterministic ordering
    combo_to_id = {c: i for i, c in enumerate(unique_combos)}
    return np.array([combo_to_id[c] for c in combo], dtype=int)


class AnxietyModel(mesa.Model):
    """
    AI Job Anxiety ABM for Turkey.

    Parameters
    ----------
    n_agents        : population size
    network_type    : "sbm" | "ba"
    update_rule     : "conformity" | "degroot"
    n_sample        : number of neighbors sampled per step (Denton paper: 3)
    d               : conformity intensity pre-shock (Denton ref: 0.8)
    sigma           : truncated-normal error SD (Denton ref: 0.08)
    k               : dispersal parameter (Denton ref: 2)
    rewiring        : enable homophilic adaptive rewiring
    rewire_prob     : probability that any given agent rewires this step
    shock_step      : time step at which the two-dimensional shock fires
    shock_target_share : OECD 27% — fraction of agents directly shocked
    shock_magnitude : x_i jump for shocked agents
    d_post          : IPSOS 63% calibration — d value after shock
    T               : total simulation steps
    seed            : random seed
    data_dir        : path to data/ folder (for WVS loader)
    sbm_n_blocks    : SBM parameter (used only when demographic_blocks=False)
    sbm_p_intra     : SBM intra-block edge probability
    sbm_p_inter     : SBM inter-block edge probability
    ba_m            : BA attachment parameter
    beta_scale      : WVS trust score multiplier
    belief_integration : "paper" (default, literal Sec 1.3.2) or
                         "two-level" (sensitivity-only variant, not in paper)
    wvs_item           : WVS Q-column prefix for β mapping; "Q110" (default,
                         meritocracy belief) or "Q108" (individual responsibility)
    demographic_blocks : Study 2 flag — build SBM from edu_class×cohort blocks and
                         use joint WVS sampling.  Default False (Study 1 behaviour).
    shock_targeting    : Study 2 factor — "lowest_x" (default, Study 1) | "random"
                         | "demographic" (risk_pool agents only)
    sampling_mode      : "marginal_legacy" (default, Study 1 — independent β sampling)
                         | "joint" (Study 2 — row-level joint demographic sampling)
    cohort_bins        : age thresholds for cohort labels (default (30, 50))
    """

    def __init__(
        self,
        n_agents: int = 200,
        network_type: NetworkType = "sbm",
        update_rule: UpdateRule = "conformity",
        n_sample: int = 3,
        d: float = 0.8,
        sigma: float = 0.08,
        k: int = 2,
        rewiring: bool = True,
        rewire_prob: float = 0.1,
        shock_step: int = 100,
        shock_target_share: float = 0.27,
        shock_magnitude: float = 0.40,
        d_post: float = 1.2,
        T: int = 1000,
        seed: int | None = 42,
        data_dir: str = "data",
        sbm_n_blocks: int = 4,
        sbm_p_intra: float = 0.30,
        sbm_p_inter: float = 0.03,
        ba_m: int = 2,
        beta_scale: float = 5.0,
        belief_integration: str = "paper",
        wvs_item: str = "Q110",
        # Study 2 parameters — all default to Study 1 behaviour (ablation guarantee)
        demographic_blocks: bool = False,
        shock_targeting: str = "lowest_x",
        sampling_mode: str = "marginal_legacy",
        cohort_bins: tuple = (30, 50),
    ) -> None:
        # Mesa 3.5+ deprecates seed= in favour of rng=; pass a fresh Generator.
        super().__init__(rng=np.random.default_rng(seed))

        # Expose Mesa's internal RNG as a named numpy Generator for easy passing
        # Mesa 3.x seeds model.random (Python random) and model._rng (numpy).
        # We create our own Generator keyed to the same seed for determinism.
        self.numpy_rng: np.random.Generator = np.random.default_rng(seed)

        self.n_agents = n_agents
        self.network_type = network_type
        self.update_rule = update_rule
        self.n_sample = n_sample
        self.d = d
        self.sigma = sigma
        self.k = k
        self.rewiring = rewiring
        self.rewire_prob = rewire_prob
        self.shock_step = shock_step
        self.shock_target_share = shock_target_share
        self.shock_magnitude = shock_magnitude
        self.d_post = d_post
        self.T = T
        self.shock_applied = False
        # Filled by apply_shock — node_ids of agents that received Dimension A jump
        self.shocked_node_ids: list[int] = []
        # "paper" = literal Sec 1.3.2; "two-level" = sensitivity-only variant
        self.belief_integration: str = belief_integration
        # Study 2 flags — stored for use in step() and get_agent_attributes_df()
        self.demographic_blocks: bool = demographic_blocks
        self.shock_targeting: str = shock_targeting
        self.sampling_mode: str = sampling_mode

        # Track current phase for logging
        self.phase: str = "warmup"

        # ------------------------------------------------------------------
        # Study 2 guard-rails
        # ------------------------------------------------------------------
        # demographic_blocks=True requires joint sampling — demographics cannot be
        # attached to agents without joint row data from WVS
        if demographic_blocks and sampling_mode != "joint":
            raise ValueError(
                "demographic_blocks=True requires sampling_mode='joint'. "
                f"Got sampling_mode='{sampling_mode}'. "
                "Demographic blocks need joint WVS row sampling to assign "
                "edu_class and cohort to each agent."
            )

        # demographic_blocks=True + BA network is undefined (BA has no block structure)
        if demographic_blocks and network_type == "ba":
            raise ValueError(
                "demographic_blocks=True is incompatible with network_type='ba'. "
                "Demographic SBM requires a block model topology. "
                "Use network_type='sbm' with demographic_blocks=True."
            )

        # ------------------------------------------------------------------
        # WVS data loading — joint (Study 2) or marginal (Study 1 legacy)
        # ------------------------------------------------------------------
        # Joint sampling is triggered by either demographic_blocks=True OR
        # explicit sampling_mode="joint" (researcher may want joint β without blocks)
        _use_joint = demographic_blocks or (sampling_mode == "joint")

        if _use_joint:
            agent_attrs_df = load_agent_attributes(
                n_agents=n_agents,
                rng=self.numpy_rng,
                data_dir=data_dir,
                wvs_item=wvs_item,
                beta_scale=beta_scale,
                cohort_bins=cohort_bins,
            )
            beta_values: np.ndarray = agent_attrs_df["beta"].values
        else:
            # Study 1 legacy path — marginal β sampling, no demographic attributes
            agent_attrs_df = None
            beta_values = load_beta_values(
                n_agents=n_agents,
                rng=self.numpy_rng,
                data_dir=data_dir,
                beta_scale=beta_scale,
                wvs_item=wvs_item,
            )

        # ------------------------------------------------------------------
        # Build network — demographic SBM or legacy
        # ------------------------------------------------------------------
        if demographic_blocks:
            # Build block_ids array from edu_class × cohort cross product
            assert agent_attrs_df is not None  # ensured by _use_joint check above
            block_ids = _make_block_ids(agent_attrs_df)
            self.G: nx.DiGraph = build_sbm_demographic(
                block_ids=block_ids,
                p_intra=sbm_p_intra,
                p_inter=sbm_p_inter,
                rng=self.numpy_rng,
            )
            initial_opinions: dict[int, float] = assign_opinions_demographic_blocks(
                block_ids=block_ids,
                rng=self.numpy_rng,
            )
        else:
            block_ids = None
            self.G = build_network(
                network_type=network_type,
                n_agents=n_agents,
                rng=self.numpy_rng,
                n_blocks=sbm_n_blocks,
                p_intra=sbm_p_intra,
                p_inter=sbm_p_inter,
                ba_m=ba_m,
            )
            initial_opinions = assign_opinions_assortative(
                self.G,
                self.numpy_rng,
                network_type=network_type,
                n_blocks=sbm_n_blocks,
            )

        # ------------------------------------------------------------------
        # Create agents
        # node ids from G are integers 0..n_agents-1
        # ------------------------------------------------------------------
        node_list = sorted(self.G.nodes())

        for i, node_id in enumerate(node_list):
            # node_id (0..N-1) is passed explicitly into the agent constructor.
            # Mesa auto-assigns unique_id starting from 1 — we never rely on it.
            if agent_attrs_df is not None:
                row = agent_attrs_df.iloc[i]
                AnxietyAgent(
                    model=self,
                    node_id=node_id,
                    x_init=initial_opinions.get(node_id, self.numpy_rng.uniform(0, 1)),
                    beta=float(beta_values[i]),
                    update_rule=update_rule,
                    n_sample=n_sample,
                    d=d,
                    sigma=sigma,
                    k=k,
                    belief_integration=belief_integration,
                    edu=int(row["edu"]),
                    emp=int(row["emp"]),
                    age=int(row["age"]),
                    sex=int(row["sex"]),
                    cohort=str(row["cohort"]),
                    edu_class=str(row["edu_class"]),
                    risk_pool=bool(row["risk_pool"]),
                )
            else:
                AnxietyAgent(
                    model=self,
                    node_id=node_id,
                    x_init=initial_opinions.get(node_id, self.numpy_rng.uniform(0, 1)),
                    beta=float(beta_values[i]),
                    update_rule=update_rule,
                    n_sample=n_sample,
                    d=d,
                    sigma=sigma,
                    k=k,
                    belief_integration=belief_integration,
                    # demographic attributes stay at defaults (None/False) in legacy mode
                )

        # Build a lookup: node_id → agent  (used in get_neighbor_opinions)
        self._node_to_agent: dict[int, AnxietyAgent] = {
            a.node_id: a for a in self.agents
        }

        # ------------------------------------------------------------------
        # DataCollector (Mesa 3.x compatible)
        # ------------------------------------------------------------------
        self.datacollector = mesa.DataCollector(
            model_reporters={
                "F": polarization_index,
                "mean_x": mean_opinion,
                "std_x": std_opinion,
                "BC": bimodality_coefficient,
                "assortativity": opinion_assortativity,
                "delta_F": delta_F,
                "phase": lambda m: m.phase,
                # "step" reporter removed: get_model_vars_dataframe() returns a
                # DataFrame whose index IS the step number.  reset_index() +
                # rename(index → "step") in run scripts creates the step column.
                # Keeping a "step" reporter here causes two "step" columns after
                # reset_index(), triggering pandas duplicate-label ValueError.
            },
            agent_reporters={
                "x": "x",
                "beta": "beta",
                "d": "d",
            },
        )

        # Collect t=0 state
        self.datacollector.collect(self)

        logger.info(
            "AnxietyModel initialised",
            extra={
                "n_agents": n_agents,
                "network_type": network_type,
                "update_rule": update_rule,
                "seed": seed,
            },
        )

    # ------------------------------------------------------------------
    # Network neighbor query (decouples graph logic from agent)
    # ------------------------------------------------------------------

    def get_neighbor_opinions(self, node_id: int, n_sample: int) -> list[float]:
        """
        Return up to n_sample opinions from the outgoing neighbors of node_id.

        Samples without replacement if enough neighbors exist; otherwise
        returns all available neighbor opinions.
        Why: Denton's model samples n=3 others per step; if a node has fewer
        than 3 connections, it samples all of them.
        """
        neighbors = list(self.G.successors(node_id))
        if not neighbors:
            return []

        sample_size = min(n_sample, len(neighbors))
        chosen = self.numpy_rng.choice(neighbors, size=sample_size, replace=False).tolist()
        return [self._node_to_agent[nb].x for nb in chosen if nb in self._node_to_agent]

    # ------------------------------------------------------------------
    # Convergence check (F plateau detection for warm-up gate)
    # ------------------------------------------------------------------

    def is_warmed_up(
        self,
        window: int = 20,
        smooth_window: int = 10,
        rel_epsilon: float = 0.10,
    ) -> bool:
        """Check if F has plateaued using rolling-mean relative range (noise-robust)."""
        F_history = self.datacollector.model_vars.get("F", [])
        return check_convergence(
            F_history,
            window=window,
            smooth_window=smooth_window,
            rel_epsilon=rel_epsilon,
        )

    # ------------------------------------------------------------------
    # Mesa 3.x step
    # ------------------------------------------------------------------

    def step(self) -> None:
        """
        One model step (Mesa 3.5: self.steps is already N on the N-th call):
        1. Apply shock once after shock_step warmup steps complete.
        2. Update phase label.
        3. Shuffle-activate all agents (Mesa 3.x AgentSet API).
        4. Optionally rewire a fraction of agents.
        5. Collect data.
        (Counter is managed by Mesa internals — do not call super().step().)
        """
        # Mesa 3.5 counter semantics (verified from mesa/model.py source):
        # super().step() calls _advance_time BEFORE _do_step (which calls _user_step).
        # Therefore self.steps is already incremented when user code runs here.
        # On the N-th call to model.step(), self.steps == N at this point.
        #
        # Shock timing: we want the shock to fire AFTER shock_step warmup steps
        # have completed, i.e. on the first call where self.steps > shock_step.
        # The shock_applied flag guarantees it fires exactly once.
        if self.steps > self.shock_step and not self.shock_applied:
            self.phase = "shock"
            apply_shock(
                self,
                shock_target_share=self.shock_target_share,
                shock_magnitude=self.shock_magnitude,
                d_post=self.d_post,
                targeting=self.shock_targeting,
            )
            self.shock_applied = True

        # Update phase label for DataCollector.
        # self.steps == shock_step+1 is the first post-warmup call — also the
        # call where the shock just fired above (shock_applied just became True).
        if self.steps <= self.shock_step:
            self.phase = "warmup"
        elif self.steps == self.shock_step + 1:
            self.phase = "shock"
        else:
            self.phase = "adaptation"

        # Activate all agents in random order (Mesa 3.x AgentSet)
        self.agents.shuffle_do("step")

        # Homophilic rewiring (optional)
        if self.rewiring:
            self._do_rewiring()

        # Collect metrics
        self.datacollector.collect(self)

        # NOTE: do NOT call super().step() here.
        # In Mesa 3.5, the scheduler calls _advance_time() (which increments
        # self.steps) BEFORE invoking _user_step (our code).  Calling super()
        # again at the end would double-increment the counter or recurse.

    def _do_rewiring(self) -> None:
        """
        For each agent, with probability rewire_prob, attempt a homophilic rewire.

        homophilic_rewire mutates self.G in place (no copy); self.G = new_G is a
        no-op same-object assignment kept for readability.  Lookup is rebuilt only
        when at least one rewiring event actually fired (changed=True).
        """
        all_opinions = {a.node_id: a.x for a in self.agents}
        changed = False

        for agent in self.agents:
            if self.numpy_rng.random() < self.rewire_prob:
                new_G = homophilic_rewire(
                    agent_id=agent.node_id,
                    current_opinion=agent.x,
                    G=self.G,
                    all_opinions=all_opinions,
                    rng=self.numpy_rng,
                )
                self.G = new_G
                changed = True

        # Rebuild lookup only when the graph changed (avoid unnecessary iteration)
        if changed:
            self._node_to_agent = {a.node_id: a for a in self.agents}

    # ------------------------------------------------------------------
    # Study 2: demographic attribute snapshot for sub-group analysis
    # ------------------------------------------------------------------

    def get_agent_attributes_df(self) -> "pd.DataFrame":
        """
        Return a DataFrame with one row per agent containing current state + demographics.

        Columns: node_id, x, beta, edu, emp, age, sex, cohort, edu_class, risk_pool.
        In Study 1 (demographic_blocks=False), demographic columns contain None/False.
        Used in post-simulation sub-group P(high) analysis (S2.4 of CLAUDE.md).
        """
        import pandas as pd  # local import — pandas already in environment

        rows = []
        for agent in self.agents:
            rows.append({
                "node_id":   agent.node_id,
                "x":         agent.x,
                "beta":      agent.beta,
                "edu":       agent.edu,
                "emp":       agent.emp,
                "age":       agent.age,
                "sex":       agent.sex,
                "cohort":    agent.cohort,
                "edu_class": agent.edu_class,
                "risk_pool": agent.risk_pool,
            })
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Convenience: run all steps
    # ------------------------------------------------------------------

    def run(self, steps: int | None = None) -> None:
        """
        Run for `steps` steps (default: self.T - self.steps).

        This method is provided for scripted use; the researcher can also
        call model.step() manually for fine-grained control.
        """
        n_steps = steps if steps is not None else max(0, self.T - self.steps)
        for _ in range(n_steps):
            self.step()
        logger.info("Run complete", extra={"total_steps": self.steps})
