# AI Job Anxiety ABM — Turkey

Agent-Based Model of AI Job Anxiety diffusion in Turkey, calibrated to  
Denton, Feldman & Johannemann (2026) conformity dynamics with WVS 2017  
institutional trust heterogeneity and a two-dimensional OECD/IPSOS shock.

**Theoretical basis:** Denton K.K., Feldman M.W., Johannemann J.F. (2026).  
"Conformity to popular, not average, opinions: Models, data, and evolution."  
*PNAS* 123(25): e2530712123. https://doi.org/10.1073/pnas.2530712123

---

## Setup

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt
```

---

## Running Tests

```bash
# From the project root (C:\Users\Volkan\Desktop\Santa FE Turkiye)
pytest tests/ -v
```

Tests cover:
- `test_conformity.py` — k-dispersal, g function, adoption probabilities, update rules
- `test_network.py`    — SBM/BA construction, assortative placement, rewiring
- `test_metrics.py`    — polarization index, bimodality, convergence checker
- `test_smoke.py`      — full model: 10-step warm-up, shock firing, rewiring, DeGroot null

---

## Running the Simulation

**Step 1 — (Optional) Provide WVS data**

Place `data/wvs_2017_trust.csv` following the schema in `data/README.md`.  
Without it, the model runs with a synthetic Beta(2,5) placeholder and logs a warning.

**Step 2 — Run the experiment script**

```bash
# From the project root
python run_experiment.py
```

Output: `data/processed/experiment_results.csv`

Each row = one simulation step, tagged with scenario metadata.

**Step 3 — Interactive / custom runs**

```python
from model import AnxietyModel

model = AnxietyModel(
    n_agents=200,
    network_type="sbm",   # or "ba"
    update_rule="conformity",  # or "degroot"
    d=0.8,
    sigma=0.08,
    k=2,
    rewiring=True,
    shock_step=100,
    T=1000,
    seed=42,
)

model.run()   # runs all T steps

df_model = model.datacollector.get_model_vars_dataframe()
df_agents = model.datacollector.get_agent_vars_dataframe()
```

---

## Key Parameters

| Parameter             | Default | Source / Rationale |
|-----------------------|---------|--------------------|
| `n_agents`            | 200     | Computational scale |
| `network_type`        | "sbm"   | Stochastic Block Model (homofilik kümelenmeler) |
| `update_rule`         | "conformity" | Denton 2026 primary model |
| `n_sample`            | 3       | Denton 2026 Sec 1.2 (smallest n for majority) |
| `d`                   | 0.8     | Denton 2026 reference value |
| `k`                   | 2       | Denton 2026 reference value |
| `sigma`               | 0.08    | Denton 2026 reference value |
| `beta_scale`          | 5.0     | Maps WVS trust [0,1] → β [0,5] |
| `shock_step`          | 100     | Warm-up ends at t=100 |
| `shock_target_share`  | 0.27    | OECD automation risk (Turkey) |
| `shock_magnitude`     | 0.40    | Sensitivity target — scan [0.25, 0.55] |
| `d_post`              | 1.2     | Sensitivity-swept {0.9, 1.2, 1.5}; motivated (not calibrated) by Ipsos Global Trends 2025 (56% technological fatalism, Turkey) |
| `T`                   | 1000    | Denton 2026 simulation length |
| `rewiring`            | True    | Homophilic echo-chamber formation |
| `rewire_prob`         | 0.10    | Per-agent rewiring probability per step |

---

## Architecture

```
model/
  __init__.py      — package exports (AnxietyModel, AnxietyAgent)
  agents.py        — AnxietyAgent: x_i state, β_i anchor, step() dispatcher
  conformity.py    — k-dispersal, g_i,k, adoption probabilities, update rules
  network.py       — SBM / BA construction, assortative placement, rewiring
  shock.py         — two-dimensional OECD/IPSOS shock at t=100
  metrics.py       — F, mean_x, std_x, BC, assortativity, delta_F, convergence
  model.py         — AnxietyModel: Mesa 3.x orchestrator, DataCollector
  wvs_loader.py    — WVS 2017 trust data loader with synthetic fallback
data/
  README.md        — expected data schemas and sources
  raw/             — raw downloaded data files (not in repo)
  processed/       — simulation output CSV files
tests/
  test_conformity.py
  test_network.py
  test_metrics.py
  test_smoke.py
run_experiment.py  — experiment grid runner (researcher executes manually)
requirements.txt
README.md
```

---

## Reproducibility, Data, and Archiving

- **Seeded runs:** every script uses a seeded RNG; the same seed reproduces the
  same result bit-for-bit. All experiment scripts (`run_*.py`, `scan_basins.py`,
  `diagnose_asymmetry.py`) print their configuration at startup.
- **Result CSVs are not tracked in git.** They are exactly regenerable from the
  seeded scripts; the full set is (optionally) archived as a separate Zenodo
  dataset record alongside the code release.
- **WVS data are not redistributed.** World Values Survey terms of use prohibit
  redistribution; download Wave 7 (Turkey) from worldvaluessurvey.org (free
  registration) and place it as described in `data/README.md`. Without the
  file, the model falls back to a synthetic placeholder and logs a warning;
  results produced that way must not be reported as calibrated findings.
- **Third-party reports (OECD, Ipsos) are not included** for copyright
  reasons; full citations are given in the accompanying paper.

## License and Citation

Code is released under the MIT License (see `LICENSE`). If you use this model,
please cite it via `CITATION.cff` (GitHub renders a "Cite this repository"
button) and cite the theoretical source model: Denton, Feldman & Johannemann
(2026), *PNAS* 123(25): e2530712123.
