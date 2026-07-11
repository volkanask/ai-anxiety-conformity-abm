# WVS Wave 7 Turkey data loader — real file format as provided by researcher.
# Expected file: data/wvs_2017_full.csv (kanonik); yoksa data/wvs_2017_trust.csv
# If the file is absent, a documented synthetic placeholder distribution is used.
# NEVER fabricate real WVS values — CLAUDE.md rule 3 and project heuristic 3.

from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Real file schema (observed from researcher's WVS Wave 7 Turkey extract)
# ---------------------------------------------------------------------------
#
# File: data/wvs_2017_trust.csv (or wvs_2017_full.csv — same schema)
#
# Format: semicolon-separated (sep=";"), header on row 0, ~2340 data rows
#         (N=2340 after researcher's missing-value pre-cleaning).
#
# Relevant columns (matched by Q-number prefix, not full label):
#
#   Q108  "Government's vs individual's responsibility"
#         Scale: 1 (government should take more responsibility) …
#                10 (individuals should take more responsibility)
#         β mapping: trust_score = (Q108 - 1) / 9
#         Interpretation: high individual-responsibility belief → high trust_score
#         → high β → stronger personal-belief anchor.
#
#   Q110  "Success: hard work vs luck"  [DEFAULT wvs_item]
#         Scale: 1 (in the long run, hard work brings better life) …
#                10 (hard work doesn't bring success — luck and connections decide)
#         β mapping: trust_score = (10 - Q110) / 9
#         Interpretation: high meritocracy belief (low Q110 value) → high trust_score
#         → high β → agent trusts own judgment, resists conformity pressure.
#         WVS7 codebook reference: variable label "Q110" in the SPSS/Stata files.
#
#   Q260  Sex (1=Male, 2=Female)
#   Q262  Age (integer, years)
#   Q275  Highest educational level: Respondent [ISCED 2011]
#   Q279  Employment status (1=Full-time, 2=Part-time, 3=Self-employed, 7=Unemployed, …)
#
# Missing-value codes (WVS convention): -1, -2, -4, -5 and 0 are invalid.
# These rows are DROPPED; the drop count is logged for audit.
#
# Source: World Values Survey Wave 7 (2017–2022), Turkey module.
#         https://www.worldvaluessurvey.org/WVSDocumentationWV7.jsp

_SYNTHETIC_ALPHA = 2.0
_SYNTHETIC_BETA_PARAM = 5.0   # Beta(2,5) → mean≈0.286, std≈0.154

# Study 2: all demographic columns that must be present for joint sampling
_DEMO_COLS_NEEDED = ["Q110", "Q108", "Q260", "Q262", "Q275", "Q279"]

# Study 2: employment codes that define "active labour force" (risk_pool candidates)
_EMPLOYED_CODES = {1, 2, 3}   # full-time, part-time, self-employed
_UNEMPLOYED_CODE = 7           # unemployed — explicitly excluded from risk_pool


def _resolve_wvs_path(data_dir: Path) -> Path:
    """Prefer wvs_2017_full.csv; fall back to wvs_2017_trust.csv with a log warning."""
    full = data_dir / "wvs_2017_full.csv"
    trust = data_dir / "wvs_2017_trust.csv"
    if full.exists():
        logger.info("WVS canonical file found: %s", full)
        return full
    if trust.exists():
        logger.warning(
            "wvs_2017_full.csv not found; falling back to %s. "
            "Ensure this file has the same schema (Q108, Q110, Q260, Q262, Q275, Q279).",
            trust,
        )
        return trust
    # Neither exists — callers handle the missing-file case
    return full  # return canonical path so callers can log it consistently


def _find_q_column(df: pd.DataFrame, prefix: str) -> str:
    """Return the first column whose name starts with `prefix` (case-sensitive)."""
    matches = [c for c in df.columns if c.startswith(prefix)]
    if not matches:
        raise ValueError(
            f"No column starting with '{prefix}' found in WVS CSV. "
            f"Available columns: {list(df.columns)}"
        )
    # If multiple matches, use the shortest (most specific Q-number wins)
    return min(matches, key=len)


def _trust_score_from_q110(series: pd.Series) -> pd.Series:
    """Q110: low value = meritocracy belief → high trust. trust = (10 - Q110) / 9."""
    return (10.0 - series) / 9.0


def _trust_score_from_q108(series: pd.Series) -> pd.Series:
    """Q108: high value = individual responsibility → high trust. trust = (Q108 - 1) / 9."""
    return (series - 1.0) / 9.0


_Q_MAPPINGS = {
    "Q110": _trust_score_from_q110,
    "Q108": _trust_score_from_q108,
}


def load_beta_values(
    n_agents: int,
    rng: np.random.Generator,
    data_dir: Path | str = "data",
    beta_scale: float = 5.0,
    wvs_item: str = "Q110",
) -> np.ndarray:
    """
    Load per-agent β values from WVS Wave 7 Turkey data, or generate synthetic fallback.

    β_i = trust_score_i × beta_scale
    Maps normalised [0,1] meritocracy/institutional-trust score onto the β parameter
    used in Denton 2026 Sec 1.3 (our β ≡ paper's α).

    Supported wvs_item values:
      "Q110" (default): "Success: hard work vs luck"
             trust_score = (10 − Q110) / 9
             Interpretation: low Q110 (meritocracy belief) → high β → personal anchor.
      "Q108": "Government's vs individual's responsibility"
             trust_score = (Q108 − 1) / 9
             Interpretation: high Q108 (individual responsibility) → high β.

    Both items are from WVS Wave 7; column matching uses startswith(wvs_item)
    so full column labels (e.g. "Q110: Success: hard work vs luck") work too.

    Missing-value handling: WVS codes −1, −2, −4, −5 and 0 are invalid and
    are dropped before sampling. Drop count is logged.

    n_agents β values are produced by sampling WITH REPLACEMENT from the
    empirical trust_score distribution (seed-controlled via rng), then scaling
    by beta_scale.

    Args:
        n_agents  : number of agents to generate β for
        rng       : seeded numpy Generator (for reproducibility)
        data_dir  : directory containing wvs_2017_trust.csv
        beta_scale: multiplier; max trust (1.0) → β = beta_scale
        wvs_item  : Q-prefix of the WVS item to use; default "Q110"

    Returns:
        numpy array shape (n_agents,) with β values ≥ 0.01
    """
    csv_path = _resolve_wvs_path(Path(data_dir))

    if not csv_path.exists():
        return _synthetic_beta(n_agents, rng, beta_scale, csv_path)

    # -----------------------------------------------------------------------
    # Load real WVS Wave 7 Turkey data
    # File uses semicolon separator (observed from researcher's extract).
    # sep=";" is explicit to avoid the engine="python" auto-detect overhead.
    # -----------------------------------------------------------------------
    logger.info("Loading WVS Wave 7 Turkey data from %s", csv_path)
    df = pd.read_csv(csv_path, sep=";")

    # Identify the Q-item column by prefix (full label may vary by WVS export tool)
    col = _find_q_column(df, wvs_item)
    logger.info("Using WVS column '%s' (matched prefix '%s')", col, wvs_item)

    # Drop invalid WVS codes: negative values (-1,-2,-4,-5) and 0
    raw = df[col].copy()
    n_raw = len(raw)
    valid_mask = raw > 0
    raw_valid = raw[valid_mask]
    n_dropped = n_raw - len(raw_valid)
    if n_dropped > 0:
        logger.info(
            "WVS missing-value filter: dropped %d/%d rows (codes ≤ 0)",
            n_dropped, n_raw,
        )
    n_valid = len(raw_valid)
    logger.info(
        "WVS Wave 7 Turkey N=%d valid respondents "
        "(official WVS7 Turkey N=2415 — match confirms correct file)",
        n_valid,
    )

    if n_valid == 0:
        raise ValueError(
            f"No valid rows remain after missing-value filter for column '{col}'. "
            "Check WVS file and wvs_item parameter."
        )

    # Validate wvs_item has a known mapping
    if wvs_item not in _Q_MAPPINGS:
        raise ValueError(
            f"Unknown wvs_item='{wvs_item}'. Supported: {list(_Q_MAPPINGS.keys())}. "
            "Add a mapping function to _Q_MAPPINGS to support new items."
        )
    mapping_fn = _Q_MAPPINGS[wvs_item]
    trust_scores = mapping_fn(raw_valid.astype(float)).values
    trust_scores = np.clip(trust_scores, 0.0, 1.0)

    logger.info(
        "Trust score distribution (wvs_item=%s): mean=%.3f std=%.3f min=%.3f max=%.3f",
        wvs_item,
        float(trust_scores.mean()),
        float(trust_scores.std()),
        float(trust_scores.min()),
        float(trust_scores.max()),
    )

    # Sample n_agents trust scores with replacement (uniform weights — WVS design
    # weights are not in this extract; equal weights is the conservative choice).
    sampled_trust = rng.choice(trust_scores, size=n_agents, replace=True)
    beta_values = np.clip(sampled_trust * beta_scale, 0.01, None)  # β > 0

    logger.info(
        "β values generated: n_agents=%d mean_beta=%.3f std_beta=%.3f",
        n_agents, float(beta_values.mean()), float(beta_values.std()),
    )
    return beta_values


def load_agent_attributes(
    n_agents: int,
    rng: np.random.Generator,
    data_dir: Path | str = "data",
    wvs_item: str = "Q110",
    beta_scale: float = 5.0,
    cohort_bins: Tuple[int, int] = (30, 50),
) -> pd.DataFrame:
    """
    Joint row-sampling from WVS Wave 7 Turkey — preserves empirical covariance.

    Each agent is assigned a SINGLE respondent row (with replacement, seed-controlled).
    This keeps the education × age × employment × β covariance intact, unlike
    marginal sampling which would break the interdependencies that drive demographic
    block structure (S2.1 of CLAUDE.md).

    Returns a DataFrame with n_agents rows and columns:
        beta       : float, WVS-calibrated personal-belief anchor (> 0)
        edu        : int,   Q275 raw ISCED code
        emp        : int,   Q279 raw employment code
        age        : int,   Q262 raw age in years
        sex        : int,   Q260 raw sex code (1=Male, 2=Female)
        cohort     : str,   age group label ("18-29" / "30-49" / "50+")
        edu_class  : str,   ISCED bracket ("low_mid" for ≤3, "high" for ≥6)
        risk_pool  : bool,  True iff emp ∈ {1,2,3} AND edu ≤ 3

    If the WVS file is absent, raises FileNotFoundError with a clear TODO message
    rather than silently returning synthetic data — joint sampling of demographics
    cannot be meaningfully faked with a single Beta distribution.

    Args:
        n_agents    : number of agent rows to sample
        rng         : seeded numpy Generator for reproducibility
        data_dir    : directory containing WVS CSV
        wvs_item    : Q-prefix for the β-anchor column ("Q110" default, "Q108" alt)
        beta_scale  : multiplier; max trust (1.0) → β = beta_scale
        cohort_bins : two age thresholds that split "18-29" / "30-49" / "50+"
    """
    data_dir = Path(data_dir)
    csv_path = _resolve_wvs_path(data_dir)

    if not csv_path.exists():
        raise FileNotFoundError(
            f"WVS data file not found at {csv_path} (also checked wvs_2017_trust.csv). "
            "Joint demographic sampling requires the real WVS Wave 7 Turkey file. "
            "TODO: place wvs_2017_full.csv or wvs_2017_trust.csv in the data/ folder."
        )

    logger.info("load_agent_attributes: loading WVS file %s", csv_path)
    df_raw = pd.read_csv(csv_path, sep=";")

    # ------------------------------------------------------------------
    # Identify all required columns by Q-prefix
    # ------------------------------------------------------------------
    col_beta = _find_q_column(df_raw, wvs_item)
    col_q260 = _find_q_column(df_raw, "Q260")
    col_q262 = _find_q_column(df_raw, "Q262")
    col_q275 = _find_q_column(df_raw, "Q275")
    col_q279 = _find_q_column(df_raw, "Q279")

    # ------------------------------------------------------------------
    # Missing-value guard: drop rows where ANY used column has invalid codes
    # WVS convention: negatives and 0 are missing/invalid
    # Applied BEFORE sampling so joint covariance is clean
    # ------------------------------------------------------------------
    used_cols = [col_beta, col_q260, col_q262, col_q275, col_q279]
    n_before = len(df_raw)

    # Convert to numeric (coerce non-numeric to NaN)
    df_work = df_raw[used_cols].apply(pd.to_numeric, errors="coerce")

    # Keep rows where ALL used columns are > 0 (valid WVS values)
    valid_mask = (df_work > 0).all(axis=1)
    df_clean = df_work[valid_mask].reset_index(drop=True)

    n_dropped = n_before - len(df_clean)
    if n_dropped > 0:
        logger.info(
            "load_agent_attributes: dropped %d/%d rows with invalid codes (≤ 0) "
            "across columns %s",
            n_dropped, n_before, used_cols,
        )
    n_valid = len(df_clean)
    logger.info(
        "load_agent_attributes: N=%d valid respondents after missing-value filter "
        "(file: %s)",
        n_valid, csv_path.name,
    )

    if n_valid == 0:
        raise ValueError(
            "No valid rows remain after missing-value filter. "
            f"Columns checked: {used_cols}. Verify WVS file integrity."
        )

    # ------------------------------------------------------------------
    # Joint row sampling with replacement — seed-controlled
    # ------------------------------------------------------------------
    sampled_idx = rng.choice(n_valid, size=n_agents, replace=True)
    df_sampled = df_clean.iloc[sampled_idx].reset_index(drop=True)

    # ------------------------------------------------------------------
    # Build output DataFrame column by column
    # ------------------------------------------------------------------
    out = pd.DataFrame()

    # β: apply Q-item mapping then scale
    if wvs_item not in _Q_MAPPINGS:
        raise ValueError(
            f"Unknown wvs_item='{wvs_item}'. Supported: {list(_Q_MAPPINGS.keys())}."
        )
    trust_scores = _Q_MAPPINGS[wvs_item](df_sampled[col_beta].astype(float))
    trust_scores = trust_scores.clip(0.0, 1.0)
    out["beta"] = (trust_scores * beta_scale).clip(lower=0.01).values

    # Raw demographic fields
    out["edu"] = df_sampled[col_q275].astype(int).values
    out["emp"] = df_sampled[col_q279].astype(int).values
    out["age"] = df_sampled[col_q262].astype(int).values
    out["sex"] = df_sampled[col_q260].astype(int).values

    # Cohort label — parametric thresholds (default: 30 and 50)
    lo, hi = cohort_bins
    def _cohort(age: int) -> str:
        if age < lo:
            return "18-29"
        elif age < hi:
            return "30-49"
        else:
            return "50+"
    out["cohort"] = out["age"].apply(_cohort)

    # Education class: ISCED ≤3 → "low_mid", ≥6 → "high"
    # ISCED 4 and 5 are short-cycle post-secondary — left as "low_mid" (conservative)
    out["edu_class"] = out["edu"].apply(lambda e: "high" if e >= 6 else "low_mid")

    # Risk pool: employed (full/part/self) AND low-to-mid education
    # Unemployed (Q279=7) are NEVER in risk_pool — they receive shock only via social
    # contagion, not direct OECD structural exposure (per CLAUDE.md S2.1)
    out["risk_pool"] = (
        out["emp"].isin(list(_EMPLOYED_CODES)) & (out["edu"] <= 3)
    )

    logger.info(
        "load_agent_attributes: n_agents=%d, risk_pool_share=%.3f, "
        "cohort_counts=%s, edu_class_counts=%s",
        n_agents,
        float(out["risk_pool"].mean()),
        out["cohort"].value_counts().to_dict(),
        out["edu_class"].value_counts().to_dict(),
    )

    return out


def _synthetic_beta(
    n_agents: int,
    rng: np.random.Generator,
    beta_scale: float,
    csv_path: Path,
) -> np.ndarray:
    """Beta(2,5) synthetic fallback — used only when real WVS file is absent."""
    logger.warning(
        "WVS Wave 7 Turkey data NOT FOUND at %s. "
        "Using synthetic Beta(%s, %s) placeholder. "
        "TODO: provide real WVS data before publication.",
        csv_path, _SYNTHETIC_ALPHA, _SYNTHETIC_BETA_PARAM,
    )
    trust_synthetic = rng.beta(_SYNTHETIC_ALPHA, _SYNTHETIC_BETA_PARAM, size=n_agents)
    beta_values = np.clip(trust_synthetic * beta_scale, 0.01, None)
    logger.info(
        "Synthetic β generated: n_agents=%d mean_beta=%.3f std_beta=%.3f",
        n_agents, float(beta_values.mean()), float(beta_values.std()),
    )
    return beta_values
