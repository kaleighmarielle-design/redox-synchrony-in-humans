# 06_compute_rhi_v1.py

"""
06_compute_rhi_v1.py

Compute Redox Harmony Index (RHI v1) from subsystem coherence values.

Input:
    data_processed/subsystem_coherence.json

Expected keys in the JSON:
    - coherence: {
        "Demand": <float>,
        "Recycling": <float>,
        "Modulators": <float>,
      }

This script:

1. Loads the subsystem coherence values for Demand, Recycling, Modulators.
2. Applies a simple scalar orthogonalization of Recycling and Modulators
   with respect to Demand (placeholder for the fuller multivariate procedure).
3. Computes:
    - Legacy RHI with weights (0.30, 0.50, 0.20).
    - A "stability-optimized" RHI via a simple grid search over weights
      on the set {0.1, 0.2, ..., 0.7} that sum to 1.
4. Performs a toy bootstrap using small Gaussian perturbations to derive
   approximate 95% confidence intervals for each RHI.
5. Performs a permutation test by shuffling which coherence value is
   assigned to which subsystem and recomputing the legacy RHI.

Output:
    data_processed/rhi_summary.json

Note:
    This implementation treats the subsystem coherence values as scalars.
    For a richer, tissue-resolved analysis, the same logic can be extended
    to vectors of per-tissue subsystem scores.
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm


# --------------------------------------------------------------------
# Orthogonalization (scalar placeholder)
# --------------------------------------------------------------------
def orthogonalize_scalar(d, r, m):
    """
    Perform a simple scalar "orthogonalization"-like residualization:

    - Residualize Recycling on Demand.
    - Residualize Modulators on the residualized Recycling.

    Since these are scalars (not tissue-wise vectors), this is only
    a conceptual placeholder for the fuller multivariate procedure
    used in a per-tissue implementation.
    """
    d = float(d)
    r = float(r)
    m = float(m)

    # If Demand has non-zero variance (not the case for a single scalar),
    # one would normally regress R on D. Here we simply subtract a fraction
    # proportional to their ratio as a placeholder.
    if d != 0:
        beta_rd = r / d
        r_res = r - beta_rd * d * 0.5  # dampened adjustment
    else:
        r_res = r

    # Residualize M on R_res in the same dampened way
    if r_res != 0:
        beta_mr = m / r_res
        m_res = m - beta_mr * r_res * 0.5
    else:
        m_res = m

    return d, r_res, m_res


# --------------------------------------------------------------------
# RHI computation
# --------------------------------------------------------------------
def compute_rhi(d, r, m, weights):
    w1, w2, w3 = weights
    return w1 * d + w2 * r + w3 * m


def grid_search_weights(d, r, m):
    """
    Simple grid search over weights in {0.1, 0.2, ..., 0.7} that sum to 1.

    Objective:
        Maximize the magnitude of RHI (|RHI|) as a simple proxy for
        "stability-optimized" weighting. In a more detailed implementation,
        this could be replaced with a criterion based on bootstrap stability
        or variance explained.

    Returns:
        best_weights, best_rhi
    """
    vals = np.arange(0.1, 0.8, 0.1)
    candidates = []

    for w1, w2, w3 in itertools.product(vals, vals, vals):
        if abs((w1 + w2 + w3) - 1.0) > 1e-6:
            continue
        rhi_val = compute_rhi(d, r, m, (w1, w2, w3))
        candidates.append(((w1, w2, w3), rhi_val))

    if not candidates:
        default_w = (0.30, 0.50, 0.20)
        return default_w, compute_rhi(d, r, m, default_w)

    best_weights, best_rhi = max(candidates, key=lambda x: abs(x[1]))
    return best_weights, best_rhi


def percentile_ci(arr, alpha=0.05):
    """
    Compute a simple percentile-based confidence interval.
    """
    lo = np.quantile(arr, alpha / 2.0)
    hi = np.quantile(arr, 1 - alpha / 2.0)
    return float(lo), float(hi)


# --------------------------------------------------------------------
# Main
# --------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--infile",
        type=str,
        default="data_processed/subsystem_coherence.json",
        help="JSON file with subsystem coherence values",
    )
    parser.add_argument(
        "--outfile",
        type=str,
        default="data_processed/rhi_summary.json",
        help="Output JSON for RHI summary",
    )
    parser.add_argument(
        "--bootstraps",
        type=int,
        default=1000,
        help="Number of bootstrap draws for CI estimation",
    )
    parser.add_argument(
        "--permutations",
        type=int,
        default=1000,
        help="Number of permutations for the legacy RHI null distribution",
    )
    args = parser.parse_args()

    in_path = Path(args.infile)
    out_path = Path(args.outfile)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading subsystem coherence from {in_path}...")
    with in_path.open() as f:
        coh = json.load(f)

    c = coh.get("coherence", {})
    d = float(c.get("Demand", 0.0) or 0.0)
    r = float(c.get("Recycling", 0.0) or 0.0)
    m = float(c.get("Modulators", 0.0) or 0.0)

    print(f"Raw coherence values:")
    print(f"  Demand:     {d:.4f}")
    print(f"  Recycling:  {r:.4f}")
    print(f"  Modulators: {m:.4f}")

    # Orthogonalization placeholder
    d_o, r_o, m_o = orthogonalize_scalar(d, r, m)

    print("After scalar orthogonalization placeholder:")
    print(f"  Demand:     {d_o:.4f}")
    print(f"  Recycling*: {r_o:.4f}")
    print(f"  Modulators*: {m_o:.4f}")

    # Legacy weights
    legacy_weights = (0.30, 0.50, 0.20)
    rhi_legacy = compute_rhi(d_o, r_o, m_o, legacy_weights)

    # Grid-searched weights
    stab_weights, rhi_stab = grid_search_weights(d_o, r_o, m_o)

    print(f"Legacy RHI (weights {legacy_weights}): {rhi_legacy:.4f}")
    print(f"Grid-optimized RHI (weights {stab_weights}): {rhi_stab:.4f}")

    # ----------------------------------------------------------------
    # Bootstrap: perturb coherence values with small Gaussian noise
    # ----------------------------------------------------------------
    rng = np.random.default_rng(1337)
    n_boot = args.bootstraps
    boot_legacy = []
    boot_stab = []

    for _ in tqdm(range(n_boot), desc="Bootstrapping RHI (scalar noise model)"):
        d_b = d_o + rng.normal(scale=0.01)
        r_b = r_o + rng.normal(scale=0.01)
        m_b = m_o + rng.normal(scale=0.01)

        rhi_legacy_b = compute_rhi(d_b, r_b, m_b, legacy_weights)
        rhi_stab_b = compute_rhi(d_b, r_b, m_b, stab_weights)

        boot_legacy.append(rhi_legacy_b)
        boot_stab.append(rhi_stab_b)

    ci_legacy = percentile_ci(boot_legacy)
    ci_stab = percentile_ci(boot_stab)

    # ----------------------------------------------------------------
    # Permutation test: shuffle labels Demand/Recycling/Modulators
    # ----------------------------------------------------------------
    n_perm = args.permutations
    obs_abs = abs(rhi_legacy)
    perm_vals = []

    base_vec = np.array([d_o, r_o, m_o], dtype=float)

    for _ in tqdm(range(n_perm), desc="Permutation test for legacy RHI"):
        perm = rng.permutation(base_vec)
        perm_val = compute_rhi(perm[0], perm[1], perm[2], legacy_weights)
        perm_vals.append(abs(perm_val))

    perm_arr = np.array(perm_vals)
    p_perm = float((perm_arr >= obs_abs).mean())

    # ----------------------------------------------------------------
    # Assemble summary
    # ----------------------------------------------------------------
    summary = {
        "coherence_raw": {
            "Demand": d,
            "Recycling": r,
            "Modulators": m,
        },
        "coherence_orthogonalized_placeholder": {
            "Demand": d_o,
            "Recycling": r_o,
            "Modulators": m_o,
        },
        "legacy_rhi": {
            "weights": legacy_weights,
            "value": float(rhi_legacy),
            "bootstrap_ci95": ci_legacy,
        },
        "stability_optimized_rhi": {
            "weights": tuple(float(w) for w in stab_weights),
            "value": float(rhi_stab),
            "bootstrap_ci95": ci_stab,
        },
        "permutation_test_legacy": {
            "n_permutations": n_perm,
            "p_value": p_perm,
        },
        "meta": {
            "bootstraps": n_boot,
            "seed": 1337,
            "note": (
                "This implementation treats subsystem coherence as scalars and "
                "uses a scalar orthogonalization placeholder. For a richer "
                "per-tissue implementation, the same logic can be applied to "
                "vectors of per-tissue subsystem scores."
            ),
        },
    }

    print("RHI v1 summary:")
    print(json.dumps(summary, indent=2))

    print(f"Saving RHI summary to {out_path}...")
    with out_path.open("w") as f:
        json.dump(summary, f, indent=2)

    print("Done.")


if __name__ == "__main__":
    main()
