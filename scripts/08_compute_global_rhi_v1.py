#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Script 08: compute global RHI summary

"""
08_compute_global_rhi_v1.py

Compute a GLOBAL Redox Harmony Index (RHI v1) using transparent,
deterministic steps that mirror the Methods description:

  1. Start from the integrated GTEx + HPA long-format table:
         data_processed/gtex_hpa_long.tsv

     Required columns:
         - gene_symbol (string)
         - tissue      (string)
         - subsystem   (Demand / Recycling / Modulators)
         - ≥1 numeric expression column (e.g. GTEx z-scores)

  2. For each subsystem:
         - Build a tissue×gene expression matrix.
         - Compute a tissue×tissue Spearman correlation matrix.
         - Apply a simple shrink-to-identity transform to stabilize
           the correlation (a fixed, Ledoit–Wolf–style shrinkage).
         - Compute coherence as the leading eigenvalue divided by
           the matrix size.

  3. Combine the three subsystem coherences into a GLOBAL RHI using
     legacy weights:
         RHI_legacy = 0.30 * D + 0.50 * R + 0.20 * M

  4. Estimate uncertainty and significance:
         - Bootstraps: resample genes within each subsystem,
           recompute RHI_legacy, and derive 95% CIs.
         - Permutations: shuffle tissue labels within subsystems,
           recompute RHI_legacy, and estimate a permutation p-value.

Outputs:
    data_processed/global_rhi_v1.json

This script is meant as a stand-alone, reviewer-friendly reproduction
of the GLOBAL RHI v1, complementary to scripts 05 and 06.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


# -------------------------------------------------------------------
# Redox gene panel helper
# -------------------------------------------------------------------

def get_redox_gene_panel() -> pd.DataFrame:
    demand = [
        "NOX1", "NOX2", "CYBB", "NOX3", "NOX4", "NOX5", "CYBA",
    ]

    recycling = [
        "G6PD", "PGD", "IDH1", "IDH2", "ME1", "ME2",
        "NQO1", "GSR", "GCLC", "GCLM",
        "TXNRD1", "TXNRD2", "TXN",
        "GLRX",
        "PRDX1", "PRDX2", "PRDX3", "PRDX4", "PRDX5", "PRDX6",
        "GPX1", "GPX2", "GPX3", "GPX4", "GPX5", "GPX6", "GPX7", "GPX8",
        "CAT",
    ]

    modulators = [
        "NFE2L2", "KEAP1", "HMOX1", "HMOX2",
    ]

    rows = []
    rows.extend((g, "Demand") for g in demand)
    rows.extend((g, "Recycling") for g in recycling)
    rows.extend((g, "Modulators") for g in modulators)

    panel = pd.DataFrame(rows, columns=["gene_symbol", "subsystem"])
    panel["gene_symbol"] = panel["gene_symbol"].str.upper()
    return panel


# -------------------------------------------------------------------
# Helpers: loading, column detection, redox panel (optional safety)
# -------------------------------------------------------------------

def load_long_table(path: Path, panel: pd.DataFrame) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    df["gene_symbol"] = df["gene_symbol"].astype(str).str.upper()
    df["tissue"] = df["tissue"].astype(str)
    if "subsystem" not in df.columns:
        print("[info] Subsystem column absent; merging gene panel to annotate.")
        df = df.merge(panel, on="gene_symbol", how="inner")
        if df.empty:
            raise ValueError(
                "No overlap between GTEx/HPA table and redox gene panel when "
                "deriving subsystem assignments."
            )
    df["subsystem"] = df["subsystem"].astype(str)
    return df


def detect_expression_column(df: pd.DataFrame) -> str:
    ignore = {
        "gene_symbol",
        "tissue",
        "subsystem",
        "ensembl_id",
        "gene_name",
        "nx_mean",
        "all_locations",
    }
    numeric = [
        c for c in df.columns
        if c not in ignore and pd.api.types.is_numeric_dtype(df[c])
    ]
    if not numeric:
        raise ValueError(
            "Could not find a numeric expression column in gtex_hpa_long.tsv."
        )
    if len(numeric) > 1:
        print(
            f"[info] Multiple numeric columns detected. "
            f"Using the first as expression: {numeric[0]}"
        )
    return numeric[0]


# -------------------------------------------------------------------
# Core math: shrinkage, coherence, RHI
# -------------------------------------------------------------------

def shrink_to_identity(corr: np.ndarray, alpha: float = 0.1) -> np.ndarray:
    """
    Simple shrinkage of a correlation matrix toward the identity matrix.

    shrunk = (1 - alpha) * corr + alpha * I

    This is a fixed-parameter approximation to Ledoit–Wolf–style
    shrinkage; the choice of alpha is explicit and reproducible.
    """
    if corr.shape[0] != corr.shape[1]:
        raise ValueError("Correlation matrix must be square.")
    p = corr.shape[0]
    I = np.eye(p, dtype=corr.dtype)
    return (1.0 - alpha) * corr + alpha * I


def subsystem_coherence(df_long: pd.DataFrame, expr_col: str, subsystem: str,
                        shrink_alpha: float = 0.1) -> float:
    """
    Compute a single coherence scalar for a given subsystem:

        1. Filter to subsystem.
        2. Pivot to tissue×gene matrix.
        3. Compute tissue×tissue Spearman correlation.
        4. Apply shrinkage.
        5. Return leading eigenvalue / matrix size.
    """
    sub = df_long[df_long["subsystem"] == subsystem].copy()
    if sub.empty:
        raise ValueError(f"No genes found for subsystem '{subsystem}'.")

    mat = sub.pivot_table(
        index="tissue",
        columns="gene_symbol",
        values=expr_col,
        aggfunc="mean",
    )

    # Drop genes with all-missing expression and tissues with no data
    mat = mat.dropna(axis=1, how="all").dropna(axis=0, how="all")
    if mat.shape[0] < 2 or mat.shape[1] < 2:
        raise ValueError(
            f"Not enough data for subsystem '{subsystem}' after cleaning "
            f"(shape={mat.shape})."
        )

    corr = mat.corr(method="spearman")
    corr = corr.fillna(0.0).to_numpy()

    shrunk = shrink_to_identity(corr, alpha=shrink_alpha)

    # Symmetric matrix → eigh
    eigvals, _ = np.linalg.eigh(shrunk)
    leading = float(eigvals[-1])
    coherence = leading / shrunk.shape[0]
    return coherence


def compute_rhi_legacy(coh_d: float, coh_r: float, coh_m: float) -> float:
    """
    Legacy RHI weighting used in the manuscript.
    """
    w_d, w_r, w_m = 0.30, 0.50, 0.20
    return w_d * coh_d + w_r * coh_r + w_m * coh_m


# -------------------------------------------------------------------
# Resampling: bootstraps and permutations
# -------------------------------------------------------------------

def bootstrap_rhi(df_long: pd.DataFrame,
                  expr_col: str,
                  n_boot: int,
                  rng: np.random.Generator,
                  alpha: float = 0.1) -> np.ndarray:
    """
    Bootstrap RHI by resampling genes within each subsystem.

    Returns:
        np.ndarray of length n_boot with bootstrap RHI_legacy values.
    """
    subsystems = ["Demand", "Recycling", "Modulators"]
    # Pre-split genes per subsystem
    gene_groups = {
        s: df_long.loc[df_long["subsystem"] == s, "gene_symbol"].unique()
        for s in subsystems
    }

    rhi_vals = np.zeros(n_boot, dtype=float)

    for b in range(n_boot):
        df_boot_parts = []
        for s in subsystems:
            genes = gene_groups[s]
            if len(genes) == 0:
                raise ValueError(f"No genes for subsystem '{s}' in bootstrap.")
            sampled = rng.choice(genes, size=len(genes), replace=True)
            if len(np.unique(sampled)) < 2 and len(genes) >= 2:
                for _ in range(5):
                    sampled = rng.choice(genes, size=len(genes), replace=True)
                    if len(np.unique(sampled)) >= 2:
                        break
                if len(np.unique(sampled)) < 2:
                    sampled = genes
            part = df_long[(df_long["subsystem"] == s) &
                           (df_long["gene_symbol"].isin(sampled))]
            df_boot_parts.append(part)
        df_boot = pd.concat(df_boot_parts, axis=0)

        coh_d = subsystem_coherence(df_boot, expr_col, "Demand", shrink_alpha=alpha)
        coh_r = subsystem_coherence(df_boot, expr_col, "Recycling", shrink_alpha=alpha)
        coh_m = subsystem_coherence(df_boot, expr_col, "Modulators", shrink_alpha=alpha)
        rhi_vals[b] = compute_rhi_legacy(coh_d, coh_r, coh_m)

    return rhi_vals


def permutation_rhi(df_long: pd.DataFrame,
                    expr_col: str,
                    n_perm: int,
                    rng: np.random.Generator,
                    alpha: float = 0.1) -> np.ndarray:
    """
    Permutation RHI by shuffling tissue labels within each subsystem.

    Returns:
        np.ndarray of length n_perm with permuted RHI_legacy values.
    """
    subsystems = ["Demand", "Recycling", "Modulators"]
    rhi_vals = np.zeros(n_perm, dtype=float)

    for p in range(n_perm):
        perm_parts = []
        for s in subsystems:
            sub = df_long[df_long["subsystem"] == s].copy()
            if sub.empty:
                raise ValueError(f"No genes for subsystem '{s}' in permutation.")
            tissues = sub["tissue"].to_numpy()
            rng.shuffle(tissues)
            sub["tissue"] = tissues
            perm_parts.append(sub)
        df_perm = pd.concat(perm_parts, axis=0)

        coh_d = subsystem_coherence(df_perm, expr_col, "Demand", shrink_alpha=alpha)
        coh_r = subsystem_coherence(df_perm, expr_col, "Recycling", shrink_alpha=alpha)
        coh_m = subsystem_coherence(df_perm, expr_col, "Modulators", shrink_alpha=alpha)
        rhi_vals[p] = compute_rhi_legacy(coh_d, coh_r, coh_m)

    return rhi_vals


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--infile",
        default="data_processed/gtex_hpa_long.tsv",
        help="Integrated GTEx+HPA long-format table.",
    )
    parser.add_argument(
        "--out-json",
        default="data_processed/global_rhi_v1.json",
        help="Output JSON summary.",
    )
    parser.add_argument(
        "--bootstraps",
        type=int,
        default=500,
        help="Number of bootstrap resamples (default: 500).",
    )
    parser.add_argument(
        "--permutations",
        type=int,
        default=1000,
        help="Number of permutations for null (default: 1000).",
    )
    parser.add_argument(
        "--shrink-alpha",
        type=float,
        default=0.1,
        help="Shrinkage strength toward identity (0–1).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1337,
        help="Random seed for reproducibility.",
    )
    args = parser.parse_args()

    infile = Path(args.infile)
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    print(f"[info] Loading {infile} ...")
    panel = get_redox_gene_panel()
    df = load_long_table(infile, panel)
    expr_col = detect_expression_column(df)
    print(f"[info] Using expression column: {expr_col}")

    # Point estimate
    print("[info] Computing point-estimate coherence values...")
    coh_d = subsystem_coherence(df, expr_col, "Demand", shrink_alpha=args.shrink_alpha)
    coh_r = subsystem_coherence(df, expr_col, "Recycling", shrink_alpha=args.shrink_alpha)
    coh_m = subsystem_coherence(df, expr_col, "Modulators", shrink_alpha=args.shrink_alpha)

    rhi_est = compute_rhi_legacy(coh_d, coh_r, coh_m)
    print(f"[info] Global RHI_legacy (point estimate): {rhi_est:.4f}")

    # Resampling
    rng = np.random.default_rng(args.seed)

    print(f"[info] Running {args.bootstraps} bootstraps...")
    boot_vals = bootstrap_rhi(
        df, expr_col, n_boot=args.bootstraps, rng=rng, alpha=args.shrink_alpha
    )
    boot_ci_low = float(np.percentile(boot_vals, 2.5))
    boot_ci_high = float(np.percentile(boot_vals, 97.5))

    print(
        f"[info] Bootstrap 95% CI for RHI_legacy: "
        f"[{boot_ci_low:.4f}, {boot_ci_high:.4f}]"
    )

    print(f"[info] Running {args.permutations} permutations...")
    perm_vals = permutation_rhi(
        df, expr_col, n_perm=args.permutations, rng=rng, alpha=args.shrink_alpha
    )
    # Two-sided p-value
    more_extreme = np.sum(np.abs(perm_vals) >= abs(rhi_est))
    p_value = (more_extreme + 1.0) / (len(perm_vals) + 1.0)
    print(f"[info] Permutation p-value (two-sided): {p_value:.4g}")

    # Save JSON summary
    summary = {
        "expression_column": expr_col,
        "shrink_alpha": args.shrink_alpha,
        "coherence": {
            "Demand": coh_d,
            "Recycling": coh_r,
            "Modulators": coh_m,
        },
        "RHI_legacy_point_estimate": rhi_est,
        "bootstrap": {
            "n": args.bootstraps,
            "values_summary": {
                "mean": float(boot_vals.mean()),
                "std": float(boot_vals.std(ddof=1)),
                "ci_95": [boot_ci_low, boot_ci_high],
            },
        },
        "permutation": {
            "n": args.permutations,
            "p_value_two_sided": float(p_value),
        },
    }

    with out_json.open("w") as f:
        json.dump(summary, f, indent=2)

    print(f"[info] Wrote global RHI summary to {out_json}")


if __name__ == "__main__":
    main()
