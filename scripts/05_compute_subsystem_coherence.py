# 05_compute_subsystem_coherence.py


"""
05_compute_subsystem_coherence.py

Compute subsystem-level coherence for the Redox Harmony Index (RHI v1)
using the integrated GTEx + HPA table `gtex_hpa_long.tsv`.

This script expects a "long" table with at least the columns:

    - gene_symbol : gene symbol (string)
    - tissue      : tissue name (string)
    - <expression_column> : numeric expression metric (e.g. GTEx Z-score)

During runtime, it will:
    1. Load `data_processed/gtex_hpa_long.tsv`.
    2. Infer which numeric column is the expression column
       (excluding metadata like nx_mean, all_locations).
    3. Subset to a predefined redox gene panel and assign each gene to
       a subsystem: Demand, Recycling, or Modulators.
    4. For each subsystem:
        - Construct a genes × tissues matrix.
        - Center across genes.
        - Estimate a tissue × tissue covariance matrix using Ledoit–Wolf
          shrinkage.
        - Compute coherence = leading eigenvalue / sum of eigenvalues.
    5. Save a JSON file containing:
        - per-subsystem coherence values
        - number of genes per subsystem used
        - the list of tissues included.

Output (default):
    data_processed/subsystem_coherence.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf


# --------------------------------------------------------------------
# Redox gene panel and subsystem assignment
# --------------------------------------------------------------------
def get_redox_gene_panel() -> pd.DataFrame:
    """
    Return a DataFrame with gene_symbol and subsystem.

    This panel should be aligned with the gene sets described in the manuscript.
    You can edit/extend this list as needed to match the exact RHI v1 definition.
    """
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
    for g in demand:
        rows.append((g, "Demand"))
    for g in recycling:
        rows.append((g, "Recycling"))
    for g in modulators:
        rows.append((g, "Modulators"))

    panel = pd.DataFrame(rows, columns=["gene_symbol", "subsystem"])
    # Standardize to uppercase for robust merging
    panel["gene_symbol"] = panel["gene_symbol"].str.upper()
    return panel


# --------------------------------------------------------------------
# Expression matrix → coherence
# --------------------------------------------------------------------
def compute_coherence_from_matrix(expr_mat: pd.DataFrame) -> float:
    """
    Compute coherence for a subsystem from a genes × tissues expression matrix.

    Steps:
        - Rows = genes, columns = tissues
        - Center across genes
        - Ledoit–Wolf shrinkage covariance across tissues
        - Eigen decomposition of covariance
        - Coherence = leading eigenvalue / sum of eigenvalues

    Returns:
        A single float representing subsystem coherence.
    """
    if expr_mat.shape[0] < 2 or expr_mat.shape[1] < 2:
        # Not enough genes or tissues to define a meaningful coherence
        return float("nan")

    # Convert to numpy array (genes × tissues)
    X = expr_mat.to_numpy(dtype=float)

    # Center across genes (rows)
    X = X - X.mean(axis=0, keepdims=True)

    # Ledoit–Wolf covariance across tissues (features)
    lw = LedoitWolf().fit(X)
    cov = lw.covariance_

    # Eigenvalues of covariance
    eigvals = np.linalg.eigvalsh(cov)  # ascending order
    total = eigvals.sum()
    if total <= 0:
        return float("nan")
    coherence = float(eigvals[-1] / total)  # leading eigenvalue / trace
    return coherence


# --------------------------------------------------------------------
# Main
# --------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--infile",
        type=str,
        default="data_processed/gtex_hpa_long.tsv",
        help="Integrated GTEx + HPA long table",
    )
    parser.add_argument(
        "--outfile",
        type=str,
        default="data_processed/subsystem_coherence.json",
        help="Output JSON with subsystem coherence",
    )
    args = parser.parse_args()

    in_path = Path(args.infile)
    out_path = Path(args.outfile)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading integrated GTEx+HPA table from {in_path}...")
    df = pd.read_csv(in_path, sep="\t")

    # Standardize gene_symbol to uppercase for robust merging
    if "gene_symbol" not in df.columns:
        raise ValueError("Expected a 'gene_symbol' column in gtex_hpa_long.tsv")
    df["gene_symbol"] = df["gene_symbol"].astype(str).str.upper()

    if "tissue" not in df.columns:
        raise ValueError("Expected a 'tissue' column in gtex_hpa_long.tsv")

    # Identify the expression column: numeric, not obviously metadata
    meta_cols = {"gene_symbol", "tissue", "nx_mean", "all_locations"}
    numeric_cols = [
        c for c in df.columns
        if c not in meta_cols and pd.api.types.is_numeric_dtype(df[c])
    ]

    if len(numeric_cols) == 0:
        raise ValueError(
            "Could not find a numeric expression column in gtex_hpa_long.tsv. "
            "Please ensure a numeric GTEx expression/Z-score column is present."
        )
    if len(numeric_cols) > 1:
        print("Warning: multiple numeric columns found. "
              f"Using the first one as expression: {numeric_cols[0]}")

    expr_col = numeric_cols[0]
    print(f"Using '{expr_col}' as the expression column.")

    # Merge with redox gene panel
    panel = get_redox_gene_panel()
    merged = df.merge(panel, on="gene_symbol", how="inner")

    if merged.empty:
        raise ValueError(
            "No overlap between redox gene panel and gtex_hpa_long.tsv. "
            "Check gene naming / capitalization."
        )

    print("Number of rows after restricting to redox panel:", len(merged))

    # Build coherence per subsystem
    coherence = {}
    n_genes = {}
    tissues_all = sorted(merged["tissue"].unique().tolist())

    for subsystem in ["Demand", "Recycling", "Modulators"]:
        sub = merged[merged["subsystem"] == subsystem].copy()
        genes = sorted(sub["gene_symbol"].unique().tolist())
        n_genes[subsystem] = len(genes)

        if len(genes) < 2:
            print(f"Subsystem '{subsystem}' has < 2 genes; skipping coherence.")
            coherence[subsystem] = float("nan")
            continue

        # genes × tissues matrix
        mat = sub.pivot(index="gene_symbol", columns="tissue", values=expr_col)
        # Drop genes/tissues that are entirely missing
        mat = mat.dropna(axis=0, how="all")
        mat = mat.dropna(axis=1, how="all")

        if mat.shape[0] < 2 or mat.shape[1] < 2:
            print(
                f"Subsystem '{subsystem}' does not have enough non-missing data "
                "for a meaningful coherence estimate."
            )
            coherence[subsystem] = float("nan")
            continue

        coh_val = compute_coherence_from_matrix(mat)
        coherence[subsystem] = coh_val
        print(f"Subsystem '{subsystem}' coherence: {coh_val:.4f}")

    # Prepare JSON output
    summary = {
        "tissues": tissues_all,
        "coherence": coherence,
        "n_genes_per_subsystem": n_genes,
        "expression_column": expr_col,
        "note": (
            "Subsystem coherence values derived from GTEx Z-scores merged with "
            "HPA annotations, using Ledoit–Wolf shrinkage on a tissue×tissue "
            "covariance matrix."
        ),
    }

    print(f"Saving subsystem coherence summary to {out_path}...")
    with out_path.open("w") as f:
        json.dump(summary, f, indent=2)

    print("Done.")


if __name__ == "__main__":
    main()
