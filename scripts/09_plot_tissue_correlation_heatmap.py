#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""09_plot_tissue_correlation_heatmap.py

Create a tissue×tissue Spearman correlation heatmap from the
integrated GTEx+HPA table.

Input:
    data_processed/gtex_hpa_long.tsv

Output:
    figures/tissue_correlation_heatmap.png
"""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_long(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    df["gene_symbol"] = df["gene_symbol"].astype(str).str.upper()
    df["tissue"] = df["tissue"].astype(str)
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
        raise ValueError("No numeric expression column found in gtex_hpa_long.tsv.")
    return numeric[0]


def main():
    infile = Path("data_processed") / "gtex_hpa_long.tsv"
    df = load_long(infile)
    expr_col = detect_expression_column(df)

    # tissue × gene matrix (use mean to handle duplicates)
    mat = df.pivot_table(
        index="tissue",
        columns="gene_symbol",
        values=expr_col,
        aggfunc="mean",
    )
    mat = mat.dropna(axis=1, how="all").dropna(axis=0, how="all")

    # tissue × tissue Spearman correlation
    corr = mat.T.corr(method="spearman")
    tissues = corr.index.to_list()

    fig, ax = plt.subplots(figsize=(10, 10))
    im = ax.imshow(corr.to_numpy(), vmin=-1, vmax=1)

    ax.set_xticks(range(len(tissues)))
    ax.set_xticklabels(tissues, rotation=90, fontsize=6)
    ax.set_yticks(range(len(tissues)))
    ax.set_yticklabels(tissues, fontsize=6)

    ax.set_title("Systemic Redox Synchrony — Tissue×Tissue Correlation Matrix")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Spearman ρ (tissue × tissue)")

    outdir = Path("figures")
    outdir.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(outdir / "tissue_correlation_heatmap.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
