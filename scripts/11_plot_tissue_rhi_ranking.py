#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""11_plot_tissue_rhi_ranking.py

Plot a horizontal bar chart of per-tissue Redox Harmony Index (RHI),
using the output of 07_compute_tissue_level_rhi.py.

Input:
    data_processed/tissue_rhi.tsv

Output:
    figures/tissue_rhi_ranking.png
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def main():
    infile = Path("data_processed") / "tissue_rhi.tsv"
    df = pd.read_csv(infile, sep="\t")

    if "RHI_legacy" not in df.columns:
        raise ValueError("Expected column 'RHI_legacy' in tissue_rhi.tsv.")

    # sort tissues from low to high RHI
    df_sorted = df.sort_values("RHI_legacy", ascending=True)
    tissues = df_sorted["tissue"]
    values = df_sorted["RHI_legacy"]

    fig, ax = plt.subplots(figsize=(6, 10))
    ax.barh(tissues, values)
    ax.set_xlabel("RHI (legacy weights)")
    ax.set_title("Per-tissue Redox Harmony Index (RHI v1)")

    outdir = Path("figures")
    outdir.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(outdir / "tissue_rhi_ranking.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
