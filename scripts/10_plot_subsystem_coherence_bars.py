#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""10_plot_subsystem_coherence_bars.py

Plot Demand / Recycling / Modulators subsystem coherence as a bar chart,
using the output of 08_compute_global_rhi_v1.py.

Input:
    data_processed/global_rhi_v1.json

Output:
    figures/subsystem_coherence_bars.png
"""

from pathlib import Path
import json
import matplotlib.pyplot as plt


def main():
    summary_path = Path("data_processed") / "global_rhi_v1.json"
    with summary_path.open() as f:
        summary = json.load(f)

    coh = summary["coherence"]
    labels = ["Demand", "Recycling", "Modulators"]
    values = [coh["Demand"], coh["Recycling"], coh["Modulators"]]

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(labels, values)

    ax.set_ylabel("Subsystem coherence\n(dominant eigenvalue / matrix size)")
    ax.set_title("Subsystem Coherence: Demand vs Recycling vs Modulators")

    for i, v in enumerate(values):
        ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)

    outdir = Path("figures")
    outdir.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(outdir / "subsystem_coherence_bars.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
