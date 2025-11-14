"""
04_merge_resources.py

Merge GTEx-derived tissue expression with HPA gene annotations
for the Redox Harmony Index (RHI v1) pipeline.

This script performs the first explicit integration step between
transcript-level GTEx information and protein-level HPA metadata.

Inputs
------
1. GTEx tissue × gene Z-score matrix:
       data_processed/gtex_tissue_zscores.tsv

   Produced by 01_prepare_gtex.py. Expected structure:
       - index: (ensembl_id, gene_symbol)
       - columns: tissue names
       - values: Z-scored log2(TPM+1)

2. HPA gene annotations:
       data_processed/hpa_gene_annotations.tsv

   Produced by 02_prepare_hpa.py. Expected columns include:
       - gene_symbol
       - gene_name
       - nx_mean          (mean NX across tissues)
       - all_locations    (semicolon-separated subcellular locations)

Outputs
-------
A tidy, long-format table:

    data_processed/gtex_hpa_long.tsv

with columns:
    - ensembl_id
    - gene_symbol
    - gene_name
    - tissue
    - gtex_zscore
    - nx_mean
    - all_locations

This representation makes subsequent filtering (e.g., redox gene sets),
subsystem assignment, and Reactome-based pathway annotation explicit and
transparent.

Note
----
Reactome integration (via UniProt2Reactome) is handled in downstream steps
where specific redox gene sets are mapped to pathways. Here we focus on
producing a clean, auditable link between GTEx expression and HPA metadata.
"""

import argparse
from pathlib import Path

import pandas as pd


def load_gtex_zscores(path: Path) -> pd.DataFrame:
    """
    Load the GTEx tissue × gene Z-score matrix.

    Returns a long-format DataFrame with columns:
        ensembl_id, gene_symbol, tissue, gtex_zscore
    """
    df = pd.read_csv(path, sep="\t", index_col=[0, 1])
    df.index.set_names(["ensembl_id", "gene_symbol"], inplace=True)

    # Convert from wide (genes × tissues) to long
    long_df = (
        df.stack()
        .reset_index()
        .rename(columns={0: "gtex_zscore", "level_2": "tissue"})
    )
    # After reset_index, columns are: ensembl_id, gene_symbol, tissue, gtex_zscore
    return long_df


def load_hpa_annotations(path: Path) -> pd.DataFrame:
    """
    Load HPA gene annotations and keep expected columns.
    """
    df = pd.read_csv(path, sep="\t")
    expected = ["gene_symbol", "gene_name", "nx_mean", "all_locations"]
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(
            f"HPA annotations are missing expected columns: {missing}. "
            "Please confirm 02_prepare_hpa.py completed successfully."
        )
    return df[expected]


def merge_gtex_hpa(gtex_long: pd.DataFrame, hpa: pd.DataFrame) -> pd.DataFrame:
    """
    Merge long-format GTEx Z-scores with HPA annotations on gene_symbol.
    """
    merged = gtex_long.merge(
        hpa,
        on="gene_symbol",
        how="left",
        validate="m:1",  # many tissues per gene, one HPA row per gene
    )
    return merged


def main():
    parser = argparse.ArgumentParser(
        description="Merge GTEx Z-scores with HPA annotations into a tidy long table."
    )
    parser.add_argument(
        "--gtex-zscores",
        type=str,
        default="data_processed/gtex_tissue_zscores.tsv",
        help="Path to GTEx tissue × gene Z-score matrix.",
    )
    parser.add_argument(
        "--hpa-annotations",
        type=str,
        default="data_processed/hpa_gene_annotations.tsv",
        help="Path to HPA gene annotation table.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="data_processed/gtex_hpa_long.tsv",
        help="Output path for merged long-format table.",
    )
    args = parser.parse_args()

    gtex_path = Path(args.gtex_zscores)
    hpa_path = Path(args.hpa_annotations)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading GTEx Z-scores from {gtex_path} …")
    gtex_long = load_gtex_zscores(gtex_path)

    print(f"Loading HPA annotations from {hpa_path} …")
    hpa = load_hpa_annotations(hpa_path)

    print("Merging GTEx and HPA on gene_symbol …")
    merged = merge_gtex_hpa(gtex_long, hpa)

    print(f"Saving merged table to {out_path} …")
    merged.to_csv(out_path, sep="\t", index=False)

    print("Done. Output written to data_processed/gtex_hpa_long.tsv")


if __name__ == "__main__":
    main()
