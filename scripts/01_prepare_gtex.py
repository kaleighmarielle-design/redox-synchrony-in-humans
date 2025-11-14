"""
01_prepare_gtex.py

Prepare the GTEx v8 tissue × gene expression matrix for the Redox Harmony Index (RHI v1).

This script performs:

1. Load GTEx v8 gene TPM GCT file.
2. Load sample attributes to map each sample → tissue (SMTSD).
3. Compute median TPM per gene per tissue.
4. Apply log2(TPM + 1).
5. Apply gene-wise Z-score across tissues.
6. Save a clean gene × tissue matrix for downstream steps.

Output:
    data_processed/gtex_tissue_zscores.tsv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm


# ---------------------------------------------------------------
# Helper: Load GCT (GTEx TPM)
# ---------------------------------------------------------------
def load_gtex_tpm(gct_path: Path) -> pd.DataFrame:
    """
    Load GTEx v8 gene TPM file in GCT format.

    GTEx GCT format:
      - First line: version (e.g., '#1.2')
      - Second line: dimensions (n_rows  n_cols)
      - Third line: header containing 'Name', 'Description', and sample IDs.

    We skip the first two lines and treat the third as the header.
    Returns a DataFrame indexed by (ensembl_id, gene_symbol)
    with sample IDs as columns.
    """
    df = pd.read_csv(
        gct_path,
        sep="\t",
        skiprows=2,      # skip version + dimension lines
        low_memory=False
    )
    df = df.rename(columns={"Name": "ensembl_id", "Description": "gene_symbol"})
    df.set_index(["ensembl_id", "gene_symbol"], inplace=True)
    return df


# ---------------------------------------------------------------
# Helper: Load sample attributes
# ---------------------------------------------------------------
def load_sample_attributes(path: Path) -> pd.DataFrame:
    """Load GTEx sample attributes and return SAMPID + SMTSD."""
    df = pd.read_csv(path, sep="\t", low_memory=False)
    return df[["SAMPID", "SMTSD"]].dropna()


# ---------------------------------------------------------------
# Compute tissue medians
# ---------------------------------------------------------------
def compute_tissue_medians(tpm: pd.DataFrame, attrs: pd.DataFrame) -> pd.DataFrame:
    sample_to_tissue = attrs.set_index("SAMPID")["SMTSD"].to_dict()
    common_samples = [s for s in tpm.columns if s in sample_to_tissue]

    if not common_samples:
        raise ValueError("No overlapping sample IDs between TPM matrix and sample attributes.")

    tpm = tpm[common_samples]
    tissues = sorted(set(sample_to_tissue[s] for s in common_samples))
    medians = {}

    for tissue in tqdm(tissues, desc="Computing median TPM per tissue"):
        tsamps = [s for s in common_samples if sample_to_tissue[s] == tissue]
        if tsamps:
            medians[tissue] = tpm[tsamps].median(axis=1)

    med_df = pd.DataFrame(medians)
    med_df.index.set_names(["ensembl_id", "gene_symbol"], inplace=True)
    return med_df


# ---------------------------------------------------------------
# Log2 + Z-score
# ---------------------------------------------------------------
def log2_and_zscore(med_df: pd.DataFrame) -> pd.DataFrame:
    log_df = np.log2(med_df + 1.0)
    means = log_df.mean(axis=1)
    stds = log_df.std(axis=1, ddof=1).replace(0, np.nan)
    z = log_df.sub(means, axis=0).div(stds, axis=0).fillna(0.0)
    return z


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Prepare GTEx v8 tissue × gene Z-score matrix.")
    parser.add_argument(
        "--gct",
        type=str,
        default="data_raw/GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_tpm.gct.gz",
        help="Path to GTEx v8 gene TPM GCT file",
    )
    parser.add_argument(
        "--sample-attrs",
        type=str,
        default="data_raw/GTEx_Analysis_v8_Annotations_SampleAttributesDS.txt",
        help="Path to GTEx v8 sample attributes file",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="data_processed/gtex_tissue_zscores.tsv",
        help="Output path for gene × tissue Z-score matrix",
    )
    args = parser.parse_args()

    gct_path = Path(args.gct)
    attrs_path = Path(args.sample_attrs)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading GTEx TPM from {gct_path} …")
    tpm = load_gtex_tpm(gct_path)

    print(f"Loading sample attributes from {attrs_path} …")
    attrs = load_sample_attributes(attrs_path)

    print("Computing tissue medians …")
    med_df = compute_tissue_medians(tpm, attrs)

    print("Applying log2(TPM + 1) and gene-wise Z-scoring …")
    z_df = log2_and_zscore(med_df)

    print(f"Saving processed matrix to {out_path} …")
    z_df.to_csv(out_path, sep="\t")

    print("Done. Output written to data_processed/gtex_tissue_zscores.tsv")


if __name__ == "__main__":
    main()
