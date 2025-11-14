"""
02_prepare_hpa.py

Prepare Human Protein Atlas (HPA) gene/protein annotations for the
Redox Harmony Index (RHI v1) pipeline.

This script performs:

1. Load HPA RNA tissue data (TSV), which contains per-tissue expression
   values (e.g., NX) for each gene.
2. Load HPA subcellular location data, which annotates each gene with
   main / additional locations.
3. Summarize RNA expression per gene (mean NX across tissues) and
   combine location fields into a single, human-readable string.
4. Produce a tidy annotation table suitable for integration with GTEx
   and Reactome.

Output:
    data_processed/hpa_gene_annotations.tsv
"""

import argparse
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------------
# Helper: Load HPA RNA tissue data
# ---------------------------------------------------------------
def load_hpa_rna(path: Path) -> pd.DataFrame:
    """
    Load HPA RNA tissue expression data.

    Expected columns (official HPA download may include):
      - Gene
      - Gene name
      - Tissue
      - NX            (normalized expression)
      - ...           (other metadata columns)

    The script renames:
      Gene      -> gene_symbol
      Gene name -> gene_name
    """
    df = pd.read_csv(path, sep="\t")
    col_map = {}
    if "Gene" in df.columns:
        col_map["Gene"] = "gene_symbol"
    if "Gene name" in df.columns:
        col_map["Gene name"] = "gene_name"
    df = df.rename(columns=col_map)

    if "gene_symbol" not in df.columns:
        raise ValueError("Could not identify a gene symbol column in HPA RNA data.")

    if "gene_name" not in df.columns:
        fallback_candidates = [
            "Gene description",  # present in proteinatlas.tsv downloads
            "gene_symbol",       # safest fallback: reuse gene symbol
        ]
        for candidate in fallback_candidates:
            if candidate in df.columns:
                df["gene_name"] = df[candidate]
                break
        else:
            raise ValueError(
                "Could not identify a gene name column in HPA RNA data. "
                "Tried columns: Gene name, Gene description."
            )

    return df


def summarize_rna(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute expression summaries per gene.

    By default, this computes the mean NX across all tissues for each
    gene, which provides a simple, robust scalar feature per gene.

    If NX is absent, it falls back to a unique list of genes with
    a missing nx_mean value.
    """
    # Ensure we have gene_symbol / gene_name
    for col in ["gene_symbol", "gene_name"]:
        if col not in df.columns:
            raise ValueError(f"Expected column '{col}' in HPA RNA data.")

    if "NX" in df.columns:
        summary = (
            df.groupby(["gene_symbol", "gene_name"], as_index=False)["NX"]
            .mean()
            .rename(columns={"NX": "nx_mean"})
        )
    else:
        # Fallback if NX is missing: unique genes with NaN for nx_mean
        summary = df[["gene_symbol", "gene_name"]].drop_duplicates()
        summary["nx_mean"] = pd.NA

    return summary


# ---------------------------------------------------------------
# Helper: Load HPA subcellular location data
# ---------------------------------------------------------------
def load_subcellular(path: Path) -> pd.DataFrame:
    """
    Load HPA subcellular location data.

    Expected columns (as in HPA downloads) may include:
      - Gene
      - Gene name
      - Main location
      - Additional location 1
      - Additional location 2
      - ...

    The script:
      - renames Gene      -> gene_symbol
      - renames Gene name -> gene_name
      - combines location columns into a single 'all_locations' string.
    """
    df = pd.read_csv(path, sep="\t")
    col_map = {}
    if "Gene" in df.columns:
        col_map["Gene"] = "gene_symbol"
    if "Gene name" in df.columns:
        col_map["Gene name"] = "gene_name"
    df = df.rename(columns=col_map)

    if "gene_symbol" not in df.columns and "gene_name" in df.columns:
        df["gene_symbol"] = df["gene_name"]

    if "gene_name" not in df.columns:
        fallback_candidates = [
            "Gene description",
            "gene_symbol",
        ]
        for candidate in fallback_candidates:
            if candidate in df.columns:
                df["gene_name"] = df[candidate]
                break
        else:
            raise ValueError(
                "Could not identify a gene name column in HPA subcellular data. "
                "Tried columns: Gene name, Gene description."
            )

    symbol_series = df["gene_symbol"].astype(str)
    if symbol_series.str.startswith("ENS", na=False).all() and "gene_name" in df.columns:
        df["ensembl_id"] = df["gene_symbol"]
        df["gene_symbol"] = df["gene_name"]

    # Identify columns that describe locations
    location_cols = [c for c in df.columns if "location" in c.lower() or "Location" in c]
    if not location_cols:
        # If no explicit location columns, create an empty column
        df["all_locations"] = ""
    else:
        # Convert to string and join with semicolons
        df["all_locations"] = (
            df[location_cols]
            .astype(str)
            .replace({"nan": "", "None": ""})
            .agg(";".join, axis=1)
            .str.replace(r";{2,}", ";", regex=True)
            .str.strip(";")
        )

    # Return one row per gene_symbol / gene_name with consolidated locations
    df_locations = df[["gene_symbol", "gene_name", "all_locations"]].copy()

    def collapse_locations(series: pd.Series) -> str:
        ordered_unique = []
        seen = set()
        for value in series.dropna():
            for loc in str(value).split(";"):
                loc = loc.strip()
                if loc and loc not in seen:
                    seen.add(loc)
                    ordered_unique.append(loc)
        return ";".join(ordered_unique)

    df_out = (
        df_locations.groupby(["gene_symbol", "gene_name"], as_index=False)["all_locations"]
        .agg(collapse_locations)
    )
    return df_out


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Prepare HPA annotations for RHI v1.")
    parser.add_argument(
        "--rna",
        type=str,
        default="data_raw/hpa_rna_tissue.tsv",
        help="Path to HPA RNA tissue data (TSV).",
    )
    parser.add_argument(
        "--subcellular",
        type=str,
        default="data_raw/hpa_subcellular_location.tsv",
        help="Path to HPA subcellular location data (TSV).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="data_processed/hpa_gene_annotations.tsv",
        help="Output path for HPA gene annotation table.",
    )
    args = parser.parse_args()

    rna_path = Path(args.rna)
    sub_path = Path(args.subcellular)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading HPA RNA tissue data from {rna_path} …")
    rna = load_hpa_rna(rna_path)
    rna_summary = summarize_rna(rna)

    print(f"Loading HPA subcellular location data from {sub_path} …")
    sub = load_subcellular(sub_path)

    print("Merging RNA summaries with subcellular locations …")
    merged = rna_summary.merge(
        sub,
        on=["gene_symbol", "gene_name"],
        how="left",
        validate="m:1",
    )

    print(f"Saving HPA gene annotations to {out_path} …")
    merged.to_csv(out_path, sep="\t", index=False)

    print("Done. Output written to data_processed/hpa_gene_annotations.tsv")


if __name__ == "__main__":
    main()
