"""
03_prepare_reactome.py

Prepare Reactome pathway membership and hierarchy tables for the
Redox Harmony Index (RHI v1) pipeline.

This script assumes the standard Reactome flat files:

- UniProt2Reactome.txt
- ReactomePathways.txt
- ReactomePathwaysRelation.txt

and performs the following steps:

1. Load UniProt2Reactome.txt and keep only Homo sapiens entries.
2. Produce a tidy mapping:
       uniprot_id, pathway_id, pathway_name
   suitable for later integration with gene- or protein-level tables.
3. Load ReactomePathways.txt and ReactomePathwaysRelation.txt to
   construct a simple parent–child pathway hierarchy:
       parent_id, parent_name, child_id, child_name
4. Save both outputs as TSV files in data_processed/.

Outputs:
    data_processed/reactome_pathway2uniprot.tsv
    data_processed/reactome_pathway_hierarchy.tsv
"""

import argparse
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------------
# Load UniProt2Reactome mapping
# ---------------------------------------------------------------
def load_uniprot2reactome(path: Path) -> pd.DataFrame:
    """
    Load UniProt2Reactome.txt.

    Expected default Reactome format (tab-separated, no header):
        UniProt  ReactomeID  URL  PathwayName  Evidence  Species

    This function:
      - assigns column names
      - keeps only Homo sapiens
      - returns a DataFrame with:
            uniprot_id, pathway_id, pathway_name
    """
    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["uniprot_id", "pathway_id", "url", "pathway_name", "evidence", "species"],
    )
    df = df[df["species"] == "Homo sapiens"].copy()
    df = df[["uniprot_id", "pathway_id", "pathway_name"]].drop_duplicates()
    return df


# ---------------------------------------------------------------
# Load Reactome pathway definitions
# ---------------------------------------------------------------
def load_pathways(path: Path) -> pd.DataFrame:
    """
    Load ReactomePathways.txt.

    Expected columns (tab-separated, no header):
        PathwayID   PathwayName   Species

    Returns only Homo sapiens rows.
    """
    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["pathway_id", "pathway_name", "species"],
    )
    df = df[df["species"] == "Homo sapiens"].copy()
    df = df[["pathway_id", "pathway_name"]].drop_duplicates()
    return df


def load_pathway_relations(path: Path) -> pd.DataFrame:
    """
    Load ReactomePathwaysRelation.txt.

    Expected columns (tab-separated, no header):
        ParentID  ChildID
    """
    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["parent_id", "child_id"],
    )
    return df


# ---------------------------------------------------------------
# Build hierarchy table
# ---------------------------------------------------------------
def build_hierarchy(pathways: pd.DataFrame, relations: pd.DataFrame) -> pd.DataFrame:
    """
    Combine pathway definitions and parent–child relationships into a
    simple hierarchy table with names.

    Returns a DataFrame with:
        parent_id, parent_name, child_id, child_name
    """
    # Merge to get parent and child names
    parent = relations.merge(
        pathways.rename(columns={"pathway_id": "parent_id", "pathway_name": "parent_name"}),
        on="parent_id",
        how="left",
    )
    both = parent.merge(
        pathways.rename(columns={"pathway_id": "child_id", "pathway_name": "child_name"}),
        on="child_id",
        how="left",
    )

    # Drop rows with no names (non-human relationships etc.)
    both = both.dropna(subset=["child_name"])
    both = both[["parent_id", "parent_name", "child_id", "child_name"]].drop_duplicates()
    return both


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Prepare Reactome tables for RHI v1.")
    parser.add_argument(
        "--uniprot2reactome",
        type=str,
        default="data_raw/UniProt2Reactome.txt",
        help="Path to UniProt2Reactome.txt",
    )
    parser.add_argument(
        "--pathways",
        type=str,
        default="data_raw/ReactomePathways.txt",
        help="Path to ReactomePathways.txt",
    )
    parser.add_argument(
        "--relations",
        type=str,
        default="data_raw/ReactomePathwaysRelation.txt",
        help="Path to ReactomePathwaysRelation.txt",
    )
    parser.add_argument(
        "--out-mapping",
        type=str,
        default="data_processed/reactome_pathway2uniprot.tsv",
        help="Output path for UniProt-to-pathway mapping.",
    )
    parser.add_argument(
        "--out-hierarchy",
        type=str,
        default="data_processed/reactome_pathway_hierarchy.tsv",
        help="Output path for parent–child pathway hierarchy.",
    )
    args = parser.parse_args()

    u2r_path = Path(args.uniprot2reactome)
    pw_path = Path(args.pathways)
    rel_path = Path(args.relations)

    out_map = Path(args.out_mapping)
    out_hier = Path(args.out_hierarchy)
    out_map.parent.mkdir(parents=True, exist_ok=True)
    out_hier.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading UniProt2Reactome mapping from {u2r_path} …")
    u2r = load_uniprot2reactome(u2r_path)

    print(f"Loading Reactome pathways from {pw_path} …")
    pathways = load_pathways(pw_path)

    print(f"Loading Reactome pathway relationships from {rel_path} …")
    relations = load_pathway_relations(rel_path)

    print("Building pathway hierarchy …")
    hierarchy = build_hierarchy(pathways, relations)

    print(f"Saving UniProt-to-pathway mapping to {out_map} …")
    u2r.to_csv(out_map, sep="\t", index=False)

    print(f"Saving pathway hierarchy to {out_hier} …")
    hierarchy.to_csv(out_hier, sep="\t", index=False)

    print("Done. Outputs written to data_processed/reactome_pathway2uniprot.tsv "
          "and data_processed/reactome_pathway_hierarchy.tsv")


if __name__ == "__main__":
    main()
