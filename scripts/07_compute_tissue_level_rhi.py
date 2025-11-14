#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
07_compute_tissue_level_rhi.py

Purpose:
--------
Compute per-tissue Redox Harmony Index (RHI v1) scores using transparent,
deterministic computational steps corresponding to the Methods section.

Inputs:
    data_processed/gtex_hpa_long.tsv

Outputs:
    data_processed/tissue_rhi.tsv
    data_processed/tissue_rhi.json
"""

import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def get_redox_gene_panel():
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

def load_long_table(path):
    df = pd.read_csv(path, sep="\t")
    df["gene_symbol"] = df["gene_symbol"].astype(str).str.upper()
    df["tissue"] = df["tissue"].astype(str)
    return df

def detect_expression_column(df):
    ignore = {
        "gene_symbol",
        "tissue",
        "subsystem",
        "ensembl_id",
        "gene_name",
        "nx_mean",
        "all_locations",
    }
    numeric = [c for c in df.columns if c not in ignore and pd.api.types.is_numeric_dtype(df[c])]
    if len(numeric)==0:
        raise ValueError("No numeric expression column found.")
    return numeric[0]

def subsystem_pc1(df_long, expr_col, subsystem):
    sub=df_long[df_long["subsystem"]==subsystem].copy()
    if sub.empty:
        raise ValueError(f"No genes for subsystem {subsystem}")
    mat=sub.pivot(index="gene_symbol",columns="tissue",values=expr_col)
    mat=mat.dropna(axis=0,how="all").dropna(axis=1,how="all")
    if mat.shape[0]<2 or mat.shape[1]<2:
        raise ValueError("Insufficient matrix size")
    corr=mat.corr(method="spearman")
    eigvals,eigvecs=np.linalg.eigh(corr.to_numpy())
    pc1=eigvecs[:,-1]
    if pc1.mean()<0: pc1=-pc1
    scores=pd.Series(pc1,index=corr.index,name=subsystem)
    scores=(scores-scores.mean())/scores.std(ddof=1)
    return scores

def orthogonalize(D,R,M):
    common=D.index.intersection(R.index).intersection(M.index)
    D=D.loc[common]; R=R.loc[common]; M=M.loc[common]
    X_R=np.column_stack([np.ones(len(common)),D.to_numpy()])
    beta_R,residuals,rank,singular=np.linalg.lstsq(X_R,R.to_numpy(),rcond=None)
    R_res_values=R.to_numpy() - (X_R @ beta_R)
    R_res=pd.Series(R_res_values, index=common, name="Recycling_resid")
    X_M=np.column_stack([np.ones(len(common)),D.to_numpy(),R_res_values])
    beta_M,residuals_m,rank_m,singular_m=np.linalg.lstsq(X_M,M.to_numpy(),rcond=None)
    M_res_values=M.to_numpy() - (X_M @ beta_M)
    M_res=pd.Series(M_res_values, index=common, name="Modulators_resid")
    return D,R_res,M_res

def compute_rhi(D,R_res,M_res):
    return 0.30*D + 0.50*R_res + 0.20*M_res

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--infile",default="data_processed/gtex_hpa_long.tsv")
    parser.add_argument("--out-tsv",default="data_processed/tissue_rhi.tsv")
    parser.add_argument("--out-json",default="data_processed/tissue_rhi.json")
    args=parser.parse_args()

    df=load_long_table(args.infile)
    panel=get_redox_gene_panel()
    df=df.merge(panel,on="gene_symbol",how="inner")
    if df.empty:
        raise ValueError("No overlap between GTEx/HPA table and redox gene panel.")

    expr_col=detect_expression_column(df)

    D=subsystem_pc1(df,expr_col,"Demand")
    R=subsystem_pc1(df,expr_col,"Recycling")
    M=subsystem_pc1(df,expr_col,"Modulators")

    D_aligned,R_res,M_res=orthogonalize(D,R,M)
    RHI=compute_rhi(D_aligned,R_res,M_res); RHI.name="RHI_legacy"

    out=pd.DataFrame({
        "Demand_PC1_z":D_aligned,
        "Recycling_PC1_z":R.loc[D_aligned.index],
        "Modulators_PC1_z":M.loc[D_aligned.index],
        "Recycling_resid":R_res.loc[D_aligned.index],
        "Modulators_resid":M_res.loc[D_aligned.index],
        "RHI_legacy":RHI.loc[D_aligned.index]
    })
    out=out.reset_index().rename(columns={"index":"tissue"})
    out=out.sort_values("RHI_legacy",ascending=False)

    Path(args.out_tsv).parent.mkdir(parents=True,exist_ok=True)
    out.to_csv(args.out_tsv,sep="\t",index=False)

    summary={
        "RHI_legacy":dict(zip(out["tissue"],out["RHI_legacy"])),
        "weights":{"Demand":0.30,"Recycling":0.50,"Modulators":0.20},
        "expression_column":expr_col
    }
    with open(args.out_json,"w") as f: json.dump(summary,f,indent=2)

if __name__=="__main__":
    main()
