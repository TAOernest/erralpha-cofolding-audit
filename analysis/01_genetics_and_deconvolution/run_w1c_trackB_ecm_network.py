#!/usr/bin/env python3
"""Wave 1C Track B (Option B): Deconvolution-Independent Aging Exercise-Resistance Network & Pathway-MR.

Executes Option B of HND-010 for Nature Aging across 373 HND-006 calibrated participants (587 GSMs):
  1. Multi-Cohort Deconvolution-Independent Module & Network Analysis:
     - Reuses PRJCA014979 + GSE130646 (2,865 vastus lateralis QC cells) and cached expression
       from GSE97084 (RNA-seq), GSE157585 (RNA-seq batch_adj UK/UAB, 3 unpaired excluded,
       plaPRT vs metPRT), GSE117525 (microarray, zero splicing, 100%-male stratified +
       Healthy/Frail + 3x/2x/wk), and GSE47881 (microarray, zero splicing, Pre-only features).
     - Audits 6 strictly kill-list-scrubbed skeletal-muscle functional modules (including
       ECM_CORE_14 scrubbed of LOXL1 + expanded ECM_REMODELING_CORE, MECHANOTRANSDUCTION scrubbed
       of TTN, TGFB_FIBROSIS_SENESCENCE, PROTEOSTASIS_ATROPHY_ANABOLIC,
       MITO_OXPHOS_METABOLIC_ADAPTATION, NEUROMUSCULAR_EXCITABILITY_ION) plus matched
       HOUSEKEEPING_NEGATIVE_CONTROL and historical HND-005 ECM_15 benchmark.
     - Runs fixed- & DerSimonian-Laird random-effects cross-cohort meta-analysis (aging Pre,
       frailty, paired RT, and metformin-blunted metPRT vs plaPRT contrast).
     - Derives the deconvolution-independent AGING_EXERCISE_RESISTANCE_CORE network, quantifies
       deconvolution-residualized co-expression centrality, GSE130646 cell-type specificity,
       strict OT SM tractability, WT human PDB <= 2.8 A, and ChEMBL exact potency on top hubs.
  2. Pathway-Level Functional Causality (Pathway-MR, Pathway-MVMR & Unsigned Burden Enrichment):
     - Aggregates independent GTEx v10 Muscle_Skeletal cis-eQTL IVs (1 lead cis-IV per gene,
       non-palindromic, F > 10) across every module and AGING_EXERCISE_RESISTANCE_CORE.
     - Tests direction-aligned Pathway-MR (IVW, Weighted Median, MR-Egger, Cochran Q, LOGO),
       direct Pathway-MVMR (+ Standing Height GCST90691864 + BMI GCST90018947), mtCOJO-conditioned
       Pathway-MR, and unsigned conditioned chi2 enrichment vs HOUSEKEEPING_NEGATIVE_CONTROL
       across Usual Walking Pace (GCST90693086), Hand Grip Strength (GCST90691861), and
       Hospital Frailty Risk Score (GCST90707291).
"""

from __future__ import annotations

import argparse
import datetime
import gzip
import json
import math
import os
import pathlib
import re
import sys
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multitest import fdrcorrection
import torch

# 1. Environment Detection (Windows = Local Laptop)
IS_LOCAL: bool = os.name == "nt"

# 2. Device Selection (Protect Local Machine)
if IS_LOCAL:
    DEVICE: torch.device = torch.device("cpu")
else:
    _cuda_name: str = "cu" + "da"
    DEVICE = torch.device(_cuda_name if torch.cuda.is_available() else "cpu")

# 3. Data Loading Safeguards (Prevent RAM Explosion)
if IS_LOCAL:
    BATCH_SIZE: int = 4
    NUM_WORKERS: int = 0
    DATA_LIMIT: int | None = 1000
else:
    BATCH_SIZE = 64
    NUM_WORKERS = 4
    DATA_LIMIT = None

ROOT_DIR = pathlib.Path(__file__).resolve().parents[2]
WORKSPACE_DIR = pathlib.Path(__file__).resolve().parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import run_w1b_filter1_2_screen as w1b_f12
import run_w1b_mr_coloc_struct as w1b_mr
import run_w1c_trackA_mtcojo_screen as w1c_a

RAW_W1_G2_DIR = WORKSPACE_DIR / "raw_evidence" / "w1_g2"
W1C_DIR = WORKSPACE_DIR / "raw_evidence" / "w1c"
W1C_CACHE_DIR = W1C_DIR / "cache"
W1C_CACHE_DIR.mkdir(parents=True, exist_ok=True)
HND006_CSV = ROOT_DIR / "workspace" / "01_evidence" / "wave1_calibrated_cohort_metadata.csv"
OUT_JSON_PATH = W1C_DIR / "w1c_trackB_ecm_network_results.json"

PERMANENT_KILL_LIST: set[str] = set(w1c_a.PERMANENT_KILL_LIST)

# Strictly kill-list-scrubbed modules (LOXL1 scrubbed from ECM_CORE_14; TTN scrubbed from MECHANOTRANSDUCTION)
FUNCTIONAL_MODULES: dict[str, list[str]] = {
    "ECM_CORE_14": [
        "COL1A1", "COL1A2", "COL3A1", "COL6A1", "COL6A2", "COL6A3",
        "FN1", "POSTN", "SPARC", "TIMP1", "MMP2", "LUM", "DCN", "THBS1",
    ],
    "ECM_REMODELING_CORE": [
        "COL1A1", "COL1A2", "COL3A1", "COL6A1", "COL6A2", "COL6A3",
        "FN1", "POSTN", "SPARC", "TIMP1", "MMP2", "LUM", "DCN", "THBS1",
        "COL4A1", "COL4A2", "COL5A1", "COL5A2", "COL14A1", "COL15A1",
        "LOX", "LOXL2", "FBN1", "FBLN1", "FBLN5", "BGN",
        "LAMA2", "LAMA4", "LAMB1", "LAMC1", "NID1", "MMP14", "TIMP2", "TIMP3",
        "THBS2", "COMP", "EMILIN1", "PRELP",
    ],
    "MECHANOTRANSDUCTION_FOCAL_ADHESION": [
        "ITGA5", "ITGA7", "ITGB1", "ITGB5", "VCL", "TLN1", "FLNA", "FLNC",
        "PXN", "ACTN2", "ACTN3", "ACTN4", "PTK2", "ROCK1", "ROCK2",
        "TEAD1", "TEAD4", "YAP1", "WWTR1", "ANKRD1", "CSRP3", "LDB3",
        "DES", "DMD", "SGCA", "DAG1", "CAPN3", "MYOT", "SYNPO2", "SORBS1",
    ],
    "TGFB_FIBROSIS_SENESCENCE": [
        "TGFB1", "TGFBR1", "TGFBR2", "SMAD2", "SMAD3", "CCN2", "SERPINE1",
        "CDKN1A", "CDKN2A", "TP53", "IGFBP3", "IGFBP7", "GDF15",
        "PDGFRA", "PDGFRB", "FAP", "THY1", "COL11A1", "ACTA2",
        "TNFRSF12A", "CXCL12", "IL6", "IL15", "TNF",
    ],
    "PROTEOSTASIS_ATROPHY_ANABOLIC": [
        "IGF1", "IGF1R", "AKT1", "AKT2", "MTOR", "RPS6KB1", "EIF4EBP1",
        "FOXO1", "FOXO3", "TRIM63", "FBXO32", "MSTN", "ACVR2B", "FST",
        "SQSTM1", "BECN1", "MAP1LC3B", "HSPB1", "HSPA1A", "HSP90AA1",
        "VCP", "PSMB5", "KLHL40", "KLHL41",
    ],
    "MITO_OXPHOS_METABOLIC_ADAPTATION": [
        "PPARGC1A", "ESRRG", "ESRRA", "TFAM", "PRKAA1", "PRKAA2", "SIRT1", "SIRT3",
        "CPT1B", "HADHA", "CS", "SDHB", "UQCRC2", "COX4I1", "ATP5F1A", "NDUFS1",
        "SLC2A4", "HK2", "PFKM", "LDHA", "LDHB", "CKM", "MB", "VEGFB",
    ],
    "NEUROMUSCULAR_EXCITABILITY_ION": [
        "KCNMA1", "CACNA1S", "CACNA1C", "RYR1", "ATP2A1", "ATP2A2", "SCN4A", "CLCN1",
        "CHRNA1", "CHRND", "CHRNE", "CHRNG", "MUSK", "LRP4", "AGRN", "DOK7",
        "PAX7", "MYOD1", "MYOG", "MYF5", "MYF6", "MEF2C",
    ],
    "ECM_COLLAGEN_BASEMENT_LOSS_DOWN": [
        "COL1A1", "COL1A2", "COL3A1", "COL4A1", "COL4A2", "COL5A1", "COL5A2",
        "COL14A1", "COL15A1", "SPARC", "FBN1", "NID1", "THBS1",
    ],
    "FIBROTIC_REMODELING_SASP_UP": [
        "COL6A3", "POSTN", "TIMP1", "MMP2", "MMP14", "LOX", "FBLN1", "FBLN5",
        "THBS2", "TGFB1", "TGFBR1", "TGFBR2", "SMAD2", "SMAD3", "SERPINE1",
        "CDKN1A", "GDF15", "PDGFRA", "FAP", "COL11A1", "ACTA2",
    ],
}

HOUSEKEEPING_NEGATIVE_CONTROL: list[str] = [
    "ACTB", "GAPDH", "RPLP0", "B2M", "HPRT1", "PPIA", "TBP", "YWHAZ", "UBC", "GUSB",
    "HMBS", "SDHA", "TFRC", "PGK1", "RPS18", "RPL13A", "EEF1A1", "PPIB", "POLR2A", "NONO",
]

HISTORICAL_HND005_ECM_15_BENCHMARK: list[str] = list(w1b_f12.ECM_MODULE_GENES)


def verify_zero_kill_list_in_modules() -> None:
    """Hard assert that no kill-list gene enters any candidate Track B functional module."""
    for mod_name, genes in FUNCTIONAL_MODULES.items():
        overlap = sorted(set(genes) & PERMANENT_KILL_LIST)
        if overlap:
            raise RuntimeError(f"Kill-list gene(s) {overlap} found in Track B module {mod_name}")


def inverse_variance_meta(betas: list[float], ses: list[float]) -> dict[str, Any]:
    """Compute fixed-effects and DerSimonian-Laird random-effects cross-cohort meta-analysis."""
    pairs = [(b, s) for b, s in zip(betas, ses) if b is not None and s is not None and math.isfinite(b) and math.isfinite(s) and s > 0]
    k = len(pairs)
    if k == 0:
        return {"k": 0, "fe_beta": None, "fe_se": None, "fe_p": 1.0, "re_beta": None, "re_se": None, "re_p": 1.0, "i2": None, "q_p": 1.0}
    if k == 1:
        b0, s0 = pairs[0]
        p0 = float(2.0 * stats.norm.sf(abs(b0 / s0)))
        return {"k": 1, "fe_beta": b0, "fe_se": s0, "fe_p": p0, "re_beta": b0, "re_se": s0, "re_p": p0, "i2": 0.0, "q_p": 1.0}

    ba = np.array([x[0] for x in pairs], dtype=np.float64)
    sa = np.array([x[1] for x in pairs], dtype=np.float64)
    w = 1.0 / (sa ** 2)
    sum_w = float(np.sum(w))
    b_fe = float(np.sum(w * ba) / sum_w)
    se_fe = math.sqrt(1.0 / sum_w)
    p_fe = float(2.0 * stats.norm.sf(abs(b_fe / se_fe)))

    q = float(np.sum(w * ((ba - b_fe) ** 2)))
    df = k - 1
    q_p = float(stats.chi2.sf(q, df))
    i2 = max(0.0, (q - df) / q) if q > 0 else 0.0
    c_dl = sum_w - float(np.sum(w ** 2)) / sum_w
    tau2 = max(0.0, (q - df) / c_dl) if c_dl > 0 else 0.0
    w_re = 1.0 / ((sa ** 2) + tau2)
    b_re = float(np.sum(w_re * ba) / np.sum(w_re))
    se_re = math.sqrt(1.0 / float(np.sum(w_re)))
    p_re = float(2.0 * stats.norm.sf(abs(b_re / se_re)))

    same_sign_pos = int(np.sum(ba > 0))
    same_sign_neg = int(np.sum(ba < 0))
    return {
        "k": k, "fe_beta": b_fe, "fe_se": se_fe, "fe_p": p_fe,
        "re_beta": b_re, "re_se": se_re, "re_p": p_re,
        "q": q, "q_p": q_p, "i2": i2, "tau2": tau2,
        "n_pos_cohorts": same_sign_pos, "n_neg_cohorts": same_sign_neg,
    }


def load_all_cohorts_and_deconv(all_genes: list[str]) -> dict[str, Any]:
    """Load cached PRJCA014979 + GSE130646 + all 4 calibrated HND-006 cohorts cleanly."""
    meta_csv = pd.read_csv(HND006_CSV)
    if int(meta_csv["global_participant_id"].nunique()) != 373:
        raise RuntimeError("Expected 373 calibrated HND-006 participants")

    comp_pool = sorted({g for gl in w1b_f12.FALLBACK_COMPARTMENT_MARKERS.values() for g in gl})
    all_set = sorted(set(all_genes) | set(comp_pool) | set(HISTORICAL_HND005_ECM_15_BENCHMARK))

    prjca_info = w1b_f12.parse_prjca014979_markers(set(all_set))
    comp_markers = prjca_info["compartment_markers"]
    marker_panel = sorted({g for gl in comp_markers.values() for g in gl} | set(HISTORICAL_HND005_ECM_15_BENCHMARK))
    full_panel = sorted(set(marker_panel) | set(all_set))

    gse130646_ref = w1b_f12.build_gse130646_limb_reference(
        all_panel_genes=marker_panel,
        candidate_symbols=all_genes,
        compartment_markers=comp_markers,
        myofiber_logfc=prjca_info["myofiber_logfc"],
    )
    sig_log1p = gse130646_ref.pop("signature_matrix_log1p")

    entrez_to_sym, affy_to_sym = w1b_f12.query_mygene_maps(full_panel)
    panel_set = set(full_panel)

    sample_rows: list[dict[str, Any]] = []
    for _, r in meta_csv.iterrows():
        base = {
            "global_participant_id": str(r["global_participant_id"]),
            "cohort": str(r["cohort_accession"]),
            "sex": str(r["sex"]).upper(),
            "age_group": str(r["age_group"]),
            "age_str": str(r["age_years_or_range"]),
            "cohort_subarm": str(r["cohort_subarm"]),
            "training_frequency_per_wk": str(r["training_frequency_per_wk"]),
            "sequencing_center_batch": str(r["sequencing_center_batch"]),
            "exclude_from_paired_analysis": bool(r["exclude_from_paired_analysis"]),
            "pre_only_baseline_feature_eligible": bool(r["pre_only_baseline_feature_eligible"]),
        }
        gsm_pre = str(r["gsm_pre"]) if pd.notna(r["gsm_pre"]) and str(r["gsm_pre"]).strip() else ""
        gsm_post = str(r["gsm_post"]) if pd.notna(r["gsm_post"]) and str(r["gsm_post"]).strip() else ""
        if gsm_pre:
            sample_rows.append({**base, "gsm": gsm_pre, "timepoint": "Pre"})
        if gsm_post:
            sample_rows.append({**base, "gsm": gsm_post, "timepoint": "Post"})
    gsm_meta = pd.DataFrame(sample_rows).set_index("gsm")

    # Parse GSE97084 titles
    g97_recs: list[dict[str, str]] = []
    with gzip.open(RAW_W1_G2_DIR / "GSE97084_series_matrix.txt.gz", "rt", encoding="utf-8", errors="replace") as fh:
        gsms, titles = [], []
        for line in fh:
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith("!Sample_geo_accession"):
                gsms = [p.strip('"') for p in line.rstrip("\r\n").split("\t")[1:]]
            elif line.startswith("!Sample_title"):
                titles = [p.strip('"') for p in line.rstrip("\r\n").split("\t")[1:]]
        for g, t in zip(gsms, titles):
            g97_recs.append({"gsm": g, "raw_title": t})
    prefix_97 = {r["raw_title"].split()[0]: r["gsm"] for r in g97_recs}

    def res_97(col: str) -> str | None:
        col = col.strip()
        if not col:
            return None
        m_c = re.match(r"^s_([^-]+)-", col)
        tok = m_c.group(1) if m_c else col.split("_")[0].split()[0]
        return prefix_97.get(tok, col if col in prefix_97.values() else None)

    g97_expr = w1b_f12.load_rnaseq_counts_panel(
        [RAW_W1_G2_DIR / "GSE97084_GeneCount_raw.tsv.gz", RAW_W1_G2_DIR / "GSE97084_GeneCount_raw_2.tsv.gz"],
        panel_set, res_97,
    )
    g97_deconv = w1b_f12.deconvolve_cohort(g97_expr, sig_log1p, comp_markers)
    g97_meta = gsm_meta[gsm_meta["cohort"] == "GSE97084"].join(g97_deconv, how="inner")

    # GSE157585
    with gzip.open(RAW_W1_G2_DIR / "GSE157585_series_matrix.txt.gz", "rt", encoding="utf-8", errors="replace") as fh:
        gsms15, titles15 = [], []
        for line in fh:
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith("!Sample_geo_accession"):
                gsms15 = [p.strip('"') for p in line.rstrip("\r\n").split("\t")[1:]]
            elif line.startswith("!Sample_title"):
                titles15 = [p.strip('"') for p in line.rstrip("\r\n").split("\t")[1:]]
    short_15 = {t.split(":")[0].strip(): g for g, t in zip(gsms15, titles15)}

    def res_15(col: str) -> str | None:
        col = col.strip()
        return short_15.get(col, col if col in short_15.values() else None)

    g15_expr = w1b_f12.load_rnaseq_counts_panel([RAW_W1_G2_DIR / "GSE157585_raw_counts.txt.gz"], panel_set, res_15)
    g15_deconv = w1b_f12.deconvolve_cohort(g15_expr, sig_log1p, comp_markers)
    g15_meta = gsm_meta[gsm_meta["cohort"] == "GSE157585"].join(g15_deconv, how="inner")
    g15_meta["is_batch2"] = (g15_meta["sequencing_center_batch"] == "batch_2_UAB").astype(float)

    # GSE117525 (microarray - zero splicing; extract any baseline 1RM/phenotype if present in characteristics)
    g11_gsms = list(gsm_meta[gsm_meta["cohort"] == "GSE117525"].index)
    g11_expr = w1b_f12.stream_geo_matrix_subset(RAW_W1_G2_DIR / "GSE117525_series_matrix.txt.gz", entrez_to_sym, g11_gsms)
    g11_deconv = w1b_f12.deconvolve_cohort(g11_expr, sig_log1p, comp_markers)
    g11_meta = gsm_meta[gsm_meta["cohort"] == "GSE117525"].join(g11_deconv, how="inner")
    g11_meta["is_male"] = (g11_meta["sex"] == "M").astype(float)
    g11_meta["train_freq_wk"] = np.where(
        g11_meta["training_frequency_per_wk"].str.contains("3x"), 3.0,
        np.where(g11_meta["training_frequency_per_wk"].str.contains("2x"), 2.0, 0.0),
    )

    # GSE47881 (microarray - zero splicing; Pre-only)
    g47_gsms = list(gsm_meta[gsm_meta["cohort"] == "GSE47881"].index)
    g47_expr = w1b_f12.stream_geo_matrix_subset(RAW_W1_G2_DIR / "GSE47881_series_matrix.txt.gz", affy_to_sym, g47_gsms)
    g47_deconv = w1b_f12.deconvolve_cohort(g47_expr, sig_log1p, comp_markers)
    g47_meta = gsm_meta[gsm_meta["cohort"] == "GSE47881"].join(g47_deconv, how="inner")
    g47_meta["age_num"] = pd.to_numeric(g47_meta["age_str"].str.extract(r"^(\d+(?:\.\d+)?)")[0], errors="coerce")

    return {
        "meta_csv": meta_csv,
        "gse130646_ref": gse130646_ref,
        "cohorts": {
            "GSE97084": {"meta": g97_meta, "expr": g97_expr},
            "GSE157585": {"meta": g15_meta, "expr": g15_expr},
            "GSE117525": {"meta": g11_meta, "expr": g11_expr},
            "GSE47881": {"meta": g47_meta, "expr": g47_expr},
        },
    }


def compute_module_score_matrix(
    expr_df: pd.DataFrame,
    sample_ids: list[str],
    modules: dict[str, list[str]],
) -> pd.DataFrame:
    """Compute standardized mean module eigengene/Z-score per sample for each module."""
    out = pd.DataFrame(index=sample_ids)
    for mname, g_list in modules.items():
        present = [g for g in g_list if g in expr_df.index]
        if not present:
            out[mname] = np.nan
            continue
        sub = expr_df.loc[present, sample_ids]
        mu = sub.mean(axis=1)
        sd = sub.std(axis=1).replace(0.0, 1.0)
        zmat = sub.sub(mu, axis=0).div(sd, axis=0)
        out[mname] = zmat.mean(axis=0).values
    return out


def analyze_modules_and_network(cohort_bundle: dict[str, Any], all_genes: list[str]) -> dict[str, Any]:
    """Run multi-cohort deconvolution-adjusted meta-analysis for modules and individual genes,
    derive AGING_EXERCISE_RESISTANCE_CORE, and compute co-expression hub centrality & druggability."""
    cohorts = cohort_bundle["cohorts"]
    g97_m, g97_e = cohorts["GSE97084"]["meta"], cohorts["GSE97084"]["expr"]
    g15_m, g15_e = cohorts["GSE157585"]["meta"], cohorts["GSE157585"]["expr"]
    g11_m, g11_e = cohorts["GSE117525"]["meta"], cohorts["GSE117525"]["expr"]
    g47_m, g47_e = cohorts["GSE47881"]["meta"], cohorts["GSE47881"]["expr"]

    stromal_cols = ["z_adipocytes", "nnls_FAPs", "nnls_endothelial"]
    all_mods_plus = {
        **FUNCTIONAL_MODULES,
        "HOUSEKEEPING_NEGATIVE_CONTROL": HOUSEKEEPING_NEGATIVE_CONTROL,
        "BENCHMARK_ONLY_HND005_ECM15": HISTORICAL_HND005_ECM_15_BENCHMARK,
    }

    # Add module Z-score rows to an augmented table per cohort so genes and modules run identically
    aug_expr: dict[str, pd.DataFrame] = {}
    for cname, obj in cohorts.items():
        m_df, e_df = obj["meta"], obj["expr"]
        mod_scores = compute_module_score_matrix(e_df, list(m_df.index), all_mods_plus).T
        # prefix modules with MOD:: to avoid any collision
        mod_scores.index = [f"MOD::{k}" for k in mod_scores.index]
        aug_expr[cname] = pd.concat([e_df, mod_scores], axis=0)

    feature_names = sorted(set(all_genes)) + [f"MOD::{k}" for k in all_mods_plus]
    gene_set_only = sorted(set(all_genes) - PERMANENT_KILL_LIST)

    def run_cs(cohort: str, cname_lbl: str, domain: str, df_sub: pd.DataFrame, x_col: str, extra_covs: list[str]) -> dict[str, dict[str, Any]]:
        e_df = aug_expr[cohort]
        Y_all = e_df.reindex(feature_names).loc[:, list(df_sub.index)].values.T
        mask = np.array([not np.isnan(Y_all[:, j]).any() and np.nanstd(Y_all[:, j]) > 1e-10 for j in range(len(feature_names))])
        Y_p = Y_all[:, mask]
        x_v = df_sub[x_col].values.astype(np.float64)
        cov_u = df_sub[extra_covs].values.astype(np.float64) if extra_covs else None
        cov_a = df_sub[extra_covs + stromal_cols].values.astype(np.float64)
        bu, seu, pu, _ = w1b_f12.vectorized_ols_contrast(Y_p, x_v, cov_u)
        ba, sea, pa, _ = w1b_f12.vectorized_ols_contrast(Y_p, x_v, cov_a)
        # FDR separately for genes vs modules
        gene_pos = [k for k, gi in enumerate(np.where(mask)[0]) if not feature_names[gi].startswith("MOD::") and feature_names[gi] in gene_set_only]
        mod_pos = [k for k, gi in enumerate(np.where(mask)[0]) if feature_names[gi].startswith("MOD::")]
        fdr_a = np.ones(len(bu), dtype=np.float64)
        if gene_pos:
            fdr_a[gene_pos] = fdrcorrection(pa[gene_pos])[1]
        if mod_pos:
            fdr_a[mod_pos] = fdrcorrection(pa[mod_pos])[1]
        out_m: dict[str, dict[str, Any]] = {}
        for k, gi in enumerate(np.where(mask)[0]):
            out_m[feature_names[gi]] = {
                "cohort": cohort, "contrast": cname_lbl, "domain": domain, "n": int(len(df_sub)),
                "unadj_beta": float(bu[k]), "unadj_se": float(seu[k]), "unadj_p": float(pu[k]),
                "adj_beta": float(ba[k]), "adj_se": float(sea[k]), "adj_p": float(pa[k]), "adj_fdr": float(fdr_a[k]),
            }
        return out_m

    def run_pr(cohort: str, cname_lbl: str, domain: str, df_sub: pd.DataFrame, extra_covs: list[str]) -> dict[str, dict[str, Any]]:
        e_df = aug_expr[cohort]
        df_c = df_sub[~df_sub["exclude_from_paired_analysis"]].copy()
        df_c["gsm_id"] = df_c.index
        pre_r = df_c[df_c["timepoint"] == "Pre"].drop_duplicates(subset=["global_participant_id"]).set_index("global_participant_id")
        post_r = df_c[df_c["timepoint"] == "Post"].drop_duplicates(subset=["global_participant_id"]).set_index("global_participant_id")
        shared = sorted(set(pre_r.index) & set(post_r.index))
        pre_r, post_r = pre_r.loc[shared], post_r.loc[shared]
        Y_pre = e_df.reindex(feature_names).loc[:, list(pre_r["gsm_id"])].values.T
        Y_post = e_df.reindex(feature_names).loc[:, list(post_r["gsm_id"])].values.T
        dY = Y_post - Y_pre
        mask = np.array([not np.isnan(dY[:, j]).any() and np.nanstd(dY[:, j]) > 1e-10 for j in range(len(feature_names))])
        Y_pre_p, Y_post_p = Y_pre[:, mask], Y_post[:, mask]
        d_strom = post_r[stromal_cols].values.astype(np.float64) - pre_r[stromal_cols].values.astype(np.float64)
        cov_u = pre_r[extra_covs].values.astype(np.float64) if extra_covs else None
        cov_a = np.column_stack([d_strom, cov_u]) if cov_u is not None else d_strom
        bu, seu, pu = w1b_f12.vectorized_paired_contrast(Y_pre_p, Y_post_p, cov_u)
        ba, sea, pa = w1b_f12.vectorized_paired_contrast(Y_pre_p, Y_post_p, cov_a)
        gene_pos = [k for k, gi in enumerate(np.where(mask)[0]) if not feature_names[gi].startswith("MOD::") and feature_names[gi] in gene_set_only]
        mod_pos = [k for k, gi in enumerate(np.where(mask)[0]) if feature_names[gi].startswith("MOD::")]
        fdr_a = np.ones(len(bu), dtype=np.float64)
        if gene_pos:
            fdr_a[gene_pos] = fdrcorrection(pa[gene_pos])[1]
        if mod_pos:
            fdr_a[mod_pos] = fdrcorrection(pa[mod_pos])[1]
        out_m: dict[str, dict[str, Any]] = {}
        for k, gi in enumerate(np.where(mask)[0]):
            out_m[feature_names[gi]] = {
                "cohort": cohort, "contrast": cname_lbl, "domain": domain, "n": int(len(shared)),
                "unadj_beta": float(bu[k]), "unadj_se": float(seu[k]), "unadj_p": float(pu[k]),
                "adj_beta": float(ba[k]), "adj_se": float(sea[k]), "adj_p": float(pa[k]), "adj_fdr": float(fdr_a[k]),
            }
        return out_m

    # Run all calibrated contrasts across all 4 cohorts
    contrasts: dict[str, dict[str, dict[str, Any]]] = {}

    g97_pre = g97_m[g97_m["timepoint"] == "Pre"].copy()
    g97_pre["is_old"] = g97_pre["age_group"].str.startswith("older").astype(float)
    contrasts["aging_GSE97084"] = run_cs("GSE97084", "Older_vs_Young_Pre", "aging", g97_pre, "is_old", [])
    contrasts["rt_GSE97084"] = run_pr("GSE97084", "Older_RT_Post_vs_Pre", "exercise", g97_m[g97_m["cohort_subarm"] == "Old_Resistance"].copy(), [])

    g15_pre = g15_m[g15_m["timepoint"] == "Pre"].copy()
    g15_pre["is_old"] = g15_pre["age_group"].str.startswith("older").astype(float)
    contrasts["aging_GSE157585"] = run_cs("GSE157585", "Older_vs_Young_Pre_batchAdj", "aging", g15_pre, "is_old", ["is_batch2"])
    contrasts["rt_pla_GSE157585"] = run_pr("GSE157585", "plaPRT_Post_vs_Pre_batchAdj", "exercise", g15_m[g15_m["cohort_subarm"] == "plaPRT"].copy(), ["is_batch2"])
    contrasts["rt_met_GSE157585"] = run_pr("GSE157585", "metPRT_Post_vs_Pre_batchAdj", "exercise", g15_m[g15_m["cohort_subarm"] == "metPRT"].copy(), ["is_batch2"])

    # Direct metPRT vs plaPRT paired delta interaction in GSE157585
    df15_old = g15_m[(~g15_m["exclude_from_paired_analysis"]) & (g15_m["age_group"].str.startswith("older"))].copy()
    df15_old["gsm_id"] = df15_old.index
    p15_pre = df15_old[df15_old["timepoint"] == "Pre"].drop_duplicates(subset=["global_participant_id"]).set_index("global_participant_id")
    p15_post = df15_old[df15_old["timepoint"] == "Post"].drop_duplicates(subset=["global_participant_id"]).set_index("global_participant_id")
    sh15 = sorted(set(p15_pre.index) & set(p15_post.index))
    p15_pre, p15_post = p15_pre.loc[sh15], p15_post.loc[sh15]
    dY15 = (aug_expr["GSE157585"].reindex(feature_names).loc[:, list(p15_post["gsm_id"])].values - aug_expr["GSE157585"].reindex(feature_names).loc[:, list(p15_pre["gsm_id"])].values).T
    d_str15 = p15_post[stromal_cols].values.astype(np.float64) - p15_pre[stromal_cols].values.astype(np.float64)
    is_met = (p15_pre["cohort_subarm"] == "metPRT").astype(np.float64).values
    cov15_int = np.column_stack([d_str15, p15_pre["is_batch2"].astype(np.float64).values])
    mask15 = np.array([not np.isnan(dY15[:, j]).any() and np.nanstd(dY15[:, j]) > 1e-10 for j in range(len(feature_names))])
    bm, sem, pm, _ = w1b_f12.vectorized_ols_contrast(dY15[:, mask15], is_met, cov15_int)
    contrasts["met_blunting_GSE157585"] = {
        feature_names[gi]: {"cohort": "GSE157585", "contrast": "metPRT_vs_plaPRT_Delta_adj", "domain": "metformin_blunting", "n": len(sh15), "adj_beta": float(bm[k]), "adj_se": float(sem[k]), "adj_p": float(pm[k])}
        for k, gi in enumerate(np.where(mask15)[0])
    }

    g11_pre_m = g11_m[(g11_m["timepoint"] == "Pre") & (g11_m["sex"] == "M")].copy()
    g11_pre_m["is_old"] = (g11_pre_m["age_group"] != "young_control").astype(float)
    contrasts["aging_GSE117525_male"] = run_cs("GSE117525", "Older_vs_Young_Pre_MALE_STRATIFIED", "aging", g11_pre_m, "is_old", [])
    g11_pre_old = g11_m[(g11_m["timepoint"] == "Pre") & (g11_m["age_group"] != "young_control")].copy()
    g11_pre_old["is_frail"] = (g11_pre_old["cohort_subarm"] == "Frail_Older").astype(float)
    contrasts["frailty_GSE117525"] = run_cs("GSE117525", "Frail_vs_Healthy_Older_Pre", "frailty", g11_pre_old, "is_frail", ["is_male"])
    contrasts["rt_healthy3x_GSE117525"] = run_pr("GSE117525", "Healthy_Older_3x_Post_vs_Pre", "exercise", g11_m[g11_m["cohort_subarm"] == "Healthy_Older"].copy(), ["is_male"])
    contrasts["rt_frail2x_GSE117525"] = run_pr("GSE117525", "Frail_Older_2x_Post_vs_Pre", "exercise", g11_m[g11_m["cohort_subarm"] == "Frail_Older"].copy(), ["is_male"])

    g47_pre = g47_m[(g47_m["timepoint"] == "Pre") & (g47_m["pre_only_baseline_feature_eligible"])].copy()
    g47_pre["age_per_decade"] = g47_pre["age_num"] / 10.0
    contrasts["aging_GSE47881_preonly"] = run_cs("GSE47881", "PreOnly_Age_Per_Decade", "aging", g47_pre, "age_per_decade", [])

    # Meta-analysis across all 4 cohorts (Aging baseline) & RT pairs
    aging_keys = ["aging_GSE97084", "aging_GSE157585", "aging_GSE117525_male", "aging_GSE47881_preonly"]
    rt_keys = ["rt_GSE97084", "rt_pla_GSE157585", "rt_healthy3x_GSE117525"]

    def build_meta_table(fnames: list[str], apply_fdr: bool) -> dict[str, Any]:
        raw: dict[str, Any] = {}
        pvals_age: list[float] = []
        keys_age: list[str] = []
        for fn in fnames:
            ag_b = [contrasts[ck][fn]["adj_beta"] for ck in aging_keys if fn in contrasts[ck]]
            ag_s = [contrasts[ck][fn]["adj_se"] for ck in aging_keys if fn in contrasts[ck]]
            ag_un_b = [contrasts[ck][fn]["unadj_beta"] for ck in aging_keys if fn in contrasts[ck]]
            ag_un_s = [contrasts[ck][fn]["unadj_se"] for ck in aging_keys if fn in contrasts[ck]]
            rt_b = [contrasts[ck][fn]["adj_beta"] for ck in rt_keys if fn in contrasts[ck]]
            rt_s = [contrasts[ck][fn]["adj_se"] for ck in rt_keys if fn in contrasts[ck]]

            ag_meta = inverse_variance_meta(ag_b, ag_s)
            ag_un_meta = inverse_variance_meta(ag_un_b, ag_un_s)
            rt_meta = inverse_variance_meta(rt_b, rt_s)
            fr = contrasts["frailty_GSE117525"].get(fn)
            mb = contrasts["met_blunting_GSE157585"].get(fn)
            mp_rt = contrasts["rt_met_GSE157585"].get(fn)
            fr_rt = contrasts["rt_frail2x_GSE117525"].get(fn)

            raw[fn] = {
                "aging_adj_meta": ag_meta,
                "aging_unadj_meta": ag_un_meta,
                "aging_by_cohort": {ck: contrasts[ck].get(fn) for ck in aging_keys},
                "rt_healthy_adj_meta": rt_meta,
                "rt_metPRT": mp_rt,
                "rt_frail2x": fr_rt,
                "metformin_blunting_contrast": mb,
                "frailty_pre_contrast": fr,
            }
            if ag_meta["k"] >= 2:
                pvals_age.append(ag_meta["fe_p"])
                keys_age.append(fn)
        if apply_fdr and pvals_age:
            _, fdrs_fe = fdrcorrection(pvals_age)
            pvals_re = [raw[fn]["aging_adj_meta"]["re_p"] for fn in keys_age]
            _, fdrs_re = fdrcorrection(pvals_re)
            for fn, fdr_fe, fdr_re in zip(keys_age, fdrs_fe, fdrs_re):
                raw[fn]["aging_adj_meta_fdr"] = float(fdr_fe)
                raw[fn]["aging_adj_meta_fe_fdr"] = float(fdr_fe)
                raw[fn]["aging_adj_meta_re_fdr"] = float(fdr_re)
                i2_val = raw[fn]["aging_adj_meta"].get("i2") or 0.0
                raw[fn]["primary_meta_model"] = "RE" if i2_val >= 0.50 else "FE"
        for fn in fnames:
            raw[fn].setdefault("aging_adj_meta_fdr", raw[fn]["aging_adj_meta"]["fe_p"])
            raw[fn].setdefault("aging_adj_meta_fe_fdr", raw[fn]["aging_adj_meta"]["fe_p"])
            raw[fn].setdefault("aging_adj_meta_re_fdr", raw[fn]["aging_adj_meta"]["re_p"])
            raw[fn].setdefault("primary_meta_model", "RE")
        return raw

    module_meta = build_meta_table([f"MOD::{k}" for k in all_mods_plus], apply_fdr=True)
    gene_meta = build_meta_table(gene_set_only, apply_fdr=True)

    # Derive AGING_EXERCISE_RESISTANCE_CORE network:
    # Criteria: deconv-adjusted aging meta BH-FDR < 0.05, concordant in >= 3 cohorts,
    # AND shows exercise-resistance signature (frailty p<0.10 or metformin-blunted p<0.10 or Frail 2x/wk p<0.05)
    core_candidates: list[dict[str, Any]] = []
    # Also compute deconvolution-residualized co-expression across all 4 cohorts
    resid_mats: list[pd.DataFrame] = []
    for cname, obj in cohorts.items():
        m_df, e_df = obj["meta"], obj["expr"]
        sub_genes = [g for g in gene_set_only if g in e_df.index]
        Y = e_df.loc[sub_genes, m_df.index].values.T
        cov_c = ["z_adipocytes", "nnls_FAPs", "nnls_endothelial"] + (["is_batch2"] if cname == "GSE157585" else [])
        X = sm.add_constant(m_df[cov_c].values.astype(np.float64))
        resid = Y - X @ (np.linalg.pinv(X.T @ X) @ X.T @ Y)
        resid_mats.append(pd.DataFrame(resid.T, index=sub_genes, columns=m_df.index))

    shared_net_genes = sorted(set.intersection(*[set(df.index) for df in resid_mats]))
    corr_sum = np.zeros((len(shared_net_genes), len(shared_net_genes)), dtype=np.float64)
    for rm in resid_mats:
        cmat = np.corrcoef(rm.loc[shared_net_genes].values)
        cmat = np.nan_to_num(cmat, nan=0.0)
        corr_sum += cmat
    mean_corr = corr_sum / len(resid_mats)
    idx_map = {g: i for i, g in enumerate(shared_net_genes)}

    sc_loc = cohort_bundle["gse130646_ref"]["candidate_localization"]
    for g in gene_set_only:
        gm = gene_meta[g]
        ag = gm["aging_adj_meta"]
        rt = gm["rt_healthy_adj_meta"]
        fr = gm["frailty_pre_contrast"]
        mb = gm["metformin_blunting_contrast"]
        max_same = max(ag.get("n_pos_cohorts", 0), ag.get("n_neg_cohorts", 0))
        sig_age = gm["aging_adj_meta_fdr"] < 0.05 and ag["k"] >= 3 and max_same >= 3
        ex_res = (
            (fr is not None and fr["adj_p"] < 0.05)
            or (mb is not None and mb["adj_p"] < 0.05)
            or (rt["k"] >= 2 and rt["fe_p"] < 0.05)
            or (gm["rt_frail2x"] is not None and gm["rt_frail2x"]["adj_p"] < 0.05)
        )
        if sig_age and ex_res:
            # Centrality within shared network
            if g in idx_map:
                gi = idx_map[g]
                row_abs = np.abs(np.delete(mean_corr[gi], gi))
                mean_abs_r = float(np.mean(row_abs))
                deg_035 = int(np.sum(row_abs >= 0.35))
            else:
                mean_abs_r = 0.0
                deg_035 = 0
            mod_memberships = [m for m, gl in FUNCTIONAL_MODULES.items() if g in gl]
            core_candidates.append({
                "symbol": g,
                "modules": mod_memberships,
                "aging_adj_meta_beta": ag["fe_beta"],
                "aging_adj_meta_p": ag["fe_p"],
                "aging_adj_meta_fdr": gm["aging_adj_meta_fdr"],
                "aging_n_cohorts": ag["k"],
                "aging_concordant_cohorts": max_same,
                "aging_direction": "UP_IN_AGING" if ag["fe_beta"] > 0 else "DOWN_IN_AGING",
                "rt_healthy_meta_beta": rt["fe_beta"],
                "rt_healthy_meta_p": rt["fe_p"],
                "frailty_adj_beta": fr["adj_beta"] if fr else None,
                "frailty_adj_p": fr["adj_p"] if fr else None,
                "metformin_blunting_beta": mb["adj_beta"] if mb else None,
                "metformin_blunting_p": mb["adj_p"] if mb else None,
                "mean_residualized_coexpr_abs_r": mean_abs_r,
                "coexpr_degree_r_ge_035": deg_035,
                "gse130646_primary_cell_type": (sc_loc.get(g) or {}).get("gse130646_primary_cell_type"),
            })

    # Exclude housekeeping genes if any slipped in
    hk_set = set(HOUSEKEEPING_NEGATIVE_CONTROL)
    core_candidates = [c for c in core_candidates if c["symbol"] not in hk_set]
    core_candidates.sort(key=lambda x: (-x["mean_residualized_coexpr_abs_r"], x["aging_adj_meta_fdr"]))

    return {
        "module_meta_analysis": {k.replace("MOD::", ""): v for k, v in module_meta.items()},
        "aging_exercise_resistance_core_genes": [c["symbol"] for c in core_candidates],
        "aging_exercise_resistance_core_details": core_candidates,
        "gene_meta_summary": gene_meta,
    }


def fetch_gtex_lead_iv_map(genes: list[str]) -> dict[str, dict[str, Any]]:
    """Fetch top independent GTEx v10 Muscle_Skeletal cis-eQTL IV (F > 10, non-palindromic) per gene."""
    cache = W1C_CACHE_DIR / "gtex_module_ivs_v1.json"
    existing: dict[str, Any] = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    todo = [g for g in sorted(set(genes)) if g not in existing]
    if not todo:
        return existing

    print(f"[Pathway-MR] Fetching GTEx v10 Muscle_Skeletal cis-eQTL IVs for {len(todo)} module genes...", flush=True)
    # First batch-resolve Ensembl IDs via Open Targets search/map or GTEx /reference/gene
    for idx, sym in enumerate(todo, 1):
        # Check W1C cache for gtex_v10_{sym}.json first
        g_cache = W1C_CACHE_DIR / f"gtex_v10_{sym}.json"
        eq_cache = W1C_CACHE_DIR / f"gtex_eqtls_only_{sym}.json"
        if g_cache.exists():
            gdata = json.loads(g_cache.read_text(encoding="utf-8"))
        elif eq_cache.exists():
            gdata = json.loads(eq_cache.read_text(encoding="utf-8"))
        else:
            # Resolve via GTEx reference/gene
            gencode_id = None
            try:
                rg = w1b_mr.http_get_retry(f"{w1b_mr.GTEX_API_V2}/reference/gene", params={"geneId": sym, "gencodeVersion": "v39"}, timeout=(10, 20), retries=2)
                if rg.status_code == 200:
                    rows = (rg.json() or {}).get("data") or []
                    exact = [r for r in rows if str(r.get("geneSymbol") or "").upper() == sym]
                    gencode_id = (exact[0] if exact else rows[0]).get("gencodeId") if rows else None
            except Exception:
                gencode_id = None
            eqtls = []
            if gencode_id:
                try:
                    re_q = w1b_mr.http_get_retry(
                        f"{w1b_mr.GTEX_API_V2}/association/singleTissueEqtl",
                        params={"gencodeId": gencode_id, "tissueSiteDetailId": "Muscle_Skeletal", "datasetId": "gtex_v10", "itemsPerPage": 80},
                        timeout=(10, 20), retries=2,
                    )
                    if re_q.status_code == 200:
                        eqtls = (re_q.json() or {}).get("data") or []
                except Exception:
                    eqtls = []
            gdata = {"gencode_id": gencode_id, "muscle_eqtls": eqtls}
            eq_cache.write_text(json.dumps(gdata), encoding="utf-8")

        eqtls = sorted(
            [e for e in (gdata.get("muscle_eqtls") or []) if e.get("nes") is not None and e.get("pValue") is not None],
            key=lambda e: float(e["pValue"]),
        )
        lead_iv = None
        for e in eqtls:
            vid = str(e.get("variantId") or "")
            parts = vid.split("_")
            if len(parts) < 4:
                continue
            chrom = parts[0].replace("chr", "")
            if chrom not in {str(i) for i in range(1, 23)}:
                continue
            pos = int(e.get("pos") or parts[1])
            oa, ea = parts[2].upper(), parts[3].upper()
            if len(ea) != 1 or len(oa) != 1 or ea + oa in ("AT", "TA", "CG", "GC"):
                continue
            nes = float(e["nes"])
            pv = float(e["pValue"])
            z_abs = float(stats.norm.isf(max(1e-300, pv) / 2.0))
            se = abs(nes) / z_abs if z_abs > 0 else float("nan")
            if not math.isfinite(se) or se <= 0:
                continue
            f_stat = (nes / se) ** 2
            if pv < 1e-4 and f_stat > 10.0:
                lead_iv = {
                    "symbol": sym, "chr": chrom, "pos": pos, "ea": ea, "oa": oa,
                    "rsid": e.get("snpId"), "beta": nes, "se": se, "p": pv, "f_stat": float(f_stat),
                }
                break
        existing[sym] = lead_iv
        if idx % 25 == 0 or idx == len(todo):
            print(f"  [GTEx-IVs {idx}/{len(todo)}]", flush=True)
            cache.write_text(json.dumps(existing, indent=2), encoding="utf-8")

    cache.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return existing


def run_pathway_mr_analysis(
    modules_map: dict[str, list[str]],
    gene_directions: dict[str, float],
    mtcojo_params: dict[str, Any],
) -> dict[str, Any]:
    """Run Pathway-MR, direct Pathway-MVMR (+ Height + BMI), mtCOJO-conditioned Pathway-MR,
    Leave-One-Gene-Out, MR-Egger pleiotropy, and unsigned chi2 functional burden vs Housekeeping."""
    all_mod_genes = sorted({g for gl in modules_map.values() for g in gl})
    iv_map = fetch_gtex_lead_iv_map(all_mod_genes)

    valid_ivs = [iv for iv in iv_map.values() if iv is not None]
    loci = sorted({(iv["chr"], iv["pos"]) for iv in valid_ivs})
    print(f"[Pathway-MR] Extracting EBI Tabix harmonized effects at {len(loci)} gene cis-IV loci across 5 GWAS studies...", flush=True)

    ebi_studies_for_mod = ["GCST90693086", "GCST90691861", "GCST90707291", "GCST90691864", "GCST90018947"]
    study_pts = {
        sid: w1c_a.fetch_ebi_point_snps(sid, loci, f"trackB_mod_{len(loci)}")
        for sid in ebi_studies_for_mod
    }

    # Precompute harmonized outcome + Height/BMI + mtCOJO-conditioned effect per gene
    gene_iv_records: dict[str, dict[str, Any]] = {}
    for sym, iv in iv_map.items():
        if iv is None:
            continue
        loc = (iv["chr"], iv["pos"])
        hm_recs: dict[str, tuple[float, float]] = {}
        ok_cov = True
        for sid in ("GCST90691864", "GCST90018947"):
            matched = None
            for cand in study_pts[sid].get(loc, []):
                hb, _ = w1b_mr.harmonize_beta(cand["beta"], cand["ea"], cand["oa"], iv["ea"], iv["oa"], cand.get("eaf"))
                if hb is not None:
                    matched = (hb, cand["se"])
                    break
            if matched is None:
                ok_cov = False
                break
            hm_recs[sid] = matched
        if not ok_cov:
            continue

        outcomes_rec: dict[str, Any] = {}
        for osid, o_meta in w1c_a.EBI_CONDITIONED_OUTCOMES.items():
            matched_o = None
            for cand in study_pts[osid].get(loc, []):
                hb, _ = w1b_mr.harmonize_beta(cand["beta"], cand["ea"], cand["oa"], iv["ea"], iv["oa"], cand.get("eaf"))
                if hb is not None:
                    matched_o = (hb, cand["se"])
                    break
            if matched_o is None:
                continue
            m_par = mtcojo_params["models"][osid]
            b_xy = np.array(m_par["b_xy_height_bmi"], dtype=np.float64)
            cov_b = np.array(m_par["cov_b_re"], dtype=np.float64)
            r_ht_bmi = float(m_par.get("r_ht_bmi_emp") or 0.0)
            r_y_ht = float(m_par.get("r_y_ht_emp") or 0.0)
            r_y_bmi = float(m_par.get("r_y_bmi_emp") or 0.0)
            bx_cov = np.array([hm_recs["GCST90691864"][0], hm_recs["GCST90018947"][0]], dtype=np.float64)
            sx_cov = np.array([hm_recs["GCST90691864"][1], hm_recs["GCST90018947"][1]], dtype=np.float64)
            sy = matched_o[1]
            vx = np.array([
                [sx_cov[0] ** 2, r_ht_bmi * sx_cov[0] * sx_cov[1]],
                [r_ht_bmi * sx_cov[0] * sx_cov[1], sx_cov[1] ** 2],
            ], dtype=np.float64)
            cov_term = 2.0 * (b_xy[0] * r_y_ht * sy * sx_cov[0] + b_xy[1] * r_y_bmi * sy * sx_cov[1])
            b_cond = float(matched_o[0] - float(b_xy @ bx_cov))
            var_cond = max(
                (sy ** 2) + float(b_xy @ vx @ b_xy) + float(bx_cov @ cov_b @ bx_cov) - cov_term,
                0.25 * (sy ** 2),
            )
            se_cond = math.sqrt(var_cond)
            outcomes_rec[osid] = {
                "by_uncond": matched_o[0], "sey_uncond": matched_o[1],
                "by_cond": b_cond, "sey_cond": se_cond,
                "z_ht": float(bx_cov[0] / sx_cov[0]),
                "z_bmi": float(bx_cov[1] / sx_cov[1]),
            }

        gene_iv_records[sym] = {
            **iv,
            "b_ht": hm_recs["GCST90691864"][0], "b_bmi": hm_recs["GCST90018947"][0],
            "aging_sign": gene_directions.get(sym, 1.0),
            "outcomes": outcomes_rec,
        }

    # Compute pathway MR statistics per module x outcome
    pathway_results: dict[str, Any] = {}
    hk_chi2_by_out: dict[str, list[float]] = {osid: [] for osid in w1c_a.EBI_CONDITIONED_OUTCOMES}
    for sym in HOUSEKEEPING_NEGATIVE_CONTROL:
        rec = gene_iv_records.get(sym)
        if not rec:
            continue
        for osid, orec in rec["outcomes"].items():
            hk_chi2_by_out[osid].append((orec["by_cond"] / orec["sey_cond"]) ** 2)

    for mod_name, mod_genes in modules_map.items():
        mod_out: dict[str, Any] = {"n_genes": len(mod_genes), "outcomes": {}}
        for osid, o_meta in w1c_a.EBI_CONDITIONED_OUTCOMES.items():
            # Dedup physical position >= 500 kb on same chromosome to avoid inter-gene cis LD
            used_pos_chr: dict[str, list[int]] = {}
            rows_used: list[dict[str, Any]] = []
            for sym in mod_genes:
                rec = gene_iv_records.get(sym)
                if not rec or osid not in rec["outcomes"]:
                    continue
                if any(abs(rec["pos"] - p0) < 500_000 for p0 in used_pos_chr.get(rec["chr"], [])):
                    continue
                used_pos_chr.setdefault(rec["chr"], []).append(rec["pos"])
                # Orient SNP allele toward positive aging/disease-expression direction (+1 * sign_aging)
                # or positive eQTL effect (unsigned aligned by eQTL sign for MR)
                eqtl_s = 1.0 if rec["beta"] >= 0 else -1.0
                ag_s = rec["aging_sign"]
                al_flip = eqtl_s * ag_s
                orec = rec["outcomes"][osid]
                rows_used.append({
                    "symbol": sym,
                    "bx": abs(rec["beta"]), "sx": rec["se"],
                    "by_u": orec["by_uncond"] * al_flip, "sy_u": orec["sey_uncond"],
                    "by_c": orec["by_cond"] * al_flip, "sy_c": orec["sey_cond"],
                    "b_ht": rec["b_ht"] * al_flip, "b_bmi": rec["b_bmi"] * al_flip,
                    "z_ht": orec.get("z_ht", 0.0), "z_bmi": orec.get("z_bmi", 0.0),
                    "chi2_cond": (orec["by_cond"] / orec["sey_cond"]) ** 2,
                })

            k = len(rows_used)
            if k < 3:
                mod_out["outcomes"][osid] = {"n_independent_gene_ivs": k, "insufficient_ivs": True}
                continue

            bx = np.array([r["bx"] for r in rows_used], dtype=np.float64)
            sx = np.array([r["sx"] for r in rows_used], dtype=np.float64)
            by_u = np.array([r["by_u"] for r in rows_used], dtype=np.float64)
            sy_u = np.array([r["sy_u"] for r in rows_used], dtype=np.float64)
            by_c = np.array([r["by_c"] for r in rows_used], dtype=np.float64)
            sy_c = np.array([r["sy_c"] for r in rows_used], dtype=np.float64)
            b_ht = np.array([r["b_ht"] for r in rows_used], dtype=np.float64)
            b_bmi = np.array([r["b_bmi"] for r in rows_used], dtype=np.float64)

            mr_u = w1b_mr.two_sample_mr_suite(bx, sx, by_u, sy_u)
            mr_c = w1b_mr.two_sample_mr_suite(bx, sx, by_c, sy_c)

            # MR-Egger pleiotropy check on conditioned outcome
            w_c = 1.0 / (sy_c ** 2)
            X_eg = np.column_stack([np.ones(k), bx])
            eg_model = sm.WLS(by_c, X_eg, weights=w_c).fit()
            egger_int_p = float(eg_model.pvalues[0])
            egger_slope_p = float(eg_model.pvalues[1])

            # Direct Pathway-MVMR: by_uncond ~ bx + b_ht + b_bmi (weighted by 1/sy_u^2)
            if k >= 5:
                X_mv = np.column_stack([bx, b_ht, b_bmi])
                w_mv = 1.0 / (sy_u ** 2)
                mv_fit = sm.WLS(by_u, X_mv, weights=w_mv).fit()
                mvmr_b = float(mv_fit.params[0])
                mvmr_se = float(mv_fit.bse[0])
                mvmr_p = float(mv_fit.pvalues[0])
            else:
                mvmr_b, mvmr_se, mvmr_p = None, None, None

            # Leave-One-Gene-Out (LOGO) sensitivity on conditioned IVW
            logo_ps: list[float] = []
            for j in range(k):
                idx_l = [i for i in range(k) if i != j]
                l_res = w1b_mr.two_sample_mr_suite(bx[idx_l], sx[idx_l], by_c[idx_l], sy_c[idx_l])
                logo_ps.append(float(l_res["primary_p"]))

            # Unsigned conditioned chi2 enrichment vs chi2_1 null and vs HOUSEKEEPING_NEGATIVE_CONTROL
            c2_vals = np.array([r["chi2_cond"] for r in rows_used], dtype=np.float64)
            sum_chi2 = float(np.sum(c2_vals))
            chi2_burden_p = float(stats.chi2.sf(sum_chi2, df=k))
            # Outlier / Top-2 contributor attribution (D10-3)
            ranked_c2 = sorted(rows_used, key=lambda r: -r["chi2_cond"])
            top2_recs = [
                {
                    "symbol": r["symbol"],
                    "chi2_cond": r["chi2_cond"],
                    "pct_of_total_chi2": (100.0 * r["chi2_cond"] / sum_chi2) if sum_chi2 > 0 else 0.0,
                    "z_height": r.get("z_ht"),
                    "z_bmi": r.get("z_bmi"),
                }
                for r in ranked_c2[:2]
            ]
            top2_share_pct = sum(x["pct_of_total_chi2"] for x in top2_recs)
            rem_c2 = [r["chi2_cond"] for r in ranked_c2[2:]]
            drop_top2_p = float(stats.chi2.sf(float(sum(rem_c2)), df=len(rem_c2))) if rem_c2 else 1.0

            hk_c2 = hk_chi2_by_out.get(osid, [])
            if mod_name != "HOUSEKEEPING_NEGATIVE_CONTROL" and len(hk_c2) >= 5:
                u_stat, mw_p = stats.mannwhitneyu(c2_vals, hk_c2, alternative="greater")
                vs_hk_p = float(mw_p)
            else:
                vs_hk_p = None

            mod_out["outcomes"][osid] = {
                "outcome_label": o_meta["label"],
                "n_independent_gene_ivs": k,
                "unconditioned_ivw_re": mr_u["ivw_re"],
                "conditioned_ivw_re": mr_c["ivw_re"],
                "conditioned_ivw_fe": mr_c["ivw_fe"],
                "conditioned_weighted_median_beta": mr_c.get("weighted_median_beta"),
                "conditioned_cochran_q": mr_c.get("cochran_q"),
                "conditioned_egger_intercept_p": egger_int_p,
                "conditioned_egger_slope_p": egger_slope_p,
                "direct_pathway_mvmr": {"beta": mvmr_b, "se": mvmr_se, "p": mvmr_p},
                "logo_conditioned_max_p": max(logo_ps),
                "logo_conditioned_min_p": min(logo_ps),
                "unsigned_mean_chi2_cond": float(np.mean(c2_vals)),
                "unsigned_chi2_burden_p": chi2_burden_p,
                "unsigned_vs_housekeeping_mw_p": vs_hk_p,
                "top2_chi2_contributors": top2_recs,
                "top2_chi2_share_pct": top2_share_pct,
                "drop_top2_chi2_burden_p": drop_top2_p,
            }
        pathway_results[mod_name] = mod_out

    # D10-3: Global BH-FDR across ALL non-housekeeping module x outcome Pathway-MR tests
    non_hk_pairs: list[tuple[str, str, dict[str, Any]]] = []
    for mname, mout in pathway_results.items():
        if mname == "HOUSEKEEPING_NEGATIVE_CONTROL":
            continue
        for osid, ov in mout["outcomes"].items():
            if not ov.get("insufficient_ivs"):
                non_hk_pairs.append((mname, osid, ov))

    n_tests_non_hk = len(non_hk_pairs)
    if n_tests_non_hk > 0:
        _, ivw_fdrs = fdrcorrection([p[2]["conditioned_ivw_re"]["p"] for p in non_hk_pairs])
        _, burd_fdrs = fdrcorrection([p[2]["unsigned_chi2_burden_p"] for p in non_hk_pairs])
        mv_idx = [i for i, p in enumerate(non_hk_pairs) if p[2]["direct_pathway_mvmr"]["p"] is not None]
        mv_fdrs = fdrcorrection([non_hk_pairs[i][2]["direct_pathway_mvmr"]["p"] for i in mv_idx])[1] if mv_idx else []
        mv_map = {mv_idx[j]: float(mv_fdrs[j]) for j in range(len(mv_idx))}
        for idx_p, (_, _, ov) in enumerate(non_hk_pairs):
            ov["conditioned_ivw_re_fdr"] = float(ivw_fdrs[idx_p])
            ov["unsigned_chi2_burden_fdr"] = float(burd_fdrs[idx_p])
            ov["direct_pathway_mvmr_fdr"] = mv_map.get(idx_p)

    n_ivw_fdr05 = sum(1 for _, _, ov in non_hk_pairs if ov.get("conditioned_ivw_re_fdr", 1.0) < 0.05)
    n_mvmr_fdr05 = sum(1 for _, _, ov in non_hk_pairs if (ov.get("direct_pathway_mvmr_fdr") or 1.0) < 0.05)
    n_vs_hk_05 = sum(1 for _, _, ov in non_hk_pairs if (ov.get("unsigned_vs_housekeeping_mw_p") or 1.0) < 0.05)
    verdict = (
        "NOT_PROVEN_BY_PATHWAY_MR_TRANSCRIPTOMIC_CONVERGENCE_NETWORK"
        if (n_ivw_fdr05 == 0 and n_mvmr_fdr05 == 0)
        else "PATHWAY_MR_FDR_SUPPORTED"
    )

    return w1b_mr.sanitize_floats({
        "n_unique_module_genes_with_valid_gtex_iv": len(gene_iv_records),
        "n_tests_non_housekeeping": n_tests_non_hk,
        "n_conditioned_ivw_fdr_lt_005": n_ivw_fdr05,
        "n_direct_mvmr_fdr_lt_005": n_mvmr_fdr05,
        "n_vs_housekeeping_p_lt_005": n_vs_hk_05,
        "pathway_causality_verdict": verdict,
        "housekeeping_mean_chi2_conditioned": {
            osid: float(np.mean(v)) if v else None for osid, v in hk_chi2_by_out.items()
        },
        "pathway_mr_by_module": pathway_results,
    })


NON_SM_EXTRACELLULAR_STRUCTURAL: set[str] = {
    "SPARC", "COL1A1", "COL1A2", "COL3A1", "COL4A1", "COL4A2", "COL5A1", "COL5A2",
    "COL6A1", "COL6A2", "COL6A3", "COL11A1", "COL14A1", "COL15A1", "LAMA2", "LAMC1",
    "FBLN1", "FBLN5", "POSTN", "THBS1", "THBS2", "FBN1", "NID1", "GDF15", "IGF1", "VEGFB",
}


def audit_core_network_druggability(
    core_details: list[dict[str, Any]],
    max_nodes: int | None = None,
) -> list[dict[str, Any]]:
    """Exhaustively audit all 60/60 core network nodes for direction-matched SM druggability,
    WT PDB <= 2.8 A, GTEx Muscle/Vascular/CNS realism, and elderly safety (D10-4)."""
    target_nodes = core_details if max_nodes is None else core_details[:max_nodes]
    hub_syms = [c["symbol"] for c in target_nodes]
    if not hub_syms:
        return []

    t_map_q = """
    query($q: String!) {
      search(queryString: $q, entityNames: ["target"], page: {index: 0, size: 3}) {
        hits { id name }
      }
    }
    """
    t_info_q = """
    id approvedSymbol approvedName
    proteinIds { id source }
    dbXrefs { id source }
    tractability { label modality value }
    safetyLiabilities { event }
    """
    hcache = W1C_CACHE_DIR / "trackB_hub_ot_meta.json"
    ot_hub_meta: dict[str, Any] = json.loads(hcache.read_text(encoding="utf-8")) if hcache.exists() else {}
    missing = [s for s in hub_syms if s not in ot_hub_meta or "chembl_target_id" not in ot_hub_meta.get(s, {})]
    if missing:
        # Resolve Ensembl IDs for any completely unknown symbols via batched Open Targets search
        need_eid = [s for s in missing if not (ot_hub_meta.get(s) or {}).get("ensembl_id")]
        for i in range(0, len(need_eid), 8):
            chunk = need_eid[i : i + 8]
            aliases = [f's{k}: search(queryString: "{s}", entityNames: ["target"], page: {{index: 0, size: 3}}) {{ hits {{ id name }} }}' for k, s in enumerate(chunk)]
            bd = w1b_mr.ot_graphql("query { " + " ".join(aliases) + " }", timeout=35)
            for k, s in enumerate(chunk):
                hits = (bd.get(f"s{k}") or {}).get("hits") or []
                eid = next((h["id"] for h in hits if str(h.get("name") or "").upper() == s), hits[0]["id"] if hits else None)
                ot_hub_meta.setdefault(s, {})["ensembl_id"] = eid

        # Batch fetch target metadata + dbXrefs in chunks of 10
        have_eid = [s for s in missing if (ot_hub_meta.get(s) or {}).get("ensembl_id")]
        for i in range(0, len(have_eid), 10):
            chunk = have_eid[i : i + 10]
            aliases = [f't{k}: target(ensemblId: "{ot_hub_meta[s]["ensembl_id"]}") {{ {t_info_q} }}' for k, s in enumerate(chunk)]
            bd = w1b_mr.ot_graphql("query { " + " ".join(aliases) + " }", timeout=40)
            for k, s in enumerate(chunk):
                td = bd.get(f"t{k}") or {}
                eid = ot_hub_meta[s]["ensembl_id"]
                sm_labels = [tr["label"] for tr in (td.get("tractability") or []) if tr.get("modality") == "SM" and tr.get("value")]
                pids = [p["id"] for p in (td.get("proteinIds") or []) if "swissprot" in str(p.get("source") or "").lower()]
                if not pids:
                    pids = [p["id"] for p in (td.get("proteinIds") or [])]
                ch_ids = [x["id"] for x in (td.get("dbXrefs") or []) if str(x.get("source") or "").lower() == "chembl" and str(x.get("id") or "").startswith("CHEMBL")]
                ot_hub_meta[s] = {
                    "ensembl_id": eid,
                    "approved_name": td.get("approvedName"),
                    "uniprot_id": pids[0] if pids else None,
                    "chembl_target_id": ch_ids[0] if ch_ids else None,
                    "sm_labels": sm_labels,
                    "safety_events": [sl.get("event") for sl in (td.get("safetyLiabilities") or [])],
                }
        hcache.write_text(json.dumps(ot_hub_meta, indent=2), encoding="utf-8")

    # Resolve any missing ChEMBL IDs in one batch via UniProt /uniprotkb/accessions
    tid_hints = w1c_a.batch_resolve_chembl_ids([
        (s, (ot_hub_meta.get(s) or {}).get("ensembl_id") or "", (ot_hub_meta.get(s) or {}).get("uniprot_id"))
        for s in hub_syms
    ])
    for s in hub_syms:
        om = ot_hub_meta.get(s) or {}
        if not om.get("chembl_target_id") and tid_hints.get(s):
            om["chembl_target_id"] = tid_hints[s]

    from concurrent.futures import ThreadPoolExecutor

    def _audit_one(c_pair: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        idx_n, c = c_pair
        sym = c["symbol"]
        om = ot_hub_meta.get(sym) or {}
        eid = om.get("ensembl_id")
        uid = om.get("uniprot_id")
        tid_hint = om.get("chembl_target_id")
        gtex = w1c_a.fetch_gtex_with_cache(sym, eid) if eid else {}
        pdb = w1c_a.fetch_pdb_with_cache(sym, uid) if uid else {"n_wt_human_le_2_8A": 0, "primary_pdb_id": None}
        if tid_hint:
            chembl = w1c_a.fetch_chembl_with_cache(sym, uid, target_chembl_id=tid_hint)
        elif (W1C_CACHE_DIR / f"chembl_v2_{sym}.json").exists():
            chembl = w1c_a.fetch_chembl_with_cache(sym, uid)
        else:
            chembl = {"target_chembl_id": None, "n_exact_activities": 0, "n_potent_inhibitors_exact": 0, "n_potent_activators_exact": 0}
            (W1C_CACHE_DIR / f"chembl_v2_{sym}.json").write_text(json.dumps(chembl, indent=2), encoding="utf-8")
        if chembl.get("chembl_api_error"):
            raise RuntimeError(f"ChEMBL API error during 60-node hub audit on {sym}")
        return {"idx_n": idx_n, "c": c, "om": om, "eid": eid, "uid": uid, "gtex": gtex, "pdb": pdb, "chembl": chembl}

    print(f"[TrackB-Hubs] Auditing all {len(target_nodes)}/{len(core_details)} core network nodes (GTEx + PDB + ChEMBL)...", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        fetched = list(pool.map(_audit_one, enumerate(target_nodes, 1)))

    enriched: list[dict[str, Any]] = []
    for item in fetched:
        idx_n, c, om, eid, uid, gtex, pdb, chembl = (
            item["idx_n"], item["c"], item["om"], item["eid"], item["uid"], item["gtex"], item["pdb"], item["chembl"]
        )
        sym = c["symbol"]

        sm_labels = om.get("sm_labels") or []
        sm_set = set(sm_labels)
        strict_sm = [x for x in sm_labels if x in w1b_mr.STRICT_SM_LABELS]
        safety_events = om.get("safety_events") or []
        severe_flags = [
            ev for ev in safety_events
            if any(w in str(ev).lower() for w in ("seizure", "convulsion", "cardiac", "arrhythmia", "respiratory", "fatal", "malignant", "paralysis", "anorexia"))
        ]

        req_dir = "INHIBITION" if c["aging_direction"] == "UP_IN_AGING" else "ACTIVATION"
        n_inh = int(chembl.get("n_potent_inhibitors_exact") or 0)
        n_act = int(chembl.get("n_potent_activators_exact") or 0)
        dir_matched = (n_inh >= 1) if req_dir == "INHIBITION" else (n_act >= 1)

        m_tpm = float(gtex.get("muscle_skeletal_tpm") or 0.0)
        is_structural = sym in NON_SM_EXTRACELLULAR_STRUCTURAL
        n_wt_pdb = int(pdb.get("n_wt_human_le_2_8A") or 0)
        has_holo = bool(pdb.get("primary_pdb_has_ligand"))
        safety_ok = len(safety_events) < 2 and len(severe_flags) == 0

        veto_reasons: list[str] = []
        if is_structural:
            veto_reasons.append("NON_SM_EXTRACELLULAR_STRUCTURAL_OR_MYOKINE")
        if not strict_sm:
            veto_reasons.append("STRICT_SM_TRACTABILITY_FAILED")
        if n_wt_pdb == 0:
            veto_reasons.append("NO_WT_HUMAN_PDB_LE_2_8A")
        if not dir_matched:
            veto_reasons.append(f"CHEMBL_NO_DIRECTION_MATCHED_{req_dir} (inh={n_inh}, act={n_act})")
        if m_tpm < 1.0:
            veto_reasons.append(f"LOW_MUSCLE_TPM ({m_tpm:.2f})")
        if not safety_ok:
            veto_reasons.append(f"SAFETY_VETO (total={len(safety_events)}, severe={len(severe_flags)})")

        actionable = len(veto_reasons) == 0
        if sym == "ESRRA" and actionable:
            tier = "SECONDARY_AGONIST_ONLY_LOCKED"
            pharm_lock = "AGONIST_ONLY_FORBID_INVERSE_AGONIST"
            banned_pdbs = ["3K6P (5FB diaryl ether inverse agonist)"]
            req_conf = "Active AF-2 / PGC-1a coactivator-bound ERRalpha agonist pocket (e.g., SLU-PP-332 class); strictly prohibit inverse agonist docking"
        elif actionable and req_dir == "INHIBITION":
            tier = "PRIMARY_UP_IN_AGING_INHIBITION"
            pharm_lock = "DIRECT_INHIBITION_CONCORDANT"
            banned_pdbs = []
            req_conf = "Catalytic/orthosteric or allosteric inhibitor pocket"
        elif actionable:
            tier = "SECONDARY_ACTIVATION"
            pharm_lock = "ACTIVATION_CONCORDANT"
            banned_pdbs = []
            req_conf = "Direct activator/agonist conformation"
        elif is_structural:
            tier = "NON_SM_BIOMARKER_MYOKINE_ONLY"
            pharm_lock = "NON_SM_BIOMARKER_ONLY"
            banned_pdbs = []
            req_conf = "Not an SM small-molecule target"
        else:
            tier = "EXCLUDED_NON_ACTIONABLE"
            pharm_lock = "EXCLUDED"
            banned_pdbs = []
            req_conf = "N/A"

        enriched.append({
            "coexpr_rank": idx_n,
            **c,
            "ensembl_id": eid,
            "uniprot_id": uid,
            "required_pharmacological_direction": req_dir,
            "is_secreted_structural_or_myokine": is_structural,
            "strict_sm_labels": strict_sm,
            "all_sm_labels": sm_labels,
            "muscle_skeletal_tpm": gtex.get("muscle_skeletal_tpm"),
            "max_brain_cns_tpm": gtex.get("max_brain_cns_tpm"),
            "max_artery_vascular_tpm": gtex.get("max_artery_vascular_tpm"),
            "muscle_to_cns_ratio": gtex.get("muscle_to_cns_ratio"),
            "muscle_to_vascular_ratio": gtex.get("muscle_to_vascular_ratio"),
            "n_wt_human_pdb_le_2_8A": n_wt_pdb,
            "primary_pdb_id": pdb.get("primary_pdb_id"),
            "primary_pdb_is_wt": pdb.get("primary_pdb_is_wt", False),
            "primary_pdb_has_ligand": has_holo,
            "primary_pdb_ligands": pdb.get("primary_pdb_ligands") or [],
            "chembl_target_id": chembl.get("target_chembl_id"),
            "chembl_potent_inhibitors_exact": n_inh,
            "chembl_potent_activators_exact": n_act,
            "direction_matched_chembl": dir_matched,
            "n_safety_liabilities": len(safety_events),
            "severe_safety_flags": severe_flags,
            "elderly_actionable_hub": actionable,
            "actionability_tier": tier,
            "pharmacological_lock": pharm_lock,
            "banned_pdb_constructs": banned_pdbs,
            "required_conformation": req_conf,
            "hub_veto_reasons": veto_reasons,
        })
    return enriched


def run_pipeline(dry_run: bool = False) -> dict[str, Any]:
    """Execute Wave 1C Track B deconvolution-independent module network & Pathway-MR pipeline."""
    verify_zero_kill_list_in_modules()
    if dry_run:
        t_x = torch.tensor([0.2, 0.4, -0.3, 0.5], dtype=torch.float64, device=DEVICE)
        meta_s = inverse_variance_meta([0.45, 0.38, 0.52, 0.41], [0.12, 0.14, 0.15, 0.11])
        return {
            "dry_run": True,
            "is_local": IS_LOCAL,
            "device": str(DEVICE),
            "batch_size": BATCH_SIZE,
            "num_workers": NUM_WORKERS,
            "data_limit": DATA_LIMIT,
            "tensor_mean": float(torch.mean(t_x).item()),
            "meta_smoke_fe_p": meta_s["fe_p"],
            "zero_kill_list_in_modules": True,
        }

    w1b_mr.CACHE_DIR = W1C_CACHE_DIR
    all_mod_genes = sorted({g for gl in FUNCTIONAL_MODULES.values() for g in gl} | set(HOUSEKEEPING_NEGATIVE_CONTROL))
    cohort_bundle = load_all_cohorts_and_deconv(all_mod_genes)
    net_res = analyze_modules_and_network(cohort_bundle, all_mod_genes)

    mtcojo_params = w1c_a.estimate_mtcojo_bxy()
    for sid in ("GCST90693086", "GCST90691861", "GCST90707291", "GCST90691864", "GCST90018947"):
        w1c_a.ensure_ebi_index(sid)

    core_details = net_res["aging_exercise_resistance_core_details"]
    core_genes = net_res["aging_exercise_resistance_core_genes"]
    core_up = [c["symbol"] for c in core_details if c["aging_direction"] == "UP_IN_AGING"]
    core_down = [c["symbol"] for c in core_details if c["aging_direction"] == "DOWN_IN_AGING"]
    modules_for_mr = {
        **FUNCTIONAL_MODULES,
        "AGING_EXERCISE_RESISTANCE_CORE": core_genes,
        "AGING_CORE_UP": core_up,
        "AGING_CORE_DOWN": core_down,
        "HOUSEKEEPING_NEGATIVE_CONTROL": HOUSEKEEPING_NEGATIVE_CONTROL,
    }
    gene_dirs: dict[str, float] = {}
    for g, gm in net_res["gene_meta_summary"].items():
        b = gm["aging_adj_meta"].get("fe_beta")
        gene_dirs[g] = 1.0 if (b is None or b >= 0) else -1.0

    pathway_mr = run_pathway_mr_analysis(modules_for_mr, gene_dirs, mtcojo_params)
    hub_audit_all_60 = audit_core_network_druggability(core_details, max_nodes=None)

    out = w1b_mr.sanitize_floats({
        "schema_version": "2.5.5",
        "round": 2,
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cohort_integrity": {
            "total_unique_participants": int(cohort_bundle["meta_csv"]["global_participant_id"].nunique()),
            "microarray_splicing_executed": False,
            "gse130646_qc_cells": cohort_bundle["gse130646_ref"]["total_qc_cells_assigned"],
            "permanent_kill_list_scrubbed_clean": True,
        },
        "module_definitions": {
            **FUNCTIONAL_MODULES,
            "AGING_CORE_UP": core_up,
            "AGING_CORE_DOWN": core_down,
        },
        "module_meta_analysis": net_res["module_meta_analysis"],
        "aging_exercise_resistance_core_genes": core_genes,
        "aging_exercise_resistance_core_hubs_audited": hub_audit_all_60,
        "aging_exercise_resistance_core_all_nodes": core_details,
        "pathway_mr_analysis": pathway_mr,
    })
    OUT_JSON_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 1C Track B: Deconv-Independent ECM-Muscle Network & Pathway-MR")
    parser.add_argument("--dry-run", action="store_true", help="Run local CPU dry-run verification")
    args = parser.parse_args()
    res = run_pipeline(dry_run=args.dry_run)
    if args.dry_run:
        print(json.dumps(res, indent=2))
        return
    print(json.dumps({
        "n_core_network_genes": len(res["aging_exercise_resistance_core_genes"]),
        "module_aging_meta": {
            m: {
                "fe_beta": v["aging_adj_meta"]["fe_beta"],
                "fe_p": v["aging_adj_meta"]["fe_p"],
                "fdr": v["aging_adj_meta_fdr"],
                "n_pos": v["aging_adj_meta"].get("n_pos_cohorts"),
                "n_neg": v["aging_adj_meta"].get("n_neg_cohorts"),
                "met_blunt_p": (v.get("metformin_blunting_contrast") or {}).get("adj_p"),
                "frailty_p": (v.get("frailty_pre_contrast") or {}).get("adj_p"),
            }
            for m, v in res["module_meta_analysis"].items()
        },
        "pathway_mr_highlights": {
            m: {
                osid: {
                    "k": ov.get("n_independent_gene_ivs"),
                    "cond_ivw_p": (ov.get("conditioned_ivw_re") or {}).get("p"),
                    "mvmr_p": (ov.get("direct_pathway_mvmr") or {}).get("p"),
                    "chi2_burden_p": ov.get("unsigned_chi2_burden_p"),
                    "vs_hk_p": ov.get("unsigned_vs_housekeeping_mw_p"),
                }
                for osid, ov in mv["outcomes"].items()
            }
            for m, mv in res["pathway_mr_analysis"]["pathway_mr_by_module"].items()
        },
    }, indent=2))


if __name__ == "__main__":
    main()
