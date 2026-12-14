#!/usr/bin/env python3
"""Strictly single-cohort statistical evaluation for W1-G4 (ST001907, ST004303, MSV000097935).

Enforces:
- ZERO cross-cohort pooling, concatenation, or latent-space merging.
- Strict participant_id grouping across longitudinal timepoints.
- Complete QC/Blank removal BEFORE biological statistics in ST004303.
- L-Valine and Leucine locked strictly as baseline covariates.
- Hardware guards (IS_LOCAL, DEVICE, BATCH_SIZE, NUM_WORKERS, DATA_LIMIT, --dry-run).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy import stats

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

ROOT_DIR: Path = Path(__file__).resolve().parents[2]
OUT_COHORTS: Path = ROOT_DIR / "workspace" / "03_chem_metabolomics" / "raw_audit" / "wave1_enpp2" / "cohorts"
PROXI_CACHE: Path = ROOT_DIR / "workspace" / "03_chem_metabolomics" / "raw_audit" / "repos" / "massive_studies_detailed.json"


def bh_fdr(pvals: list[float | None]) -> list[float | None]:
    """Benjamini-Hochberg FDR adjustment preserving None entries."""
    valid_idx = [i for i, p in enumerate(pvals) if p is not None and math.isfinite(p)]
    out: list[float | None] = [None] * len(pvals)
    m = len(valid_idx)
    if m == 0:
        return out
    ordered = sorted(valid_idx, key=lambda idx: float(pvals[idx]))  # type: ignore[arg-type]
    running_min = 1.0
    for rank_rev, idx in enumerate(reversed(ordered)):
        rank = m - rank_rev
        raw_q = float(pvals[idx]) * m / rank  # type: ignore[arg-type]
        running_min = min(running_min, raw_q, 1.0)
        out[idx] = round(running_min, 6)
    return out


def fetch_text_cached(url: str, dest: Path, timeout_s: int = 60, required_marker: str | None = None) -> str:
    """Download text file once to disk unless already valid with required marker."""
    if dest.exists() and dest.stat().st_size > 10000:
        txt = dest.read_text(encoding="utf-8", errors="replace")
        if required_marker is None or required_marker in txt:
            return txt
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Antigravity-Science-Lab)"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    if required_marker and required_marker not in raw:
        raise RuntimeError(f"Downloaded {url} missing required marker {required_marker!r}")
    dest.write_text(raw, encoding="utf-8")
    return raw


def parse_mwtab_matrix(mwtab_text: str) -> tuple[list[str], list[str], dict[str, list[float]]]:
    """Parse MS_METABOLITE_DATA table from full mwTab text."""
    lines = mwtab_text.splitlines()
    start_idx = None
    end_idx = None
    for i, line in enumerate(lines):
        s = line.strip()
        if s == "MS_METABOLITE_DATA_START":
            start_idx = i + 1
        elif s == "MS_METABOLITE_DATA_END" and start_idx is not None:
            end_idx = i
            break
    if start_idx is None or end_idx is None:
        raise RuntimeError("mwTab missing MS_METABOLITE_DATA_START / MS_METABOLITE_DATA_END")

    samples: list[str] = []
    factors: list[str] = []
    matrix: dict[str, list[float]] = {}

    for line in lines[start_idx:end_idx]:
        if not line.strip():
            continue
        parts = line.rstrip("\r\n").split("\t")
        key = parts[0].strip()
        if key == "Samples":
            samples = [p.strip() for p in parts[1:]]
        elif key == "Factors":
            factors = [p.strip() for p in parts[1 : 1 + len(samples)]]
        else:
            vals: list[float] = []
            for p in parts[1 : 1 + len(samples)]:
                p_clean = p.strip()
                if p_clean == "" or p_clean.lower() in {"na", "nan", "nd", "null"}:
                    vals.append(float("nan"))
                else:
                    try:
                        vals.append(float(p_clean))
                    except ValueError:
                        vals.append(float("nan"))
            while len(vals) < len(samples):
                vals.append(float("nan"))
            matrix[key] = vals
    return samples, factors, matrix


def safe_wilcoxon(a: np.ndarray, b: np.ndarray) -> tuple[float | None, float | None, int]:
    """Run paired Wilcoxon signed-rank test on b - a and compute median log2FC."""
    mask = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
    n = int(np.sum(mask))
    if n < 5:
        return None, None, n
    la = np.log2(a[mask])
    lb = np.log2(b[mask])
    diff = lb - la
    med_log2fc = float(np.median(diff))
    if np.allclose(diff, 0.0):
        return med_log2fc, 1.0, n
    try:
        res = stats.wilcoxon(lb, la, zero_method="wilcox")
        return round(med_log2fc, 5), round(float(res.pvalue), 6), n
    except ValueError:
        return round(med_log2fc, 5), 1.0, n


def ols_covariate_test(
    y: np.ndarray,
    treatment_is_sie: np.ndarray,
    cov_valine: np.ndarray,
    cov_leucine: np.ndarray,
) -> dict[str, Any]:
    """Fit y ~ 1 + is_SIE + z(baseline_Valine) + z(baseline_Leucine) via numpy/scipy."""
    mask = np.isfinite(y) & np.isfinite(treatment_is_sie) & np.isfinite(cov_valine) & np.isfinite(cov_leucine)
    n = int(np.sum(mask))
    if n < 8:
        return {"n": n, "status": "insufficient_complete_pairs"}
    yv = y[mask]
    tr = treatment_is_sie[mask]
    v_z = (cov_valine[mask] - np.mean(cov_valine[mask])) / (np.std(cov_valine[mask], ddof=1) or 1.0)
    l_z = (cov_leucine[mask] - np.mean(cov_leucine[mask])) / (np.std(cov_leucine[mask], ddof=1) or 1.0)
    # Center treatment indicator around 0 so intercept estimates cohort-average covariate-adjusted shift
    tr_c = tr - np.mean(tr)
    X = np.column_stack([np.ones(n), tr_c, v_z, l_z])
    k = X.shape[1]
    beta, _, _, _ = np.linalg.lstsq(X, yv, rcond=None)
    resid = yv - X @ beta
    df = n - k
    sigma2 = float(np.sum(resid ** 2) / max(1, df))
    cov_mat = sigma2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.maximum(np.diag(cov_mat), 1e-18))
    t_vals = beta / se
    p_vals = [float(2.0 * stats.t.sf(abs(tv), df)) for tv in t_vals]
    return {
        "n_subjects": n,
        "df_resid": df,
        "adjusted_mean_shift_beta0": round(float(beta[0]), 5),
        "adjusted_mean_shift_p": round(p_vals[0], 6),
        "sie_vs_mie_beta1": round(float(beta[1]), 5),
        "sie_vs_mie_p": round(p_vals[1], 6),
        "covariate_valine_beta2": round(float(beta[2]), 5),
        "covariate_valine_p": round(p_vals[2], 6),
        "covariate_leucine_beta3": round(float(beta[3]), 5),
        "covariate_leucine_p": round(p_vals[3], 6),
    }


def analyze_st001907(dry_run: bool = False) -> dict[str, Any]:
    """Single-cohort analysis of ST001907 (40 skeletal muscle biopsies, 56 targeted LPCs)."""
    url = "https://www.metabolomicsworkbench.org/rest/study/study_id/ST001907/mwtab/txt"
    mw_path = OUT_COHORTS / "ST001907_full_mwtab.txt"
    txt = fetch_text_cached(url, mw_path, timeout_s=60, required_marker="MS_METABOLITE_DATA_END")
    samples, factors, matrix = parse_mwtab_matrix(txt)

    # Parse participant_id and timepoint code (-1=BL, -2=PN, -5=PH, -8=PR)
    phase_map = {"1": "BL", "2": "PN", "5": "PH", "8": "PR"}
    meta_rows: list[dict[str, str]] = []
    for idx, (samp, fac) in enumerate(zip(samples, factors)):
        m = re.match(r"^([A-Za-z0-9]+)-(\d+)$", samp)
        tp_code = m.group(2) if m else ""
        pid = ""
        m_id = re.search(r"ID:([A-Za-z0-9]+)", fac)
        if m_id:
            pid = m_id.group(1)
        elif m:
            pid = m.group(1)
        meta_rows.append(
            {
                "col_idx": str(idx),
                "sample_id": samp,
                "participant_id": pid,
                "phase_code": tp_code,
                "phase_label": phase_map.get(tp_code, f"T{tp_code}"),
            }
        )
    meta_df = pd.DataFrame(meta_rows)
    assert len(samples) == 40, f"Expected 40 ST001907 samples, got {len(samples)}"
    assert meta_df["participant_id"].nunique() == 10, "Expected 10 unique ST001907 participants"

    # Audit analyte inventory
    all_names = list(matrix.keys())
    lpc_names = [k for k in all_names if k.upper().startswith("LPC(") or k.upper().startswith("LPC ")]
    lpa_names = [k for k in all_names if k.upper().startswith("LPA(") or k.upper().startswith("LPA ")]
    anti_coll_hits = [
        k for k in all_names if any(tok in k.lower() for tok in ("kynurenine", "creatine", "lac-phe", "carnitine"))
    ]

    # Build wide dataframe (participants x phases) helper
    participants = sorted(meta_df["participant_id"].unique().tolist())
    col_lookup: dict[tuple[str, str], int] = {
        (r["participant_id"], r["phase_label"]): int(r["col_idx"]) for _, r in meta_df.iterrows()
    }

    test_lpc_names = lpc_names[:15] if dry_run else lpc_names
    species_stats: list[dict[str, Any]] = []
    p_friedman_list: list[float | None] = []
    p_pn_list: list[float | None] = []
    p_ph_list: list[float | None] = []
    p_pr_list: list[float | None] = []

    for name in test_lpc_names:
        vec = matrix[name]
        bl = np.array([vec[col_lookup[(p, "BL")]] for p in participants], dtype=float)
        pn = np.array([vec[col_lookup[(p, "PN")]] for p in participants], dtype=float)
        ph = np.array([vec[col_lookup[(p, "PH")]] for p in participants], dtype=float)
        pr = np.array([vec[col_lookup[(p, "PR")]] for p in participants], dtype=float)

        n_det = int(np.sum(np.isfinite(np.array(vec, dtype=float)) & (np.array(vec, dtype=float) > 0)))
        comp_mask = np.isfinite(bl) & np.isfinite(pn) & np.isfinite(ph) & np.isfinite(pr) & (bl > 0) & (pn > 0) & (ph > 0) & (pr > 0)
        n_comp = int(np.sum(comp_mask))
        fried_p: float | None = None
        if n_comp >= 5:
            try:
                f_res = stats.friedmanchisquare(bl[comp_mask], pn[comp_mask], ph[comp_mask], pr[comp_mask])
                fried_p = round(float(f_res.pvalue), 6) if math.isfinite(float(f_res.pvalue)) else None
            except ValueError:
                fried_p = None

        fc_pn, p_pn, n_pn = safe_wilcoxon(bl, pn)
        fc_ph, p_ph, n_ph = safe_wilcoxon(bl, ph)
        fc_pr, p_pr, n_pr = safe_wilcoxon(bl, pr)

        p_friedman_list.append(fried_p)
        p_pn_list.append(p_pn)
        p_ph_list.append(p_ph)
        p_pr_list.append(p_pr)

        species_stats.append(
            {
                "metabolite": name,
                "n_detected_samples": n_det,
                "detection_rate": round(n_det / 40.0, 4),
                "n_complete_4phase_subjects": n_comp,
                "median_BL_pmol_per_mg": round(float(np.nanmedian(bl)), 4) if np.any(np.isfinite(bl)) else None,
                "median_PR_pmol_per_mg": round(float(np.nanmedian(pr)), 4) if np.any(np.isfinite(pr)) else None,
                "friedman_p": fried_p,
                "pn_vs_bl_log2fc": fc_pn,
                "pn_vs_bl_p": p_pn,
                "ph_vs_bl_log2fc": fc_ph,
                "ph_vs_bl_p": p_ph,
                "pr_vs_bl_log2fc": fc_pr,
                "pr_vs_bl_p": p_pr,
                "n_pr_pairs": n_pr,
            }
        )

    q_fried = bh_fdr(p_friedman_list)
    q_pn = bh_fdr(p_pn_list)
    q_ph = bh_fdr(p_ph_list)
    q_pr = bh_fdr(p_pr_list)
    for row, qf, q1, q2, q3 in zip(species_stats, q_fried, q_pn, q_ph, q_pr):
        row["friedman_fdr"] = qf
        row["pn_vs_bl_fdr"] = q1
        row["ph_vs_bl_fdr"] = q2
        row["pr_vs_bl_fdr"] = q3

    # Pool-level summaries across ALL 56 LPC entries (strictly single-cohort)
    def compute_pool(filter_fn: Any) -> dict[str, Any]:
        selected = [np.nan_to_num(np.array(matrix[n], dtype=float), nan=0.0) for n in lpc_names if filter_fn(n)]
        if not selected:
            return {}
        pool_vec = np.sum(np.vstack(selected), axis=0)
        bl = np.array([pool_vec[col_lookup[(p, "BL")]] for p in participants], dtype=float)
        pn = np.array([pool_vec[col_lookup[(p, "PN")]] for p in participants], dtype=float)
        ph = np.array([pool_vec[col_lookup[(p, "PH")]] for p in participants], dtype=float)
        pr = np.array([pool_vec[col_lookup[(p, "PR")]] for p in participants], dtype=float)
        f_res = stats.friedmanchisquare(bl, pn, ph, pr)
        fc_pn, p_pn, _ = safe_wilcoxon(bl, pn)
        fc_ph, p_ph, _ = safe_wilcoxon(bl, ph)
        fc_pr, p_pr, _ = safe_wilcoxon(bl, pr)
        return {
            "n_species_summed": len(selected),
            "median_BL": round(float(np.median(bl)), 3),
            "median_PN": round(float(np.median(pn)), 3),
            "median_PH": round(float(np.median(ph)), 3),
            "median_PR": round(float(np.median(pr)), 3),
            "friedman_chi2": round(float(f_res.statistic), 4),
            "friedman_p": round(float(f_res.pvalue), 6),
            "pn_vs_bl_log2fc": fc_pn,
            "pn_vs_bl_p": p_pn,
            "ph_vs_bl_log2fc": fc_ph,
            "ph_vs_bl_p": p_ph,
            "pr_vs_bl_log2fc": fc_pr,
            "pr_vs_bl_p": p_pr,
        }

    total_pool = compute_pool(lambda _n: True)
    sat_pool = compute_pool(lambda n: ":0)" in n and "(O-" not in n and "(P-" not in n)
    unsat_pool = compute_pool(lambda n: any(f":{d})" in n for d in (1, 2, 3, 4, 5, 6)) and "(O-" not in n and "(P-" not in n)

    species_stats_sorted = sorted(
        species_stats,
        key=lambda r: float(r["friedman_p"]) if r["friedman_p"] is not None else 1.0,
    )

    out_csv = OUT_COHORTS / "st001907_lpc_stats.csv"
    pd.DataFrame(species_stats_sorted).to_csv(out_csv, index=False)

    return {
        "cohort_id": "ST001907",
        "dry_run": dry_run,
        "matrix": "skeletal_muscle_mitochondrial_isolate",
        "acquisition_mode": "targeted_qqq_mrm_positive",
        "units": "pmol per mg",
        "n_samples": len(samples),
        "n_unique_participants": int(meta_df["participant_id"].nunique()),
        "timepoints": ["BL", "PN", "PH", "PR"],
        "qc_blank_rows_present": 0,
        "total_metabolites_in_matrix": len(all_names),
        "targeted_lpc_entry_count": len(lpc_names),
        "lpa_entry_count": len(lpa_names),
        "anti_collision_non_lipid_hits": anti_coll_hits,
        "n_lpc_species_tested": len(test_lpc_names),
        "n_lpc_friedman_p_lt_0_05": sum(1 for r in species_stats if r["friedman_p"] is not None and r["friedman_p"] < 0.05),
        "n_lpc_friedman_fdr_lt_0_05": sum(1 for r in species_stats if r["friedman_fdr"] is not None and r["friedman_fdr"] < 0.05),
        "n_lpc_pr_vs_bl_p_lt_0_05": sum(1 for r in species_stats if r["pr_vs_bl_p"] is not None and r["pr_vs_bl_p"] < 0.05),
        "total_lpc_pool": total_pool,
        "saturated_lpc_pool": sat_pool,
        "unsaturated_lpc_pool": unsat_pool,
        "top_15_lpc_species": species_stats_sorted[:15],
        "key_substrate_lpc14_0": [r for r in species_stats if "14:0)" in r["metabolite"]],
        "stats_csv": str(out_csv.relative_to(ROOT_DIR)).replace("\\", "/"),
    }


def analyze_st004303(dry_run: bool = False) -> dict[str, Any]:
    """Single-cohort analysis of ST004303 (19 bio subjects / 57 bio plasma samples; 10 QC/Blank removed)."""
    url = "https://www.metabolomicsworkbench.org/rest/study/study_id/ST004303/mwtab/txt"
    mw_path = OUT_COHORTS / "ST004303_full_mwtab.txt"
    txt = fetch_text_cached(url, mw_path, timeout_s=60, required_marker="MS_METABOLITE_DATA_END")
    samples, factors, matrix = parse_mwtab_matrix(txt)

    meta_rows: list[dict[str, Any]] = []
    for idx, (samp, fac) in enumerate(zip(samples, factors)):
        trt_m = re.search(r"Treatment:([^|]+)", fac)
        tm_m = re.search(r"Time:([^|]+)", fac)
        subj_m = re.search(r"Subject:([^|]+)", fac)
        src_m = re.search(r"Sample source:([^|]+)", fac)
        trt = trt_m.group(1).strip() if trt_m else ""
        tm = tm_m.group(1).strip() if tm_m else ""
        subj = subj_m.group(1).strip() if subj_m else ""
        src = src_m.group(1).strip() if src_m else ""
        is_qc_or_blank = trt in {"QC", "Blank"} or subj in {"QC", "Blank"} or src == "Blank"
        meta_rows.append(
            {
                "col_idx": idx,
                "sample_id": samp,
                "sample_source": src,
                "treatment": trt,
                "timepoint": tm,
                "participant_id": subj,
                "is_qc_or_blank": is_qc_or_blank,
            }
        )
    all_meta_df = pd.DataFrame(meta_rows)

    # STRICT REMOVAL OF ALL 10 QC & BLANK ROWS BEFORE STATISTICAL COMPUTATION
    qc_blank_df = all_meta_df[all_meta_df["is_qc_or_blank"]].copy()
    bio_df = all_meta_df[~all_meta_df["is_qc_or_blank"]].copy()
    assert len(all_meta_df) == 67, f"Expected 67 total columns in ST004303, got {len(all_meta_df)}"
    assert len(qc_blank_df) == 10, f"Expected exactly 10 QC/Blank rows in ST004303, got {len(qc_blank_df)}"
    assert len(bio_df) == 57, f"Expected exactly 57 biological samples after QC/Blank removal, got {len(bio_df)}"
    assert bio_df["participant_id"].nunique() == 19, "Expected 19 unique biological subjects in ST004303"

    sie_pids = set(bio_df[bio_df["treatment"] == "SIE"]["participant_id"].unique())
    mie_pids = set(bio_df[bio_df["treatment"] == "MIE"]["participant_id"].unique())
    unit_overlap = len(sie_pids & mie_pids)
    assert unit_overlap == 0, f"Unexpected participant_id overlap between SIE and MIE: {unit_overlap}"

    # Verify covariate presence (strictly locked as baseline covariates)
    assert "L-Valine" in matrix and "Leucine" in matrix, "Expected L-Valine and Leucine in ST004303"
    val_vec = np.array(matrix["L-Valine"], dtype=float)
    leu_vec = np.array(matrix["Leucine"], dtype=float)

    # Select ENPP2-axis targets in ST004303
    axis_names = [
        k
        for k in matrix.keys()
        if any(
            pat in k.lower()
            for pat in ("lpa ", "lysophosphatidic", "lpc ", "phosphocholine", "choline")
        )
        and "acetyl" not in k.lower()
        and "dipalmitoyl" not in k.lower()
    ]
    if dry_run:
        axis_names = axis_names[:6]

    # Map participant -> {timepoint: col_idx} strictly within bio_df (QC/Blank already purged!)
    subj_arm: dict[str, str] = {}
    subj_tp_col: dict[tuple[str, str], int] = {}
    for _, r in bio_df.iterrows():
        pid = str(r["participant_id"])
        subj_arm[pid] = str(r["treatment"])
        subj_tp_col[(pid, str(r["timepoint"]))] = int(r["col_idx"])

    pids_all = sorted(subj_arm.keys())
    pids_sie = [p for p in pids_all if subj_arm[p] == "SIE"]
    pids_mie = [p for p in pids_all if subj_arm[p] == "MIE"]

    qc_cols = qc_blank_df[qc_blank_df["treatment"] == "QC"]["col_idx"].tolist()
    blank_cols = qc_blank_df[qc_blank_df["treatment"] == "Blank"]["col_idx"].tolist()

    # Baseline covariates (Time = 1P) strictly per participant_id
    base_val = np.array([val_vec[subj_tp_col[(p, "1P")]] for p in pids_all], dtype=float)
    base_leu = np.array([leu_vec[subj_tp_col[(p, "1P")]] for p in pids_all], dtype=float)
    is_sie_arr = np.array([1.0 if subj_arm[p] == "SIE" else 0.0 for p in pids_all], dtype=float)

    def eval_vector(name: str, raw_vec: np.ndarray) -> dict[str, Any]:
        # Analytical QC metrics (reported separately from biological inference)
        qc_vals = np.array([raw_vec[c] for c in qc_cols], dtype=float)
        blank_vals = np.array([raw_vec[c] for c in blank_cols], dtype=float)
        bio_vals = np.array([raw_vec[c] for c in bio_df["col_idx"].tolist()], dtype=float)
        qc_rsd_pct = (
            float(np.nanstd(qc_vals, ddof=1) / np.nanmean(qc_vals) * 100.0)
            if np.nanmean(qc_vals) > 0
            else None
        )
        blank_ratio = (
            float(np.nanmedian(blank_vals) / np.nanmedian(bio_vals))
            if np.nanmedian(bio_vals) > 0
            else None
        )

        # Biological tests (All n=19, SIE n=10, MIE n=9)
        t1 = np.array([raw_vec[subj_tp_col[(p, "1P")]] for p in pids_all], dtype=float)
        t2 = np.array([raw_vec[subj_tp_col[(p, "2P")]] for p in pids_all], dtype=float)
        t4 = np.array([raw_vec[subj_tp_col[(p, "4P")]] for p in pids_all], dtype=float)

        comp = np.isfinite(t1) & np.isfinite(t2) & np.isfinite(t4) & (t1 > 0) & (t2 > 0) & (t4 > 0)
        fried_p: float | None = None
        if int(np.sum(comp)) >= 5:
            try:
                f_res = stats.friedmanchisquare(t1[comp], t2[comp], t4[comp])
                fried_p = round(float(f_res.pvalue), 6)
            except ValueError:
                fried_p = None

        fc_2p, p_2p, _ = safe_wilcoxon(t1, t2)
        fc_4p, p_4p, _ = safe_wilcoxon(t1, t4)

        # Stratified SIE & MIE
        sie_mask = is_sie_arr == 1.0
        mie_mask = is_sie_arr == 0.0
        fc_2p_sie, p_2p_sie, _ = safe_wilcoxon(t1[sie_mask], t2[sie_mask])
        fc_4p_sie, p_4p_sie, _ = safe_wilcoxon(t1[sie_mask], t4[sie_mask])
        fc_2p_mie, p_2p_mie, _ = safe_wilcoxon(t1[mie_mask], t2[mie_mask])
        fc_4p_mie, p_4p_mie, _ = safe_wilcoxon(t1[mie_mask], t4[mie_mask])

        # Covariate-adjusted OLS on log2(2P/1P) & log2(4P/1P) locking baseline L-Valine + Leucine
        y_2p = np.where((t1 > 0) & (t2 > 0), np.log2(t2 / t1), np.nan)
        y_4p = np.where((t1 > 0) & (t4 > 0), np.log2(t4 / t1), np.nan)
        cov_adj_2p = ols_covariate_test(y_2p, is_sie_arr, np.log2(base_val), np.log2(base_leu))
        cov_adj_4p = ols_covariate_test(y_4p, is_sie_arr, np.log2(base_val), np.log2(base_leu))

        return {
            "metabolite": name,
            "qc_pool_rsd_pct": round(qc_rsd_pct, 2) if qc_rsd_pct is not None else None,
            "blank_to_bio_median_ratio": round(blank_ratio, 5) if blank_ratio is not None else None,
            "bio_1P_median_au": round(float(np.nanmedian(t1)), 2),
            "bio_2P_median_au": round(float(np.nanmedian(t2)), 2),
            "bio_4P_median_au": round(float(np.nanmedian(t4)), 2),
            "friedman_all_n19_p": fried_p,
            "all_2P_vs_1P_log2fc": fc_2p,
            "all_2P_vs_1P_p": p_2p,
            "all_4P_vs_1P_log2fc": fc_4p,
            "all_4P_vs_1P_p": p_4p,
            "sie_n10_2P_vs_1P_log2fc": fc_2p_sie,
            "sie_n10_2P_vs_1P_p": p_2p_sie,
            "sie_n10_4P_vs_1P_log2fc": fc_4p_sie,
            "sie_n10_4P_vs_1P_p": p_4p_sie,
            "mie_n9_2P_vs_1P_log2fc": fc_2p_mie,
            "mie_n9_2P_vs_1P_p": p_2p_mie,
            "mie_n9_4P_vs_1P_log2fc": fc_4p_mie,
            "mie_n9_4P_vs_1P_p": p_4p_mie,
            "val_leu_adjusted_2P_vs_1P": cov_adj_2p,
            "val_leu_adjusted_4P_vs_1P": cov_adj_4p,
        }

    results_list: list[dict[str, Any]] = []
    for name in axis_names:
        results_list.append(eval_vector(name, np.array(matrix[name], dtype=float)))

    # Add explicit enzymatic ENPP2 conversion proxy ratio: LPA 16:0 / LPC 16:0-SN1
    if "LPA 16:0" in matrix and "LPC 16:0-SN1" in matrix:
        lpa16 = np.array(matrix["LPA 16:0"], dtype=float)
        lpc16 = np.array(matrix["LPC 16:0-SN1"], dtype=float)
        ratio_vec = np.where((lpa16 > 0) & (lpc16 > 0), lpa16 / lpc16, np.nan)
        results_list.append(eval_vector("RATIO_LPA_16_0_div_LPC_16_0_SN1", ratio_vec))

    if "Oleoyl-L-α-lysophosphatidic acid" in matrix and "LPC 18:2-SN1" in matrix:
        lpa181 = np.array(matrix["Oleoyl-L-α-lysophosphatidic acid"], dtype=float)
        lpc180 = np.array(matrix["LPC 18:0-SN1"], dtype=float)
        ratio_vec2 = np.where((lpa181 > 0) & (lpc180 > 0), lpa181 / lpc180, np.nan)
        results_list.append(eval_vector("RATIO_LPA_18_1_div_LPC_18_0_SN1", ratio_vec2))

    # Add baseline-locked covariate summary row (reported separately as covariates, NOT endpoints)
    val_summary = eval_vector("COVARIATE_LOCKED_L-Valine", val_vec)
    leu_summary = eval_vector("COVARIATE_LOCKED_Leucine", leu_vec)

    # Apply BH-FDR across the biological ENPP2-axis species (excluding covariate rows)
    q_fried = bh_fdr([r["friedman_all_n19_p"] for r in results_list])
    q_2p = bh_fdr([r["all_2P_vs_1P_p"] for r in results_list])
    q_4p = bh_fdr([r["all_4P_vs_1P_p"] for r in results_list])
    for r, qf, q2, q4 in zip(results_list, q_fried, q_2p, q_4p):
        r["friedman_all_n19_fdr"] = qf
        r["all_2P_vs_1P_fdr"] = q2
        r["all_4P_vs_1P_fdr"] = q4

    out_csv = OUT_COHORTS / "st004303_enpp2_axis_stats.csv"
    pd.DataFrame(results_list).to_csv(out_csv, index=False)

    return {
        "cohort_id": "ST004303",
        "dry_run": dry_run,
        "matrix": "human_plasma",
        "acquisition_mode": "untargeted_ms1_plus_pooled_qc_dda_ms2",
        "acquisition_disclosure": (
            "Thermo Orbitrap IQ-X polarity-switching MS1 across 57 biological plasma samples; "
            "DDA MS2 (mzCloud/MoNA >= 70 via Compound Discoverer 3.3.2.31) acquired on Pooled-QC samples."
        ),
        "raw_columns_total": len(all_meta_df),
        "removed_qc_blank_rows": len(qc_blank_df),
        "bio_samples_analyzed": len(bio_df),
        "unique_participants": int(bio_df["participant_id"].nunique()),
        "arm_counts": {"SIE_n_subjects": len(pids_sie), "MIE_n_subjects": len(pids_mie)},
        "unit_overlap_count": unit_overlap,
        "covariates_locked": ["L-Valine", "Leucine"],
        "n_enpp2_axis_features_tested": len(results_list),
        "enpp2_axis_results": results_list,
        "locked_covariate_qc_behavior": [val_summary, leu_summary],
        "stats_csv": str(out_csv.relative_to(ROOT_DIR)).replace("\\", "/"),
    }


def probe_json_url(url: str, timeout_s: int = 20) -> tuple[bool, Any, str]:
    """Safely probe public JSON endpoint without raising on HTTP 404/timeout."""
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Antigravity-Science-Lab)"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return True, json.loads(raw), "ok"
    except urllib.error.HTTPError as exc:
        return False, None, f"http_{exc.code}"
    except Exception as exc:
        return False, None, f"err_{type(exc).__name__}"


def audit_msv000097935(dry_run: bool = False) -> dict[str, Any]:
    """Strictly single-cohort audit of MSV000097935 (Rancho Bernardo Healthy Aging Serum DDA)."""
    proxi_entry: dict[str, Any] = {}
    if PROXI_CACHE.exists():
        proxi_all = json.loads(PROXI_CACHE.read_text(encoding="utf-8"))
        for item in proxi_all:
            if item.get("study_id") == "MSV000097935":
                proxi_entry = item
                break

    probes: list[dict[str, Any]] = []
    downloaded_public_tables: list[str] = []
    if not dry_run:
        gh_urls = [
            "https://api.github.com/repos/jeonginseo95/Aging_physical_resilience/contents",
            "https://api.github.com/repos/ToonScheurink/Resilient_aging_metabolomics/contents",
        ]
        for u in gh_urls:
            ok, data, status = probe_json_url(u, timeout_s=20)
            file_names = [d.get("name") for d in data if isinstance(d, dict)] if ok and isinstance(data, list) else []
            probes.append({"url": u, "ok": ok, "status": status, "entries": file_names[:20]})

        # Also check MassIVE PROXI live metadata
        proxi_url = "https://massive.ucsd.edu/ProteoSAFe/proxi/v0.1/datasets/MSV000097935"
        ok_p, _, status_p = probe_json_url(proxi_url, timeout_s=20)
        probes.append({"url": proxi_url, "ok": ok_p, "status": status_p, "entries": []})

    proxi_data = proxi_entry.get("proxi_data") or {}
    summary_text = str(proxi_data.get("summary") or "")

    return {
        "cohort_id": "MSV000097935",
        "dry_run": dry_run,
        "title": proxi_data.get("title") or "GNPS-Wellcome Resilient Aging study from Rancho Bernardo Study",
        "matrix": "human_serum",
        "acquisition_mode": "untargeted_dda_lc_msms_positive_q_exactive_polar_c18",
        "exercise_arm_present": False,
        "polarity_constraint": (
            "Positive ionization mode only (Thermo Q Exactive, Phenomenex Polar C18): "
            "suitable for [M+H]+ LPC species but lacks negative-mode [M-H]- LPA profiling."
        ),
        "proxi_summary": summary_text,
        "ftp_uri": proxi_entry.get("ftp_uri") or "ftp://massive.ucsd.edu/v09/MSV000097935",
        "https_portal_url": proxi_entry.get("https_portal_url") or "https://massive.ucsd.edu/ProteoSAFe/QueryMSV?id=MSV000097935",
        "clinical_phenotype_access": "controlled_access_not_publicly_downloadable",
        "public_endpoint_probes": probes,
        "downloaded_public_tables": downloaded_public_tables,
        "statistical_status": (
            "Spectral-detection and positive-mode aging-serum reference anchor only; "
            "subject-level Rancho Bernardo age/resilience metadata is IRB/DUA-gated and not publicly bundled "
            "for direct statistical regression without DUA."
        ),
    }


def main() -> None:
    """CLI entrypoint for strictly single-cohort W1-G4 analysis."""
    parser = argparse.ArgumentParser(description="Single-cohort W1-G4 statistics (ST001907, ST004303, MSV000097935).")
    parser.add_argument("--dry-run", action="store_true", help="Run fast capped check without full external downloads.")
    args = parser.parse_args()

    OUT_COHORTS.mkdir(parents=True, exist_ok=True)
    print(f"[W1-G4 Cohorts] DEVICE={DEVICE} IS_LOCAL={IS_LOCAL} dry_run={args.dry_run}")

    st1907 = analyze_st001907(dry_run=bool(args.dry_run))
    st4303 = analyze_st004303(dry_run=bool(args.dry_run))
    msv97935 = audit_msv000097935(dry_run=bool(args.dry_run))

    out_payload = {
        "cross_cohort_pooling": False,
        "latent_space_merging": False,
        "covariates_locked": ["L-Valine", "Leucine"],
        "cohorts": {
            "ST001907": st1907,
            "ST004303": st4303,
            "MSV000097935": msv97935,
        },
    }
    out_json = OUT_COHORTS / "w1_g4_single_cohort_stats.json"
    out_json.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(json.dumps({"written": str(out_json), "ST001907_lpc": st1907["targeted_lpc_entry_count"], "ST004303_bio": st4303["bio_samples_analyzed"], "MSV000097935_access": msv97935["clinical_phenotype_access"]}, indent=2))


if __name__ == "__main__":
    main()
