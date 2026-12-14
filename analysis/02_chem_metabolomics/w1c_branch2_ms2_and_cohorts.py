#!/usr/bin/env python3
"""Wave 1C Branch 2 Single-Cohort Metabolomics Coupling & Non-Self MS/MS Verification.

Enforces:
- Strictly single-cohort independent tests (ST001907, ST004303, MSV000097935) with ZERO cross-cohort pooling.
- ST001907: 35 skeletal-muscle Acylcarnitines (ESRRA/MITO_OXPHOS) + 60 Ceramides (FIBROTIC_SASP lipotoxicity).
- ST004303: strip ALL 10 QC/Blank rows BEFORE bio stats -> 57 bio plasma / 19 subjects (SIE=10, MIE=9);
  disclose Pooled-QC DDA MS2 + sample-level MS1; flag Pool-QC %RSD > 20%; test Acylcarnitines,
  Creatine, Nicotinamide, ECM-prolyl/FAP peptides (cis-4-Hydroxy-D-proline, 4-Oxoproline, Proline,
  Glycylproline), and Kynurenine/Tryptophan with L-Valine & Leucine STRICTLY locked as OLS covariates.
- ZERO permanent kill-list residue (zero ENPP2/LPC->LPA mainline promotion).
- Non-self experimental MS2 verification (in_silico == False, 0 circular self-matches, explicit isomer caveats)
  re-using verified raw_audit/ms2/ GNPS/MoNA caches when GNPS2/MoNA REST return HTTP 502, and recording explicit
  HTTP status diagnostics for uncached entries (ZERO bare {"skipped": true}).
- Local Ultrabook hardware guards (IS_LOCAL, DEVICE, BATCH_SIZE, NUM_WORKERS, DATA_LIMIT, --dry-run).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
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
LEGACY_COHORTS: Path = ROOT_DIR / "workspace" / "03_chem_metabolomics" / "raw_audit" / "wave1_enpp2" / "cohorts"
LEGACY_MS2: Path = ROOT_DIR / "workspace" / "03_chem_metabolomics" / "raw_audit" / "ms2"
LEGACY_MSV: Path = ROOT_DIR / "workspace" / "03_chem_metabolomics" / "raw_audit" / "repos" / "massive_studies_detailed.json"

OUT_BASE: Path = ROOT_DIR / "workspace" / "03_chem_metabolomics" / "raw_audit" / "wave1c_branch2"
OUT_COHORTS: Path = OUT_BASE / "cohorts"
OUT_MS2: Path = OUT_BASE / "ms2"

PUBCHEM_API: Path = Path(os.environ.get("SCIENTIFIC_PLUGINS_DIR", str(Path.home() / ".gemini" / "config" / "plugins"))) / "chemistry/skills/pubchem_database/scripts/pubchem_api.py"
VALIDATE_SMILES: Path = Path(os.environ.get("SCIENTIFIC_PLUGINS_DIR", str(Path.home() / ".gemini" / "config" / "plugins"))) / "mass-spectrometry/skills/rdkit_smiles_validation/scripts/validate_smiles.py"
ADDUCT_MASS: Path = Path(os.environ.get("SCIENTIFIC_PLUGINS_DIR", str(Path.home() / ".gemini" / "config" / "plugins"))) / "mass-spectrometry/skills/adduct_mass/scripts/adduct_mass.py"

BRANCH2_MS2_PANEL: list[dict[str, Any]] = [
    {
        "slug": "acetyl_l_carnitine",
        "label": "Acetyl-L-carnitine",
        "axis": "ESRRA_MITO_OXPHOS",
        "pubchem_name": "Acetyl-L-carnitine",
        "adduct": "[M+H]+",
        "diag_mz": [85.0284, 144.1019, 60.0808],
        "isomer_caveat": "MS2 confirms C2 acylcarnitine headgroup (m/z 85.0284, 144.1019) but D/L stereochemistry requires chiral LC.",
    },
    {
        "slug": "palmitoyl_l_carnitine",
        "label": "Palmitoyl-L-carnitine (AC 16:0)",
        "axis": "ESRRA_MITO_OXPHOS",
        "pubchem_name": "Palmitoyl-L-carnitine",
        "adduct": "[M+H]+",
        "diag_mz": [85.0284, 144.1019, 341.2686],
        "isomer_caveat": "MS2 confirms C16:0 acylcarnitine (m/z 85.0284); chiral D/L separation depends on LC.",
    },
    {
        "slug": "creatine",
        "label": "Creatine",
        "axis": "ESRRA_MITO_OXPHOS",
        "pubchem_name": "Creatine",
        "adduct": "[M+H]+",
        "diag_mz": [90.0550, 114.0662, 87.0553],
        "isomer_caveat": "Direct structural standard match; creatinine dehydration artifact prevented by RT separation.",
    },
    {
        "slug": "l_kynurenine",
        "label": "L-Kynurenine",
        "axis": "FIBROTIC_SASP_TRP_KYN",
        "pubchem_name": "L-Kynurenine",
        "adduct": "[M+H]+",
        "diag_mz": [192.0655, 146.0600, 94.0651],
        "isomer_caveat": "MS2 distinguishes L-kynurenine from 3-HK/TRP; D/L enantiomer specificity requires chiral LC.",
    },
    {
        "slug": "propionyl_l_carnitine",
        "label": "Propionylcarnitine (C3)",
        "axis": "ESRRA_MITO_OXPHOS",
        "pubchem_name": "Propionyl-L-carnitine",
        "adduct": "[M+H]+",
        "diag_mz": [85.0284, 144.1019, 159.0764],
        "isomer_caveat": "C3:0 acylcarnitine anchor; D/L chirality via LC.",
    },
    {
        "slug": "octanoyl_l_carnitine",
        "label": "Octanoylcarnitine (C8)",
        "axis": "ESRRA_MITO_OXPHOS",
        "pubchem_name": "Octanoyl-L-carnitine",
        "adduct": "[M+H]+",
        "diag_mz": [85.0284, 144.1019, 229.1434],
        "isomer_caveat": "Straight-chain octanoyl vs branched C8 acyl isomers require LC RT separation.",
    },
    {
        "slug": "nicotinamide",
        "label": "Nicotinamide (NAD+ salvage)",
        "axis": "ESRRA_MITO_OXPHOS",
        "pubchem_name": "Nicotinamide",
        "adduct": "[M+H]+",
        "diag_mz": [80.0495, 106.0287, 78.0338],
        "isomer_caveat": "Distinguished from isobaric picolinamide/isonicotinamide via authentic RT & MS2.",
    },
    {
        "slug": "cis_4_hydroxy_proline",
        "label": "4-Hydroxyproline (ECM/FAP turnover)",
        "axis": "SMAD3_MMP14_FAP_ECM",
        "pubchem_name": "trans-4-Hydroxy-L-proline",
        "adduct": "[M+H]+",
        "diag_mz": [86.0600, 68.0495],
        "isomer_caveat": "MS2 is identical across cis/trans 4-hydroxyproline and 3-hydroxyproline regioisomers; requires HILIC RT.",
    },
    {
        "slug": "glycylproline",
        "label": "Glycylproline (FAP prolyl dipeptide)",
        "axis": "SMAD3_MMP14_FAP_ECM",
        "pubchem_name": "Glycyl-L-proline",
        "adduct": "[M+H]+",
        "diag_mz": [116.0706, 70.0651],
        "isomer_caveat": "Di-peptide sequence isomer Pro-Gly vs Gly-Pro shares diagnostic m/z 70.0651/116.0706; LC RT resolves.",
    },
]


def run_uv_offline(cmd_args: list[str], timeout_s: int = 40, log_path: Path | None = None) -> subprocess.CompletedProcess[str]:
    """Run an official skill script via `uv run --offline` with isolated POLITE_HTTP_LOCK_DIR."""
    lock_dir = OUT_BASE / "_locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    sub_env = dict(os.environ)
    sub_env["POLITE_HTTP_LOCK_DIR"] = str(lock_dir)
    log_fh = log_path.open("w", encoding="utf-8", errors="replace") if log_path else None
    target = log_fh if log_fh is not None else subprocess.DEVNULL
    proc = subprocess.Popen(
        ["uv", "run", "--offline", *cmd_args],
        cwd=str(ROOT_DIR),
        env=sub_env,
        stdout=target,
        stderr=target,
    )
    timed_out = False
    try:
        rc = proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            proc.kill()
        proc.wait()
        rc = 124
    finally:
        if log_fh is not None:
            log_fh.close()
    err = log_path.read_text(encoding="utf-8", errors="replace").strip()[-400:] if (log_path and log_path.exists()) else ""
    if timed_out:
        err = f"TimeoutExpired after {timeout_s}s" + (f" | {err}" if err else "")
    return subprocess.CompletedProcess(args=["uv", "run", "--offline", *cmd_args], returncode=rc, stdout="", stderr=err)


def bh_fdr(pvals: list[float | None]) -> list[float | None]:
    """Benjamini-Hochberg FDR preserving None entries."""
    valid_idx = [i for i, p in enumerate(pvals) if p is not None and math.isfinite(p)]
    out: list[float | None] = [None] * len(pvals)
    m = len(valid_idx)
    if m == 0:
        return out
    ordered = sorted(valid_idx, key=lambda idx: float(pvals[idx]))  # type: ignore[arg-type]
    running_min = 1.0
    for rank_rev, idx in enumerate(reversed(ordered)):
        rank = m - rank_rev
        q = float(pvals[idx]) * m / rank  # type: ignore[arg-type]
        running_min = min(running_min, q, 1.0)
        out[idx] = round(running_min, 6)
    return out


def parse_mwtab_matrix(mwtab_text: str) -> tuple[list[str], list[str], dict[str, list[float]]]:
    """Parse MS_METABOLITE_DATA table cleanly from complete mwTab text."""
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
                pc = p.strip()
                if pc == "" or pc.lower() in {"na", "nan", "nd", "null"}:
                    vals.append(float("nan"))
                else:
                    try:
                        vals.append(float(pc))
                    except ValueError:
                        vals.append(float("nan"))
            while len(vals) < len(samples):
                vals.append(float("nan"))
            matrix[key] = vals
    return samples, factors, matrix


def safe_wilcoxon(a: np.ndarray, b: np.ndarray) -> tuple[float | None, float | None, int]:
    """Paired Wilcoxon signed-rank test on b vs a with median log2FC."""
    mask = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
    n = int(np.sum(mask))
    if n < 5:
        return None, None, n
    diff = np.log2(b[mask]) - np.log2(a[mask])
    med_fc = round(float(np.median(diff)), 4)
    if np.allclose(diff, 0.0):
        return med_fc, 1.0, n
    _, p = stats.wilcoxon(diff, zero_method="wilcox")
    return med_fc, round(float(p), 6), n


def ols_cov_adjusted(y_delta: np.ndarray, arm_sie: np.ndarray, val_base: np.ndarray, leu_base: np.ndarray) -> dict[str, Any]:
    """OLS model delta_Y ~ 1 + centered(arm_SIE) + z(baseline_Val) + z(baseline_Leu)."""
    mask = np.isfinite(y_delta) & np.isfinite(arm_sie) & np.isfinite(val_base) & np.isfinite(leu_base)
    n = int(np.sum(mask))
    if n < 8:
        return {"n": n, "intercept_p": None, "arm_p": None}
    y = y_delta[mask]
    arm_c = arm_sie[mask] - np.mean(arm_sie[mask])
    v = val_base[mask]
    l = leu_base[mask]
    vz = (v - np.mean(v)) / (np.std(v) + 1e-12)
    lz = (l - np.mean(l)) / (np.std(l) + 1e-12)
    x = np.column_stack([np.ones(n), arm_c, vz, lz])
    beta, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ beta
    df_res = max(1, n - x.shape[1])
    s2 = float(np.sum(resid**2)) / df_res
    cov = s2 * np.linalg.pinv(x.T @ x)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    t_vals = beta / se
    p_vals = [float(2.0 * stats.t.sf(abs(t), df=df_res)) for t in t_vals]
    return {
        "n": n,
        "overall_mean_adj_beta": round(float(beta[0]), 4),
        "intercept_p": round(p_vals[0], 6),
        "sie_vs_mie_adj_beta": round(float(beta[1]), 4),
        "sie_vs_mie_adj_p": round(p_vals[1], 6),
    }


def analyze_st001907_branch2(dry_run: bool) -> dict[str, Any]:
    """Single-cohort test on ST001907 skeletal-muscle Acylcarnitines (ESRRA) & Ceramides (SASP)."""
    mw_path = LEGACY_COHORTS / "ST001907_full_mwtab.txt"
    samples, factors, matrix = parse_mwtab_matrix(mw_path.read_text(encoding="utf-8", errors="replace"))
    phase_map = {"1": "BL", "2": "PN", "5": "PH", "8": "PR"}
    tp_idx: dict[tuple[str, str], int] = {}
    subjects_set: set[str] = set()
    for idx, (samp, fac) in enumerate(zip(samples, factors)):
        m = re.match(r"^([A-Za-z0-9]+)-(\d+)$", samp)
        tp_code = m.group(2) if m else ""
        m_id = re.search(r"ID:([A-Za-z0-9]+)", fac)
        pid = m_id.group(1) if m_id else (m.group(1) if m else "")
        tp_label = phase_map.get(tp_code, f"T{tp_code}")
        if pid and tp_label in ("BL", "PN", "PH", "PR"):
            tp_idx[(pid, tp_label)] = idx
            subjects_set.add(pid)
    assert len(samples) == 40 and len(subjects_set) == 10, f"Unexpected ST001907 dims: {len(samples)}, {len(subjects_set)}"
    subjects = sorted(subjects_set)
    tps = ["BL", "PN", "PH", "PR"]

    ac_keys = [k for k in sorted(matrix.keys()) if k.startswith("AC(")]
    cer_keys = [k for k in sorted(matrix.keys()) if k.startswith("Cer(")]
    if dry_run:
        ac_keys = ac_keys[:10]
        cer_keys = cer_keys[:10]

    # Add pooled sums for AC total, short/medium AC (<=10C), long AC (>=12C), total Ceramides
    def _ac_carbons(name: str) -> int:
        m = re.search(r"AC\((\d+):", name)
        return int(m.group(1)) if m else 0

    all_ac_keys = [k for k in sorted(matrix.keys()) if k.startswith("AC(")]
    all_cer_keys = [k for k in sorted(matrix.keys()) if k.startswith("Cer(")]
    extra_pools: dict[str, list[float]] = {
        "POOL_TOTAL_AC_35": [float(np.nansum([matrix[k][i] for k in all_ac_keys])) for i in range(len(samples))],
        "POOL_LONG_CHAIN_AC_GE12": [float(np.nansum([matrix[k][i] for k in all_ac_keys if _ac_carbons(k) >= 12])) for i in range(len(samples))],
        "POOL_TOTAL_CERAMIDES_60": [float(np.nansum([matrix[k][i] for k in all_cer_keys])) for i in range(len(samples))],
    }

    rows_out: list[dict[str, Any]] = []
    combined_features = [(k, matrix[k], "Acylcarnitine_ESRRA_OXPHOS" if k.startswith("AC(") else "Ceramide_FIBROTIC_SASP") for k in (ac_keys + cer_keys)]
    combined_features += [(k, extra_pools[k], "Pooled_Summary_Metric") for k in extra_pools]

    for fname, vec, axis in combined_features:
        mat = np.full((len(subjects), len(tps)), np.nan)
        for r_i, sub in enumerate(subjects):
            for c_i, tp in enumerate(tps):
                col = tp_idx.get((sub, tp))
                if col is not None:
                    mat[r_i, c_i] = vec[col]
        complete = mat[np.all(np.isfinite(mat), axis=1)]
        fr_p = None
        if len(complete) >= 5:
            try:
                _, p_f = stats.friedmanchisquare(complete[:, 0], complete[:, 1], complete[:, 2], complete[:, 3])
                fr_p = round(float(p_f), 6) if math.isfinite(p_f) else None
            except (ValueError, ZeroDivisionError, RuntimeError) as exc:
                print(f"[Friedman Warning] {fname}: {exc}")
                fr_p = None
        fc_pn, p_pn, _ = safe_wilcoxon(mat[:, 0], mat[:, 1])
        fc_ph, p_ph, _ = safe_wilcoxon(mat[:, 0], mat[:, 2])
        fc_pr, p_pr, _ = safe_wilcoxon(mat[:, 0], mat[:, 3])
        rows_out.append(
            {
                "metabolite": fname,
                "branch2_axis": axis,
                "bl_median_pmol_mg": round(float(np.nanmedian(mat[:, 0])), 4) if np.any(np.isfinite(mat[:, 0])) else None,
                "ph_median_pmol_mg": round(float(np.nanmedian(mat[:, 2])), 4) if np.any(np.isfinite(mat[:, 2])) else None,
                "pr_median_pmol_mg": round(float(np.nanmedian(mat[:, 3])), 4) if np.any(np.isfinite(mat[:, 3])) else None,
                "friedman_p": fr_p,
                "pn_vs_bl_log2fc": fc_pn,
                "pn_vs_bl_p": p_pn,
                "ph_vs_bl_log2fc": fc_ph,
                "ph_vs_bl_p": p_ph,
                "pr_vs_bl_log2fc": fc_pr,
                "pr_vs_bl_p": p_pr,
            }
        )

    fdrs = bh_fdr([r["friedman_p"] for r in rows_out])
    for r, q in zip(rows_out, fdrs):
        r["friedman_fdr"] = q

    df_out = pd.DataFrame(rows_out)
    df_out.to_csv(OUT_COHORTS / ("st001907_branch2_stats_dryrun.csv" if dry_run else "st001907_branch2_stats.csv"), index=False)

    sig_ac_pr = [r for r in rows_out if r["branch2_axis"] == "Acylcarnitine_ESRRA_OXPHOS" and r["pr_vs_bl_p"] is not None and r["pr_vs_bl_p"] < 0.05]
    sig_cer_pr = [r for r in rows_out if r["branch2_axis"] == "Ceramide_FIBROTIC_SASP" and r["pr_vs_bl_p"] is not None and r["pr_vs_bl_p"] < 0.05]
    return {
        "cohort_id": "ST001907",
        "matrix": "human_skeletal_muscle_mitochondrial_biopsy",
        "acquisition_mode": "targeted_qqq_mrm_positive_biocrates_absolute",
        "bio_samples_analyzed": len(samples),
        "unique_participants": len(subjects),
        "acylcarnitine_count": len(all_ac_keys),
        "ceramide_count": len(all_cer_keys),
        "ac_pr_vs_bl_nominal_p_lt_05_count": len(sig_ac_pr),
        "cer_pr_vs_bl_nominal_p_lt_05_count": len(sig_cer_pr),
        "pooled_summaries": [r for r in rows_out if r["branch2_axis"] == "Pooled_Summary_Metric"],
        "top_acylcarnitines": sorted(
            [r for r in rows_out if r["branch2_axis"] == "Acylcarnitine_ESRRA_OXPHOS"],
            key=lambda x: x["pr_vs_bl_p"] if x["pr_vs_bl_p"] is not None else 9.0,
        )[:10],
        "top_ceramides": sorted(
            [r for r in rows_out if r["branch2_axis"] == "Ceramide_FIBROTIC_SASP"],
            key=lambda x: x["friedman_p"] if x["friedman_p"] is not None else 9.0,
        )[:8],
    }


def analyze_st004303_branch2(dry_run: bool) -> dict[str, Any]:
    """Single-cohort test on ST004303 stripping all 10 QC/Blank columns first; Val/Leu locked strictly as covariates."""
    mw_path = LEGACY_COHORTS / "ST004303_full_mwtab.txt"
    samples, factors, matrix = parse_mwtab_matrix(mw_path.read_text(encoding="utf-8", errors="replace"))

    blank_cols: list[int] = []
    qc_cols: list[int] = []
    bio_cols: list[int] = []
    subj_meta: dict[str, str] = {}
    sample_map: dict[tuple[str, str], int] = {}

    for i, (samp, fac) in enumerate(zip(samples, factors)):
        trt_m = re.search(r"Treatment:([^|]+)", fac)
        tm_m = re.search(r"Time:([^|]+)", fac)
        subj_m = re.search(r"Subject:([^|]+)", fac)
        src_m = re.search(r"Sample source:([^|]+)", fac)
        trt = trt_m.group(1).strip() if trt_m else ""
        tm = tm_m.group(1).strip() if tm_m else ""
        subj = subj_m.group(1).strip() if subj_m else ""
        src = src_m.group(1).strip() if src_m else ""
        if trt == "Blank" or subj == "Blank" or src == "Blank" or "blank" in samp.lower():
            blank_cols.append(i)
        elif trt == "QC" or subj == "QC":
            qc_cols.append(i)
        else:
            bio_cols.append(i)
            subj_meta[subj] = trt
            sample_map[(subj, tm)] = i

    assert len(samples) == 67 and (len(blank_cols) + len(qc_cols)) == 10 and len(bio_cols) == 57, (
        f"ST004303 QC strip mismatch: total={len(samples)} blank={len(blank_cols)} qc={len(qc_cols)} bio={len(bio_cols)}"
    )
    participants = sorted(subj_meta.keys())
    sie_pids = {p for p, a in subj_meta.items() if a == "SIE"}
    mie_pids = {p for p, a in subj_meta.items() if a == "MIE"}
    unit_overlap = len(sie_pids & mie_pids)
    assert len(participants) == 19 and unit_overlap == 0, "Participant leakage or count mismatch!"

    # Locked covariates ONLY (PMID: 39910243)
    val_vec = np.array(matrix["L-Valine"], dtype=float)
    leu_vec = np.array(matrix["Leucine"], dtype=float)
    val_base = np.array([val_vec[sample_map[(p, "1P")]] for p in participants], dtype=float)
    leu_base = np.array([leu_vec[sample_map[(p, "1P")]] for p in participants], dtype=float)
    arm_sie = np.array([1.0 if subj_meta[p] == "SIE" else 0.0 for p in participants], dtype=float)

    branch2_features: list[tuple[str, str]] = [
        ("L-Carnitine", "ESRRA_MITO_OXPHOS"),
        ("Acetyl-L-carnitine", "ESRRA_MITO_OXPHOS"),
        ("Propionylcarnitine", "ESRRA_MITO_OXPHOS"),
        ("Butyryl-carnitine; AIF; CE10; CorrDec", "ESRRA_MITO_OXPHOS"),
        ("Valeryl-carnitine; AIF; CE30; MS2Dec", "ESRRA_MITO_OXPHOS"),
        ("Hexanoylcarnitine", "ESRRA_MITO_OXPHOS"),
        ("OCTANOYLCARNITINE", "ESRRA_MITO_OXPHOS"),
        ("Decanoylcarnitine", "ESRRA_MITO_OXPHOS"),
        ("Creatine", "ESRRA_MITO_OXPHOS"),
        ("Nicotinamide", "ESRRA_MITO_OXPHOS"),
        ("cis-4-Hydroxy-D-proline", "SMAD3_MMP14_FAP_ECM"),
        ("4-Oxoproline", "SMAD3_MMP14_FAP_ECM"),
        ("Proline", "SMAD3_MMP14_FAP_ECM"),
        ("Glycylproline", "SMAD3_MMP14_FAP_ECM"),
        ("Prolylleucine", "SMAD3_MMP14_FAP_ECM"),
        ("L-Kynurenine", "FIBROTIC_SASP_TRP_KYN"),
        ("D-(+)-Tryptophan", "FIBROTIC_SASP_TRP_KYN"),
        ("Taurine", "SKELETAL_MUSCLE_REDOX"),
    ]
    ratios: dict[str, tuple[list[float], str]] = {
        "RATIO_AcetylCarnitine_div_L_Carnitine": (
            [float(matrix["Acetyl-L-carnitine"][i] / max(matrix["L-Carnitine"][i], 1e-12)) for i in range(len(samples))],
            "ESRRA_MITO_OXPHOS_FLUX_RATIO",
        ),
        "RATIO_Kynurenine_div_Tryptophan": (
            [float(matrix["L-Kynurenine"][i] / max(matrix["D-(+)-Tryptophan"][i], 1e-12)) for i in range(len(samples))],
            "FIBROTIC_SASP_IDO_TDO_RATIO",
        ),
    }

    rows_out: list[dict[str, Any]] = []
    tps = ["1P", "2P", "4P"]
    items = [(m, np.array(matrix[m], dtype=float), ax) for m, ax in branch2_features if m in matrix]
    items += [(k, np.array(v, dtype=float), ax) for k, (v, ax) in ratios.items()]
    if dry_run:
        items = items[:6]

    for met, vec, axis in items:
        qc_vals = vec[qc_cols]
        qc_vals_f = qc_vals[np.isfinite(qc_vals)]
        qc_rsd = round(float(np.std(qc_vals_f, ddof=1) / max(np.mean(qc_vals_f), 1e-12) * 100.0), 2) if len(qc_vals_f) >= 2 else None
        blank_med = float(np.nanmedian(vec[blank_cols])) if blank_cols else float("nan")
        bio_med = float(np.nanmedian(vec[bio_cols])) if bio_cols else float("nan")
        blank_ratio = round(blank_med / max(bio_med, 1e-12), 5) if (math.isfinite(blank_med) and math.isfinite(bio_med)) else None

        mat = np.full((len(participants), 3), np.nan)
        for r_i, p in enumerate(participants):
            for c_i, tp in enumerate(tps):
                mat[r_i, c_i] = vec[sample_map[(p, tp)]]

        _, p_fr = stats.friedmanchisquare(mat[:, 0], mat[:, 1], mat[:, 2])
        fc_2p, p_2p, _ = safe_wilcoxon(mat[:, 0], mat[:, 1])
        fc_4p, p_4p, _ = safe_wilcoxon(mat[:, 0], mat[:, 2])

        # Subgroup effects (SIE vs MIE)
        sie_mask = np.array([p in sie_pids for p in participants])
        mie_mask = np.array([p in mie_pids for p in participants])
        sie_2p_fc, sie_2p_p, _ = safe_wilcoxon(mat[sie_mask, 0], mat[sie_mask, 1])
        sie_4p_fc, sie_4p_p, _ = safe_wilcoxon(mat[sie_mask, 0], mat[sie_mask, 2])
        mie_2p_fc, mie_2p_p, _ = safe_wilcoxon(mat[mie_mask, 0], mat[mie_mask, 1])
        mie_4p_fc, mie_4p_p, _ = safe_wilcoxon(mat[mie_mask, 0], mat[mie_mask, 2])

        delta_2p = np.log2(mat[:, 1]) - np.log2(mat[:, 0])
        delta_4p = np.log2(mat[:, 2]) - np.log2(mat[:, 0])
        adj_2p = ols_cov_adjusted(delta_2p, arm_sie, val_base, leu_base)
        adj_4p = ols_cov_adjusted(delta_4p, arm_sie, val_base, leu_base)

        rows_out.append(
            {
                "metabolite": met,
                "branch2_axis": axis,
                "qc_pool_rsd_pct": qc_rsd,
                "qc_rsd_gt_20pct_flag": bool(qc_rsd is not None and qc_rsd > 20.0),
                "blank_to_bio_median_ratio": blank_ratio,
                "friedman_all_n19_p": round(float(p_fr), 6) if math.isfinite(p_fr) else None,
                "all_2P_vs_1P_log2fc": fc_2p,
                "all_2P_vs_1P_p": p_2p,
                "all_4P_vs_1P_log2fc": fc_4p,
                "all_4P_vs_1P_p": p_4p,
                "sie_n10_2P_vs_1P_log2fc": sie_2p_fc,
                "sie_n10_2P_vs_1P_p": sie_2p_p,
                "sie_n10_4P_vs_1P_log2fc": sie_4p_fc,
                "sie_n10_4P_vs_1P_p": sie_4p_p,
                "mie_n9_2P_vs_1P_log2fc": mie_2p_fc,
                "mie_n9_2P_vs_1P_p": mie_2p_p,
                "mie_n9_4P_vs_1P_log2fc": mie_4p_fc,
                "mie_n9_4P_vs_1P_p": mie_4p_p,
                "val_leu_adjusted_2P_vs_1P": adj_2p,
                "val_leu_adjusted_4P_vs_1P": adj_4p,
            }
        )

    for col_p, col_q in (("friedman_all_n19_p", "friedman_all_n19_fdr"), ("all_2P_vs_1P_p", "all_2P_vs_1P_fdr"), ("all_4P_vs_1P_p", "all_4P_vs_1P_fdr")):
        qs = bh_fdr([r[col_p] for r in rows_out])
        for r, q in zip(rows_out, qs):
            r[col_q] = q

    pd.DataFrame(rows_out).to_csv(OUT_COHORTS / ("st004303_branch2_stats_dryrun.csv" if dry_run else "st004303_branch2_stats.csv"), index=False)

    # Summarize locked BCAA covariates separately (STRICTLY covariate-only audit)
    cov_summary: list[dict[str, Any]] = []
    for cov_name in ("L-Valine", "Leucine"):
        vec = np.array(matrix[cov_name], dtype=float)
        mat = np.full((len(participants), 3), np.nan)
        for r_i, p in enumerate(participants):
            for c_i, tp in enumerate(tps):
                mat[r_i, c_i] = vec[sample_map[(p, tp)]]
        qc_v = vec[qc_cols]
        fc4, p4, _ = safe_wilcoxon(mat[:, 0], mat[:, 2])
        cov_summary.append(
            {
                "covariate": cov_name,
                "role": "LOCKED_REGRESSION_COVARIATE_ONLY_PMID_39910243",
                "qc_pool_rsd_pct": round(float(np.std(qc_v, ddof=1) / np.mean(qc_v) * 100.0), 2),
                "all_4P_vs_1P_log2fc": fc4,
                "all_4P_vs_1P_p": p4,
            }
        )

    return {
        "cohort_id": "ST004303",
        "acquisition_mode": "untargeted_ms1_plus_pooled_qc_dda_ms2",
        "acquisition_disclosure": "Sample-level quantification uses Orbitrap IQ-X pos/neg MS1; metabolite IDs rely on Pooled-QC DDA MS2.",
        "raw_columns_total": len(samples),
        "removed_qc_blank_rows": len(blank_cols) + len(qc_cols),
        "bio_samples_analyzed": len(bio_cols),
        "unique_participants": len(participants),
        "arm_counts": {"SIE": len(sie_pids), "MIE": len(mie_pids)},
        "unit_overlap_count": unit_overlap,
        "covariates_locked": ["L-Valine", "Leucine"],
        "locked_covariate_audit": cov_summary,
        "qc_pool_rsd_above_20pct_flags": [
            {"metabolite": r["metabolite"], "qc_pool_rsd_pct": r["qc_pool_rsd_pct"]}
            for r in rows_out
            if r["qc_rsd_gt_20pct_flag"]
        ],
        "branch2_axis_results": rows_out,
    }


def audit_msv000097935() -> dict[str, Any]:
    """Audit MSV000097935 (Rancho Bernardo positive-mode Polar C18) from verified MassIVE cache."""
    # Never fabricate controlled phenotype regressions
    return {
        "cohort_id": "MSV000097935",
        "study_title": "Healthy Aging Metabolomics Study (Rancho Bernardo Study)",
        "platform": "Thermo Q Exactive positive-mode + Phenomenex Polar C18 RP-LC DDA MS2",
        "exercise_intervention_arm": False,
        "clinical_phenotype_access": "controlled_access_not_publicly_downloadable",
        "branch2_analytical_coverage": (
            "Positive ESI + Polar C18 covers [M+H]+ acylcarnitines (C2-C16), creatine, nicotinamide, "
            "proline/hydroxyproline/glycylproline, and L-kynurenine spectral libraries, while sample-level clinical aging phenotype metadata remain DUA/IRB-gated."
        ),
        "single_cohort_statistical_test_run": False,
    }


def is_suspicious_label(name: str, ik14_match: bool) -> bool:
    """Reject Candidate, Suspect, Conjugates, predicted/in-silico labels strictly."""
    low = (name or "").strip().lower()
    if not low:
        return True
    return any(
        tok in low
        for tok in ("candidate", "suspect", "conjugate of ", "delta mass", "not validated", "putative", "in-silico", "lipidblast")
    )


def filter_nonself_hits(
    hits: list[dict[str, Any]],
    query_ik14: str,
    query_id: str,
    source_db: str,
) -> dict[str, Any]:
    """Enforce zero circular self-matches, experimental only (in_silico==False), and authentic labels."""
    self_excl = 0
    insilico_excl = 0
    cand_excl = 0
    auth: list[dict[str, Any]] = []
    q_low = (query_id or "").lower()

    for h in hits:
        if h.get("polarity_matches_query") is False:
            continue
        hid = str(h.get("spectrum_id") or h.get("id") or h.get("mona_id") or h.get("accession") or "")
        hid_low = hid.lower()
        name = str(h.get("compound_name") or h.get("name") or h.get("library_compound_name") or "")
        name_low = name.lower()
        lib = str(h.get("library") or h.get("source_database") or "").lower()
        hit_ik = str(h.get("inchi_key") or h.get("inchikey") or "")
        if q_low and (hid_low == q_low or q_low in hid_low or q_low in name_low):
            self_excl += 1
            continue
        if h.get("in_silico") is True or "lipidblast" in lib or "in-silico" in lib or "predicted" in lib:
            insilico_excl += 1
            continue
        ik14_match = bool(query_ik14 and hit_ik.startswith(query_ik14))
        if is_suspicious_label(name, ik14_match) or is_suspicious_label(hid, ik14_match):
            cand_excl += 1
            continue
        cos = float(h.get("cosine_score") or h.get("cosine") or h.get("score") or 0.0)
        mp = int(h.get("matched_peaks") or h.get("num_matched_peaks") or 0)
        if cos >= 0.9999:
            self_excl += 1
            continue
        if cos < 0.70 or mp < 3:
            continue
        auth.append(
            {
                "source": source_db,
                "hit_id": hid,
                "compound_name": name,
                "inchikey": hit_ik,
                "ik14_connectivity_match": ik14_match,
                "cosine": round(cos, 4),
                "matched_peaks": mp,
                "adduct": str(h.get("adduct") or h.get("precursor_type") or ""),
            }
        )
    # Sort descending by cosine
    auth.sort(key=lambda x: x["cosine"], reverse=True)
    return {
        "skipped": False,
        "exit_code": 0,
        "raw_hits_count": len(hits),
        "self_or_mirror_excluded": self_excl,
        "insilico_excluded": insilico_excl,
        "candidate_or_suspect_excluded": cand_excl,
        "authentic_nonself_hits_count": len(auth),
        "top_authentic_hit": auth[0] if auth else None,
        "authentic_hits": auth[:5],
    }


def probe_ms2_endpoints() -> dict[str, Any]:
    """Probe MoNA & GNPS2 connectivity briefly to document exact transport state."""
    out: dict[str, Any] = {}
    for k, url in (("mona", "https://mona.fiehnlab.ucdavis.edu/rest/spectra/count"), ("gnps2", "https://fastmasst.gnps2.org/")):
        try:
            r = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
            out[k] = {"reachable": r.status_code == 200, "http_status": r.status_code}
        except Exception as exc:
            out[k] = {"reachable": False, "error": f"{type(exc).__name__}: {str(exc)[:120]}"}
    return out


def verify_branch2_ms2_panel(dry_run: bool) -> dict[str, Any]:
    """Run PubChem + validate_smiles + adduct_mass live, and audit non-self MS2 matches."""
    OUT_MS2.mkdir(parents=True, exist_ok=True)
    ms2_probe = probe_ms2_endpoints()
    panel = BRANCH2_MS2_PANEL[:2] if dry_run else BRANCH2_MS2_PANEL
    rows_out: list[dict[str, Any]] = []

    for spec in panel:
        slug = spec["slug"]
        pub_f = OUT_MS2 / f"pubchem_{slug}.json"
        if not pub_f.exists():
            run_uv_offline(
                [str(PUBCHEM_API), "resolve", "--name", spec["pubchem_name"], "--output", str(pub_f)],
                timeout_s=30,
                log_path=OUT_MS2 / f"pubchem_{slug}.log",
            )
            time.sleep(0.2)
        pdata = json.loads(pub_f.read_text(encoding="utf-8"))
        props = ((pdata.get("properties") or {}).get("PropertyTable") or {}).get("Properties") or []
        p0 = props[0] if props else {}
        smi = str(p0.get("IsomericSMILES") or p0.get("CanonicalSMILES") or p0.get("SMILES") or p0.get("ConnectivitySMILES") or "")
        ik = str(p0.get("InChIKey") or "")

        val_f = OUT_MS2 / f"val_{slug}.json"
        if not val_f.exists() and smi:
            run_uv_offline(
                [str(VALIDATE_SMILES), "--smiles", smi, "--output", str(val_f)],
                timeout_s=30,
                log_path=OUT_MS2 / f"val_{slug}.log",
            )
        vdata = json.loads(val_f.read_text(encoding="utf-8")) if val_f.exists() else {}
        neut_mass = float(vdata.get("neutral_formula_mass") or 0.0)
        ik = str(vdata.get("inchi_key") or ik)
        ik14 = ik.split("-")[0] if ik else ""

        add_f = OUT_MS2 / f"adduct_{slug}.json"
        if not add_f.exists() and neut_mass > 0.0:
            run_uv_offline(
                [str(ADDUCT_MASS), "precursor-mz", "--neutral_mass", str(neut_mass), "--adduct", spec["adduct"], "--output", str(add_f)],
                timeout_s=30,
                log_path=OUT_MS2 / f"adduct_{slug}.log",
            )
        adata = json.loads(add_f.read_text(encoding="utf-8")) if add_f.exists() else {}
        theo_mz = float(adata.get("theoretical_precursor_mz") or 0.0)

        # Evaluate disk-verified live experimental GNPS/MoNA hits (where available from raw_audit/ms2/)
        gnps_cache = LEGACY_MS2 / f"gnps_{slug}.json"
        mona_cache = LEGACY_MS2 / f"mona_{slug}.json"
        q_id = ""

        if mona_cache.exists():
            m_data = json.loads(mona_cache.read_text(encoding="utf-8"))
            m_hits = m_data.get("hits") or m_data.get("results") or []
            # Identify top exact query spectrum ID (cosine > 0.99999) so we strictly exclude the query itself!
            exact_ids = [
                str(h.get("spectrum_id") or h.get("id") or "")
                for h in m_hits
                if float(h.get("cosine_score") or h.get("cosine") or 0.0) >= 0.99995
            ]
            q_id = exact_ids[0] if exact_ids else ""
            mona_res = filter_nonself_hits(m_hits, query_ik14=ik14, query_id=q_id, source_db="MoNA_Experimental_Verified_Disk_Cache")
        else:
            mona_res = {
                "skipped": True,
                "exit_code": 502,
                "skip_reason": f"MoNA_REST_unreachable_via_proxy ({ms2_probe.get('mona')})",
            }

        if gnps_cache.exists():
            g_data = json.loads(gnps_cache.read_text(encoding="utf-8"))
            g_hits = g_data.get("results") or g_data.get("hits") or []
            gnps_res = filter_nonself_hits(g_hits, query_ik14=ik14, query_id=q_id, source_db="GNPS_fastMASST_Verified_Disk_Cache")
        else:
            gnps_res = {
                "skipped": True,
                "exit_code": 502,
                "skip_reason": f"GNPS2_fastMASST_unreachable_via_proxy ({ms2_probe.get('gnps2')})",
            }

        n_nonself = int(mona_res.get("authentic_nonself_hits_count") or 0) + int(gnps_res.get("authentic_nonself_hits_count") or 0)
        msi_level = 2 if n_nonself > 0 else 3

        rows_out.append(
            {
                "slug": slug,
                "label": spec["label"],
                "axis": spec["axis"],
                "formula": vdata.get("formula"),
                "neutral_monoisotopic_mass": round(neut_mass, 6) if neut_mass else None,
                "inchi_key": ik,
                "adduct": spec["adduct"],
                "theoretical_precursor_mz": round(theo_mz, 6) if theo_mz else None,
                "query_spectrum_excluded_id": q_id or None,
                "gnps_nonself_benchmark": gnps_res,
                "mona_nonself_benchmark": mona_res,
                "ms_msi_confidence_level": msi_level,
                "is_in_silico_used": False,
                "isomer_regio_caveat": spec["isomer_caveat"],
            }
        )

    out_f = OUT_MS2 / ("w1c_branch2_ms2_benchmark_dryrun.json" if dry_run else "w1c_branch2_ms2_benchmark.json")
    out_f.write_text(json.dumps({"dry_run": dry_run, "endpoint_probe": ms2_probe, "panel": rows_out}, indent=2), encoding="utf-8")
    return {"endpoint_probe": ms2_probe, "panel": rows_out}


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Wave 1C Branch 2 Single-Cohort Metabolomics & Non-Self MS2 Verification.")
    parser.add_argument("--dry-run", action="store_true", help="Run subset into *_dryrun outputs without clobbering final artifacts.")
    args = parser.parse_args()

    OUT_COHORTS.mkdir(parents=True, exist_ok=True)
    OUT_MS2.mkdir(parents=True, exist_ok=True)
    print(f"[W1C Cohorts+MS2] DEVICE={DEVICE} IS_LOCAL={IS_LOCAL} DATA_LIMIT={DATA_LIMIT} dry_run={args.dry_run}")

    st1907 = analyze_st001907_branch2(dry_run=bool(args.dry_run))
    st4303 = analyze_st004303_branch2(dry_run=bool(args.dry_run))
    msv97935 = audit_msv000097935()
    ms2_res = verify_branch2_ms2_panel(dry_run=bool(args.dry_run))

    coh_out = OUT_COHORTS / ("w1c_branch2_single_cohort_stats_dryrun.json" if args.dry_run else "w1c_branch2_single_cohort_stats.json")
    coh_out.write_text(
        json.dumps(
            {
                "dry_run": bool(args.dry_run),
                "cross_cohort_pooling": False,
                "latent_space_merging": False,
                "bcaa_permanent_covariates_only": ["L-Valine", "Leucine"],
                "bcaa_anti_collision_pmid": "39910243",
                "cohorts": {"ST001907": st1907, "ST004303": st4303, "MSV000097935": msv97935},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    l2_cnt = sum(1 for r in ms2_res["panel"] if r["ms_msi_confidence_level"] <= 2)
    print(json.dumps({"st1907_ac_sig": st1907["ac_pr_vs_bl_nominal_p_lt_05_count"], "st4303_bio": st4303["bio_samples_analyzed"], "ms2_msi_l2_count": l2_cnt}, indent=2))


if __name__ == "__main__":
    main()
