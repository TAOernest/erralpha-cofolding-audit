#!/usr/bin/env python3
"""Wave 1C Track A (Option A): Expanded Physical-Function GWAS + Height/BMI mtCOJO & D8-1..D8-4 Screen.

Executes Option A of HND-010 for Nature Aging:
  1. Expanded Functional GWAS Discovery (Open Targets v4 Credible Sets):
     - UKB Usual Walking Pace: GCST90691885, GCST90693086, GCST011122
     - FinnGen R12 Muscle/Myopathy/Myoneural: FINNGEN_R12_G6_MYONEU, FINNGEN_R12_G6_MUSCOTHUNS,
       FINNGEN_R12_M13_MUSCLE, FINNGEN_R12_G6_DRUGMYOP, FINNGEN_R12_M13_MUSCLESTRAIN,
       FINNGEN_R12_INCREASEDMUSCLETONE
     - Hospital Frailty Risk Score: GCST90707291
     - Relative/Conditioned Hand Grip & Frailty anchors via EBI Tabix + mtCOJO/MVMR:
       GCST90691861, GCST90692812, GCST90007526, GCST90007529, GCST90020053, GCST005830
  2. Filter 2 Dual-Reference Deconvolution (PRJCA014979 + GSE130646 2,865 QC cells across
     373 calibrated HND-006 participants / 587 GSMs; zero microarray splicing; participant_id disjoint)
     applied to newly discovered strict-SM candidates, merged with HND-008 deconvolution cache.
  3. Genome-Wide mtCOJO / MVMR Causal Parameter Estimation (Zhu et al. 2018):
     - Conditioning covariates: Standing Height (GCST90691864) + BMI (GCST90018947),
       plus 3-covariate sensitivity adding Whole-Body Fat Mass (GCST90691779).
     - Outcomes conditioned via cis-window EBI Tabix:
       Hand Grip Strength (GCST90691861), Usual Walking Pace (GCST90693086),
       and Hospital Frailty Risk Score (GCST90707291).
  4. Hardened D8-1..D8-4 Gate Audit on ALL new Walking Pace / FinnGen R12 / Frailty strict-SM
     survivors AND all 7 explicit HND-008 near-miss probes (HCRTR1 [explicit 0.209 TPM CNS audit],
     FNTB, PPP3R1, KCNMA1, TEAD1, L3MBTL3, PIP4K2B):
     - Full-window coloc PP.H4 >= 0.70 ONLY (ZERO credible_set_subset_abf pass shortcuts)
     - Height & BMI-conditioned MR p < 0.05 + non-PAV LOO + AMBIGUOUS_CONFLICT circuit-breaker
     - Dual RCSB pdbx_mutation + PDBe mutation_flag WT human PDB <= 2.8 A
     - GTEx v10 Muscle_Skeletal TPM >= 1.0 realism + CNS/Muscle ratio audit
     - Strict OT SM tractability + direction-concordant ChEMBL exact (=) potency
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
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pandas as pd
import requests
from scipy import stats
import torch
from statsmodels.stats.multitest import fdrcorrection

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

RAW_W1_G2_DIR = WORKSPACE_DIR / "raw_evidence" / "w1_g2"
W1B_CACHE_DIR = WORKSPACE_DIR / "raw_evidence" / "w1b" / "cache_mr_pdb"
W1B_SCREEN_JSON = WORKSPACE_DIR / "raw_evidence" / "w1b" / "w1b_filter1_2_screen.json"
W1B_MR_JSON = WORKSPACE_DIR / "raw_evidence" / "w1b" / "w1b_mr_coloc_struct.json"

W1C_DIR = WORKSPACE_DIR / "raw_evidence" / "w1c"
W1C_CACHE_DIR = W1C_DIR / "cache"
W1C_CACHE_DIR.mkdir(parents=True, exist_ok=True)
PDB_CIF_DIR = WORKSPACE_DIR / "raw_evidence" / "pdb"
PDB_CIF_DIR.mkdir(parents=True, exist_ok=True)

HND006_CSV = ROOT_DIR / "workspace" / "01_evidence" / "wave1_calibrated_cohort_metadata.csv"
OUT_JSON_PATH = W1C_DIR / "w1c_trackA_mtcojo_results.json"

PERMANENT_KILL_LIST: set[str] = {
    "ENPP2", "PDE3A", "PAM", "FTO", "ESR1", "HMGA2", "TTN", "LOXL1", "GPD2",
}

NEAR_MISS_PROBES: list[str] = [
    "HCRTR1", "FNTB", "PPP3R1", "KCNMA1", "TEAD1", "L3MBTL3", "PIP4K2B",
]

# Expanded Wave 1C Functional GWAS Studies (live-verified on Open Targets v4)
NEW_FUNCTIONAL_GWAS_STUDIES: dict[str, dict[str, Any]] = {
    "GCST90691885": {"domain": "walking_pace", "label": "Usual walking pace (UKB 924)", "n": 417933, "good_sign": 1},
    "GCST90693086": {"domain": "walking_pace", "label": "Usual walking pace (UKB 924 rep)", "n": 419454, "good_sign": 1},
    "GCST011122": {"domain": "walking_pace", "label": "Walking pace (Timmins/UKB)", "n": 450967, "good_sign": 1},
    "FINNGEN_R12_G6_MYONEU": {"domain": "finngen_muscle", "label": "Diseases of myoneural junction & muscle (FinnGen R12)", "n": 500348, "good_sign": -1},
    "FINNGEN_R12_G6_MUSCOTHUNS": {"domain": "finngen_muscle", "label": "Other/unspecified primary disorders of muscles (FinnGen R12)", "n": 495922, "good_sign": -1},
    "FINNGEN_R12_M13_MUSCLE": {"domain": "finngen_muscle", "label": "Disorders of muscles (FinnGen R12)", "n": 361781, "good_sign": -1},
    "FINNGEN_R12_G6_DRUGMYOP": {"domain": "finngen_muscle", "label": "Drug-induced myopathy (FinnGen R12)", "n": 495767, "good_sign": -1},
    "FINNGEN_R12_M13_MUSCLESTRAIN": {"domain": "finngen_muscle", "label": "Muscle strain (FinnGen R12)", "n": 358755, "good_sign": -1},
    "FINNGEN_R12_INCREASEDMUSCLETONE": {"domain": "finngen_muscle", "label": "Increased muscle tone (FinnGen R12)", "n": 500348, "good_sign": -1},
    "GCST90707291": {"domain": "frailty", "label": "Hospital frailty risk score (UKB)", "n": 500737, "good_sign": -1},
}

EXISTING_GRIP_FRAILTY_STUDIES: dict[str, dict[str, Any]] = {
    "GCST90691861": {"domain": "grip_strength", "label": "Hand grip strength right (UKB 47)", "n": 418827, "good_sign": 1},
    "GCST90692812": {"domain": "grip_strength", "label": "Hand grip strength right (UKB 47 rep)", "n": 429163, "good_sign": 1},
    "GCST005830": {"domain": "grip_strength", "label": "Hand grip strength (Tikkanen 2018)", "n": 334825, "good_sign": 1},
    "GCST90007526": {"domain": "low_grip", "label": "Low hand grip >=60y (EWGSOP)", "n": 256523, "good_sign": -1},
    "GCST90007529": {"domain": "low_grip", "label": "Low hand grip >=60y (FNIH)", "n": 256523, "good_sign": -1},
    "GCST90020053": {"domain": "frailty", "label": "Frailty index (Atkins 2021)", "n": 175226, "good_sign": -1},
}

ALL_FUNCTIONAL_STUDIES: dict[str, dict[str, Any]] = {
    **NEW_FUNCTIONAL_GWAS_STUDIES,
    **EXISTING_GRIP_FRAILTY_STUDIES,
}

EBI_CONDITIONED_OUTCOMES: dict[str, dict[str, Any]] = {
    "GCST90693086": {"label": "Usual walking pace (UKB 924)", "good_sign": 1, "domain": "walking_pace"},
    "GCST90691861": {"label": "Hand grip strength right (UKB 47)", "good_sign": 1, "domain": "grip_strength"},
    "GCST90707291": {"label": "Hospital frailty risk score (UKB)", "good_sign": -1, "domain": "frailty"},
}

EBI_COVARIATES: dict[str, dict[str, Any]] = {
    "GCST90691864": {"label": "Standing height (UKB 50)", "short": "Height"},
    "GCST90018947": {"label": "Body mass index (GCST90018947)", "short": "BMI"},
    "GCST90691779": {"label": "Whole-body fat mass (UKB 23100)", "short": "FatMass"},
}

ALL_EBI_STUDIES: dict[str, dict[str, Any]] = {**EBI_CONDITIONED_OUTCOMES, **EBI_COVARIATES}


def ensure_ebi_index(gcst: str) -> dict[str, Any]:
    """Ensure EBI harmonized header & .tbi cache exists (reusing W1B cache if available)."""
    meta_c = W1C_CACHE_DIR / f"ebi_meta_{gcst}.json"
    tbi_c = W1C_CACHE_DIR / f"ebi_{gcst}.tbi"
    old_meta = W1B_CACHE_DIR / f"ebi_meta_{gcst}.json"
    old_tbi = W1B_CACHE_DIR / f"ebi_{gcst}.tbi"
    if old_meta.exists() and old_tbi.exists():
        if not meta_c.exists():
            meta_c.write_bytes(old_meta.read_bytes())
        if not tbi_c.exists():
            tbi_c.write_bytes(old_tbi.read_bytes())
    if meta_c.exists() and tbi_c.exists():
        return json.loads(meta_c.read_text(encoding="utf-8"))

    base = w1b_mr.gwas_ftp_dir(gcst)
    idx_resp = w1b_mr.http_get_retry(base, timeout=(15, 35), retries=3)
    idx_resp.raise_for_status()
    hrefs = [h for h in re.findall(r'href="([^"]+)"', idx_resp.text) if not h.startswith("/") and not h.startswith("?")]
    tsv_f = next((h for h in hrefs if h.endswith(".h.tsv.gz")), next(h for h in hrefs if h.endswith(".tsv.gz")))
    tbi_f = next((h for h in hrefs if h.endswith(".h.tsv.gz.tbi")), next(h for h in hrefs if h.endswith(".tbi")))
    tsv_url = base + tsv_f
    tbi_url = base + tbi_f

    hdr_resp = w1b_mr.http_get_retry(tsv_url, headers={"Range": "bytes=0-65535"}, timeout=(15, 35), retries=3)
    hdr_txt = w1b_mr.decompress_bgzf_span(hdr_resp.content)
    if not hdr_txt.strip():
        hdr_txt = zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(hdr_resp.content).decode("utf-8", errors="replace")
    header_line = hdr_txt.splitlines()[0]
    cols = header_line.lstrip("#").split("\t")

    tbi_resp = w1b_mr.http_get_retry(tbi_url, timeout=(20, 60), retries=3)
    tbi_resp.raise_for_status()
    tbi_c.write_bytes(tbi_resp.content)

    meta = {"study_id": gcst, "tsv_url": tsv_url, "cols": cols}
    meta_c.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def fetch_ebi_window_vars(gcst: str, label: str, chrom: str, start: int, end: int) -> dict[str, Any]:
    """Fetch ALL variants in [start, end] from EBI Tabix (reusing W1B cache if available)."""
    c_path = W1C_CACHE_DIR / f"ebi_win_{gcst}_{label}.json"
    old_c = W1B_CACHE_DIR / f"ebi_win_{gcst}_{label}.json"
    if c_path.exists():
        return json.loads(c_path.read_text(encoding="utf-8"))
    if old_c.exists():
        data = json.loads(old_c.read_text(encoding="utf-8"))
        if data.get("n_variants", 0) > 0:
            c_path.write_text(json.dumps(data), encoding="utf-8")
            return data

    meta = ensure_ebi_index(gcst)
    tbi_bytes = (W1C_CACHE_DIR / f"ebi_{gcst}.tbi").read_bytes()
    spans = w1b_mr.parse_tbi_for_region(tbi_bytes, chrom, start, end)
    if not spans:
        out = {"study_id": gcst, "label": label, "n_variants": 0, "variants": []}
        c_path.write_text(json.dumps(out), encoding="utf-8")
        return out

    cols = meta["cols"]
    col_idx = {c: i for i, c in enumerate(cols)}
    tsv_url = meta["tsv_url"]
    rows: list[dict[str, Any]] = []
    seen_key: set[tuple[int, str, str]] = set()

    for s_byte, e_byte in spans:
        req_end = min(e_byte, s_byte + 10_000_000)
        resp = w1b_mr.http_get_retry(tsv_url, headers={"Range": f"bytes={s_byte}-{req_end}"}, timeout=(15, 45), retries=3)
        txt = w1b_mr.decompress_bgzf_span(resp.content)
        for line in txt.splitlines():
            if not line or line.startswith("#") or line.startswith("hm_variant_id") or line.startswith("chromosome\t"):
                continue
            parts = line.split("\t")
            if len(parts) < len(cols):
                continue
            c_col = parts[col_idx.get("hm_chrom", col_idx.get("chromosome", 0))].replace("chr", "")
            if c_col != chrom:
                continue
            try:
                bp = int(float(parts[col_idx.get("hm_pos", col_idx.get("base_pair_location", 1))]))
            except ValueError:
                continue
            if start <= bp <= end:
                ea = parts[col_idx.get("hm_effect_allele", col_idx.get("effect_allele", 3))].upper()
                oa = parts[col_idx.get("hm_other_allele", col_idx.get("other_allele", 4))].upper()
                key = (bp, ea, oa)
                if key in seen_key:
                    continue
                seen_key.add(key)
                rsid = parts[col_idx.get("hm_rsid", col_idx.get("rsid", 2))] if ("hm_rsid" in col_idx or "rsid" in col_idx) else None
                b_idx = col_idx["hm_beta"] if "hm_beta" in col_idx else (col_idx["beta"] if "beta" in col_idx else -1)
                se_idx = col_idx.get("standard_error", -1)
                p_idx = col_idx.get("p_value", -1)
                eaf_idx = col_idx["hm_effect_allele_frequency"] if "hm_effect_allele_frequency" in col_idx else col_idx.get("effect_allele_frequency", -1)
                if b_idx < 0 or se_idx < 0:
                    continue
                beta_s, se_s = parts[b_idx], parts[se_idx]
                if beta_s in ("", "NA", "NaN", "nan") or se_s in ("", "NA", "NaN", "nan"):
                    continue
                try:
                    b_v = float(beta_s)
                    se_v = float(se_s)
                    p_v = float(parts[p_idx]) if (p_idx >= 0 and parts[p_idx] not in ("", "NA", "NaN", "nan")) else None
                    eaf_v = float(parts[eaf_idx]) if (eaf_idx >= 0 and parts[eaf_idx] not in ("", "NA", "NaN", "nan")) else None
                except ValueError:
                    continue
                if not (math.isfinite(b_v) and math.isfinite(se_v) and se_v > 0):
                    continue
                rows.append({"chr": chrom, "pos": bp, "rsid": rsid, "ea": ea, "oa": oa, "beta": b_v, "se": se_v, "p": p_v, "eaf": eaf_v})

    out = {"study_id": gcst, "label": label, "n_variants": len(rows), "variants": rows}
    c_path.write_text(json.dumps(out), encoding="utf-8")
    return out


def fetch_ebi_point_snps(gcst: str, loci: list[tuple[str, int]], tag: str) -> dict[tuple[str, int], list[dict[str, Any]]]:
    """Batch-fetch specific genome-wide SNPs concurrently (merging only <=8 KB spans) via EBI Tabix."""
    cache = W1C_CACHE_DIR / f"ebi_pts_{gcst}_{tag}.json"
    if cache.exists():
        raw = json.loads(cache.read_text(encoding="utf-8"))
        return {(v["chr"], int(v["pos"])): v["recs"] for v in raw}

    meta = ensure_ebi_index(gcst)
    tbi_bytes = (W1C_CACHE_DIR / f"ebi_{gcst}.tbi").read_bytes()
    cols = meta["cols"]
    col_idx = {c: i for i, c in enumerate(cols)}
    tsv_url = meta["tsv_url"]

    by_chr: dict[str, list[int]] = {}
    for c, p in loci:
        by_chr.setdefault(str(c), []).append(int(p))

    span_jobs: list[tuple[str, int, int, set[int]]] = []
    for chrom, pos_list in sorted(by_chr.items()):
        target_set = set(pos_list)
        all_spans: list[tuple[int, int]] = []
        for bp in sorted(target_set):
            all_spans.extend(w1b_mr.parse_tbi_for_region(tbi_bytes, chrom, max(1, bp - 5), bp + 5))
        if not all_spans:
            continue
        all_spans.sort()
        merged: list[tuple[int, int]] = [all_spans[0]]
        for s_b, e_b in all_spans[1:]:
            if s_b <= merged[-1][1] + 8192:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e_b))
            else:
                merged.append((s_b, e_b))
        for s_b, e_b in merged:
            span_jobs.append((chrom, s_b, min(e_b, s_b + 500_000), target_set))

    b_idx = col_idx["hm_beta"] if "hm_beta" in col_idx else col_idx["beta"]
    se_idx = col_idx["standard_error"]
    eaf_idx = col_idx["hm_effect_allele_frequency"] if "hm_effect_allele_frequency" in col_idx else col_idx.get("effect_allele_frequency", -1)
    c_i = col_idx.get("hm_chrom", col_idx.get("chromosome", 0))
    p_i = col_idx.get("hm_pos", col_idx.get("base_pair_location", 1))
    ea_i = col_idx.get("hm_effect_allele", col_idx.get("effect_allele", 3))
    oa_i = col_idx.get("hm_other_allele", col_idx.get("other_allele", 4))

    def _fetch_job(job: tuple[str, int, int, set[int]]) -> list[tuple[tuple[str, int], dict[str, Any]]]:
        chrom, s_b, e_b, target_set = job
        hits: list[tuple[tuple[str, int], dict[str, Any]]] = []
        resp = w1b_mr.http_get_retry(tsv_url, headers={"Range": f"bytes={s_b}-{e_b}"}, timeout=(15, 35), retries=3)
        txt = w1b_mr.decompress_bgzf_span(resp.content)
        for line in txt.splitlines():
            if not line or line.startswith("#") or line.startswith("hm_variant_id") or line.startswith("chromosome\t"):
                continue
            parts = line.split("\t")
            if len(parts) < len(cols):
                continue
            if parts[c_i].replace("chr", "") != chrom:
                continue
            try:
                bp = int(float(parts[p_i]))
            except ValueError:
                continue
            if bp in target_set:
                try:
                    b_v = float(parts[b_idx])
                    se_v = float(parts[se_idx])
                    eaf_v = float(parts[eaf_idx]) if (eaf_idx >= 0 and parts[eaf_idx] not in ("", "NA", "NaN", "nan")) else None
                except ValueError:
                    continue
                if math.isfinite(b_v) and math.isfinite(se_v) and se_v > 0:
                    hits.append(((chrom, bp), {
                        "chr": chrom, "pos": bp,
                        "ea": parts[ea_i].upper(), "oa": parts[oa_i].upper(),
                        "beta": b_v, "se": se_v, "eaf": eaf_v,
                    }))
        return hits

    out_map: dict[tuple[str, int], list[dict[str, Any]]] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for res_hits in pool.map(_fetch_job, span_jobs):
            for key, rec in res_hits:
                out_map.setdefault(key, []).append(rec)

    cache.write_text(json.dumps([{"chr": k[0], "pos": k[1], "recs": v} for k, v in out_map.items()]), encoding="utf-8")
    print(f"  [EBI-Pts] {gcst}: resolved {len(out_map)}/{len(loci)} loci", flush=True)
    return out_map


def estimate_mtcojo_bxy() -> dict[str, Any]:
    """Estimate genome-wide joint MVMR causal effects b_xy of Standing Height & BMI (+ FatMass sensitivity)
    on Grip Strength, Usual Walking Pace, and Hospital Frailty Risk Score."""
    cache = W1C_CACHE_DIR / "mtcojo_bxy_params.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    print("[mtCOJO-Init] Fetching genome-wide independent Height/BMI/FatMass IVs from Open Targets v4...", flush=True)
    cs_q = """
    query($id: String!, $idx: Int!, $sz: Int!) {
      study(studyId: $id) {
        credibleSets(page: {index: $idx, size: $sz}) {
          rows {
            pValueExponent
            variant { chromosome position referenceAllele alternateAllele }
          }
        }
      }
    }
    """
    selected_loci: dict[tuple[str, int], dict[str, Any]] = {}
    taken_by_chr: dict[str, list[int]] = {}
    exp_quota = 65
    for cov_sid, pages in [("GCST90691864", [0, 1, 2]), ("GCST90018947", [0, 1, 2]), ("GCST90691779", [0, 1, 2])]:
        cov_count = 0
        for pg in pages:
            if cov_count >= exp_quota:
                break
            d = w1b_mr.ot_graphql(cs_q, {"id": cov_sid, "idx": pg, "sz": 100})
            rows = ((d.get("study") or {}).get("credibleSets") or {}).get("rows") or []
            for r in rows:
                var = r.get("variant") or {}
                chrom = str(var.get("chromosome") or "").replace("chr", "")
                pos = var.get("position")
                ref = str(var.get("referenceAllele") or "").upper()
                alt = str(var.get("alternateAllele") or "").upper()
                if chrom not in {str(i) for i in range(1, 23)} or not pos or not ref or not alt:
                    continue
                pos_i = int(pos)
                if len(ref) != 1 or len(alt) != 1 or ref + alt in ("AT", "TA", "CG", "GC"):
                    continue
                if any(abs(pos_i - p0) < 1_000_000 for p0 in taken_by_chr.get(chrom, [])):
                    continue
                taken_by_chr.setdefault(chrom, []).append(pos_i)
                selected_loci[(chrom, pos_i)] = {"chr": chrom, "pos": pos_i, "ea": alt, "oa": ref, "source": cov_sid}
                cov_count += 1
                if cov_count >= exp_quota:
                    break

    loci_list = sorted(selected_loci.keys())
    print(f"[mtCOJO-Init] Querying {len(loci_list)} balanced LD-pruned (>=1 Mb) GWS instruments across 6 EBI Tabix studies...", flush=True)
    study_pts = {
        sid: fetch_ebi_point_snps(sid, loci_list, f"mvmr_bal_{len(loci_list)}")
        for sid in ALL_EBI_STUDIES
    }

    aligned_rows: list[dict[str, Any]] = []
    for c, p in loci_list:
        ref_info = selected_loci[(c, p)]
        rec_by_sid: dict[str, tuple[float, float]] = {}
        ok = True
        for sid in ALL_EBI_STUDIES:
            cand_list = study_pts[sid].get((c, p), [])
            matched = None
            for cand in cand_list:
                hb, _ = w1b_mr.harmonize_beta(cand["beta"], cand["ea"], cand["oa"], ref_info["ea"], ref_info["oa"], cand.get("eaf"))
                if hb is not None:
                    matched = (hb, cand["se"])
                    break
            if matched is None:
                ok = False
                break
            rec_by_sid[sid] = matched
        if ok:
            aligned_rows.append({
                "chr": c, "pos": p, "ea": ref_info["ea"], "oa": ref_info["oa"],
                "source": ref_info["source"], "data": rec_by_sid,
            })

    if len(aligned_rows) < 60:
        raise RuntimeError(f"Insufficient aligned MVMR instruments ({len(aligned_rows)}) for mtCOJO b_xy estimation")

    n_by_src = {
        sid: sum(1 for r in aligned_rows if r["source"] == sid)
        for sid in ("GCST90691864", "GCST90018947", "GCST90691779")
    }
    b_ht = np.array([r["data"]["GCST90691864"][0] for r in aligned_rows], dtype=np.float64)
    se_ht = np.array([r["data"]["GCST90691864"][1] for r in aligned_rows], dtype=np.float64)
    b_bmi = np.array([r["data"]["GCST90018947"][0] for r in aligned_rows], dtype=np.float64)
    se_bmi = np.array([r["data"]["GCST90018947"][1] for r in aligned_rows], dtype=np.float64)
    b_fat = np.array([r["data"]["GCST90691779"][0] for r in aligned_rows], dtype=np.float64)
    se_fat = np.array([r["data"]["GCST90691779"][1] for r in aligned_rows], dtype=np.float64)

    f_ht = float(np.mean((b_ht / se_ht) ** 2))
    f_bmi = float(np.mean((b_bmi / se_bmi) ** 2))
    f_fat = float(np.mean((b_fat / se_fat) ** 2))
    if min(f_ht, f_bmi, f_fat) <= 10.0:
        raise RuntimeError(f"Weak instrument F detected: Height={f_ht:.2f}, BMI={f_bmi:.2f}, FatMass={f_fat:.2f}")

    # Sanderson-Windmeijer conditional F-statistics for 2-covariate MVMR (Height & BMI)
    def sw_cond_f(y_b: np.ndarray, y_se: np.ndarray, x_other: np.ndarray) -> float:
        w_vec = 1.0 / (y_se ** 2)
        wx = x_other * w_vec[:, None]
        coef = np.linalg.lstsq(x_other * np.sqrt(w_vec)[:, None], y_b * np.sqrt(w_vec), rcond=None)[0]
        resid = y_b - x_other @ coef
        return float(np.sum((resid / y_se) ** 2) / max(1, len(y_b) - x_other.shape[1]))

    sw_f_ht = sw_cond_f(b_ht, se_ht, b_bmi[:, None])
    sw_f_bmi = sw_cond_f(b_bmi, se_bmi, b_ht[:, None])

    # Genome-wide z-score correlation across non-extreme residuals for Track B mtCOJO cov_term
    z_ht_all = b_ht / se_ht
    z_bmi_all = b_bmi / se_bmi
    r_ht_bmi_gw = float(np.clip(np.corrcoef(z_ht_all, z_bmi_all)[0, 1], -0.4, 0.4))

    X2 = np.column_stack([b_ht, b_bmi])
    X3 = np.column_stack([b_ht, b_bmi, b_fat])

    models_by_outcome: dict[str, Any] = {}
    for out_sid, o_meta in EBI_CONDITIONED_OUTCOMES.items():
        by = np.array([r["data"][out_sid][0] for r in aligned_rows], dtype=np.float64)
        sey = np.array([r["data"][out_sid][1] for r in aligned_rows], dtype=np.float64)
        w = 1.0 / (sey ** 2)
        W_X2 = X2 * w[:, None]
        xtx2 = X2.T @ W_X2
        cov_b2 = np.linalg.inv(xtx2)
        b_xy2 = cov_b2 @ (W_X2.T @ by)
        resid2 = by - X2 @ b_xy2
        q_resid2 = float(np.sum(w * (resid2 ** 2)))
        scale_re2 = max(1.0, q_resid2 / max(1, len(aligned_rows) - 2))
        cov_b2_re = cov_b2 * scale_re2
        se_b2_re = np.sqrt(np.diag(cov_b2_re))
        p_b2 = [float(2.0 * stats.norm.sf(abs(b_xy2[k] / se_b2_re[k]))) for k in range(2)]

        # 3-covariate sensitivity (+ FatMass)
        W_X3 = X3 * w[:, None]
        cov_b3 = np.linalg.inv(X3.T @ W_X3)
        b_xy3 = cov_b3 @ (W_X3.T @ by)
        resid3 = by - X3 @ b_xy3
        scale_re3 = max(1.0, float(np.sum(w * (resid3 ** 2))) / max(1, len(aligned_rows) - 3))
        cov_b3_re = cov_b3 * scale_re3
        se_b3_re = np.sqrt(np.diag(cov_b3_re))

        # Empirical residual error correlation with covariate Z-scores across weak-instrument subset
        z_res = resid2 / sey
        m_null_ht = np.abs(z_ht_all) < 3.0
        m_null_bmi = np.abs(z_bmi_all) < 3.0
        r_y_ht_emp = float(np.clip(np.corrcoef(z_res[m_null_ht], z_ht_all[m_null_ht])[0, 1], -0.4, 0.4)) if int(np.sum(m_null_ht)) >= 20 else 0.0
        r_y_bmi_emp = float(np.clip(np.corrcoef(z_res[m_null_bmi], z_bmi_all[m_null_bmi])[0, 1], -0.4, 0.4)) if int(np.sum(m_null_bmi)) >= 20 else 0.0

        models_by_outcome[out_sid] = {
            "label": o_meta["label"],
            "n_instruments": len(aligned_rows),
            "b_xy_height_bmi": [float(b_xy2[0]), float(b_xy2[1])],
            "se_re_height_bmi": [float(se_b2_re[0]), float(se_b2_re[1])],
            "p_height_bmi": p_b2,
            "cov_b_re": cov_b2_re.tolist(),
            "q_resid": q_resid2,
            "scale_re": float(scale_re2),
            "r_ht_bmi_emp": r_ht_bmi_gw,
            "r_y_ht_emp": r_y_ht_emp,
            "r_y_bmi_emp": r_y_bmi_emp,
            "b_xy_3cov_height_bmi_fat": [float(x) for x in b_xy3],
            "se_re_3cov": [float(x) for x in se_b3_re],
            "cov_b3_re": cov_b3_re.tolist(),
        }

    out = w1b_mr.sanitize_floats({
        "n_aligned_instruments": len(aligned_rows),
        "n_ivs_by_source_exposure": n_by_src,
        "mean_instrument_f_height": f_ht,
        "mean_instrument_f_bmi": f_bmi,
        "mean_instrument_f_fatmass": f_fat,
        "sw_cond_f_height": sw_f_ht,
        "sw_cond_f_bmi": sw_f_bmi,
        "models": models_by_outcome,
    })
    cache.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def compute_mtcojo_cis_window(
    out_vars: list[dict[str, Any]],
    ht_vars: list[dict[str, Any]],
    bmi_vars: list[dict[str, Any]],
    b_xy: np.ndarray,
    cov_b: np.ndarray,
    fat_vars: list[dict[str, Any]] | None = None,
    b_xy3: np.ndarray | None = None,
    cov_b3: np.ndarray | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Condition cis-window GWAS variants on Height + BMI (exact Zhu et al. 2018 multivariate mtCOJO)."""
    ht_by_pos: dict[int, list[dict[str, Any]]] = {}
    for v in ht_vars:
        ht_by_pos.setdefault(int(v["pos"]), []).append(v)
    bmi_by_pos: dict[int, list[dict[str, Any]]] = {}
    for v in bmi_vars:
        bmi_by_pos.setdefault(int(v["pos"]), []).append(v)
    fat_by_pos: dict[int, list[dict[str, Any]]] = {}
    if fat_vars:
        for v in fat_vars:
            fat_by_pos.setdefault(int(v["pos"]), []).append(v)

    matched_rows: list[dict[str, Any]] = []
    zy_l, zht_l, zbmi_l = [], [], []
    for ov in out_vars:
        pos = int(ov["pos"])
        ea, oa = ov["ea"], ov["oa"]
        eaf = ov.get("eaf")
        if eaf is not None and len(ea) == 1 and len(oa) == 1 and ea + oa in ("AT", "TA", "CG", "GC") and 0.42 <= float(eaf) <= 0.58:
            continue
        ht_m = None
        for hv in ht_by_pos.get(pos, []):
            hb, _ = w1b_mr.harmonize_beta(hv["beta"], hv["ea"], hv["oa"], ea, oa, hv.get("eaf"))
            if hb is not None:
                ht_m = (hb, hv["se"])
                break
        bmi_m = None
        for bv in bmi_by_pos.get(pos, []):
            bb, _ = w1b_mr.harmonize_beta(bv["beta"], bv["ea"], bv["oa"], ea, oa, bv.get("eaf"))
            if bb is not None:
                bmi_m = (bb, bv["se"])
                break
        if ht_m is None or bmi_m is None:
            continue
        fat_m = None
        if fat_by_pos:
            for fv in fat_by_pos.get(pos, []):
                fb, _ = w1b_mr.harmonize_beta(fv["beta"], fv["ea"], fv["oa"], ea, oa, fv.get("eaf"))
                if fb is not None:
                    fat_m = (fb, fv["se"])
                    break
        matched_rows.append({
            "chr": ov["chr"], "pos": pos, "rsid": ov.get("rsid"), "ea": ea, "oa": oa, "eaf": eaf,
            "b_y": float(ov["beta"]), "se_y": float(ov["se"]),
            "b_ht": ht_m[0], "se_ht": ht_m[1],
            "b_bmi": bmi_m[0], "se_bmi": bmi_m[1],
            "b_fat": fat_m[0] if fat_m else None, "se_fat": fat_m[1] if fat_m else None,
        })
        zy_l.append(float(ov["beta"]) / float(ov["se"]))
        zht_l.append(ht_m[0] / ht_m[1])
        zbmi_l.append(bmi_m[0] / bmi_m[1])

    if not matched_rows:
        return [], {"n_matched": 0}

    # Estimate empirical error correlation on low-signal SNPs (|Z| < 2.0) in the cis-window
    zy_a = np.array(zy_l, dtype=np.float64)
    zht_a = np.array(zht_l, dtype=np.float64)
    zbmi_a = np.array(zbmi_l, dtype=np.float64)
    null_m = (np.abs(zy_a) < 2.5) & (np.abs(zht_a) < 2.5) & (np.abs(zbmi_a) < 2.5)
    if int(np.sum(null_m)) >= 25:
        r_ht_bmi = float(np.clip(np.corrcoef(zht_a[null_m], zbmi_a[null_m])[0, 1], -0.4, 0.4))
        r_y_ht = float(np.clip(np.corrcoef(zy_a[null_m], zht_a[null_m])[0, 1], -0.5, 0.5))
        r_y_bmi = float(np.clip(np.corrcoef(zy_a[null_m], zbmi_a[null_m])[0, 1], -0.5, 0.5))
    else:
        r_ht_bmi, r_y_ht, r_y_bmi = 0.0, 0.0, 0.0

    cond_rows: list[dict[str, Any]] = []
    for row in matched_rows:
        bx_vec = np.array([row["b_ht"], row["b_bmi"]], dtype=np.float64)
        sx_vec = np.array([row["se_ht"], row["se_bmi"]], dtype=np.float64)
        sy = row["se_y"]
        b_cond = float(row["b_y"] - float(b_xy @ bx_vec))

        vx = np.array([
            [sx_vec[0] ** 2, r_ht_bmi * sx_vec[0] * sx_vec[1]],
            [r_ht_bmi * sx_vec[0] * sx_vec[1], sx_vec[1] ** 2],
        ], dtype=np.float64)
        cov_term = 2.0 * (b_xy[0] * r_y_ht * sy * sx_vec[0] + b_xy[1] * r_y_bmi * sy * sx_vec[1])
        var_cond = (sy ** 2) + float(b_xy @ vx @ b_xy) + float(bx_vec @ cov_b @ bx_vec) - cov_term
        var_cond = max(var_cond, 0.25 * (sy ** 2))
        se_cond = math.sqrt(var_cond)
        p_cond = float(2.0 * stats.norm.sf(abs(b_cond / se_cond)))

        b_cond3 = None
        se_cond3 = None
        if b_xy3 is not None and cov_b3 is not None and row["b_fat"] is not None:
            bx3 = np.array([row["b_ht"], row["b_bmi"], row["b_fat"]], dtype=np.float64)
            b_cond3 = float(row["b_y"] - float(b_xy3 @ bx3))
            vx3 = np.diag([row["se_ht"] ** 2, row["se_bmi"] ** 2, float(row["se_fat"]) ** 2])
            var3 = max((sy ** 2) + float(b_xy3 @ vx3 @ b_xy3) + float(bx3 @ cov_b3 @ bx3), 0.25 * (sy ** 2))
            se_cond3 = math.sqrt(var3)

        cond_rows.append({
            **row,
            "b_cond": b_cond,
            "se_cond": se_cond,
            "p_cond": p_cond,
            "b_cond3": b_cond3,
            "se_cond3": se_cond3,
        })

    return cond_rows, {
        "n_matched": len(cond_rows),
        "r_ht_bmi_null": r_ht_bmi,
        "r_y_ht_null": r_y_ht,
        "r_y_bmi_null": r_y_bmi,
    }


def run_expanded_discovery(l2g_threshold: float = 0.45) -> dict[str, Any]:
    """Scan Open Targets v4 credible sets across Walking Pace + FinnGen R12 + Hospital Frailty."""
    cache = W1C_CACHE_DIR / "w1c_expanded_ot_discovery.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    study_q = """
    query($id: String!, $idx: Int!, $sz: Int!) {
      study(studyId: $id) {
        id traitFromSource nSamples nCases
        credibleSets(page: {index: $idx, size: $sz}) {
          count
          rows {
            studyLocusId pValueMantissa pValueExponent beta standardError
            variant { id rsIds chromosome position referenceAllele alternateAllele }
            l2GPredictions(page: {index: 0, size: 15}) {
              rows {
                score
                target { id approvedSymbol biotype }
              }
            }
          }
        }
      }
    }
    """
    study_counts: dict[str, Any] = {}
    gene_hits: dict[str, list[dict[str, Any]]] = {}
    kill_hits: dict[str, int] = {k: 0 for k in PERMANENT_KILL_LIST}

    for sid, smeta in NEW_FUNCTIONAL_GWAS_STUDIES.items():
        idx = 0
        cs_total = 0
        rows_collected: list[dict[str, Any]] = []
        while True:
            d = w1b_mr.ot_graphql(study_q, {"id": sid, "idx": idx, "sz": 100})
            st = d.get("study") or {}
            cs_obj = st.get("credibleSets") or {}
            cs_total = int(cs_obj.get("count") or 0)
            rows = cs_obj.get("rows") or []
            rows_collected.extend(rows)
            if len(rows_collected) >= cs_total or not rows:
                break
            idx += 1

        study_counts[sid] = {
            "domain": smeta["domain"],
            "label": smeta["label"],
            "n_samples": st.get("nSamples") or smeta["n"],
            "n_cases": st.get("nCases") or 0,
            "credible_sets_count": cs_total,
            "credible_sets_fetched": len(rows_collected),
        }
        print(f"[OT-NewGWAS] {sid:32s} | CS={cs_total:3d} | {smeta['label']}", flush=True)

        for cs in rows_collected:
            var = cs.get("variant") or {}
            mant = cs.get("pValueMantissa")
            exp = cs.get("pValueExponent")
            p_val = float(mant) * (10.0 ** int(exp)) if (mant is not None and exp is not None and int(exp) > -308) else 0.0
            for pred in (cs.get("l2GPredictions") or {}).get("rows") or []:
                tgt = pred.get("target") or {}
                eid = tgt.get("id")
                sym = str(tgt.get("approvedSymbol") or "").upper()
                biotype = tgt.get("biotype")
                score = float(pred.get("score") or 0.0)
                if not eid or not sym:
                    continue
                if sym in PERMANENT_KILL_LIST and score >= 0.30:
                    kill_hits[sym] += 1
                    continue
                if sym in PERMANENT_KILL_LIST:
                    continue
                if biotype == "protein_coding" and score >= l2g_threshold:
                    gene_hits.setdefault(sym, []).append({
                        "study_id": sid, "domain": smeta["domain"], "trait": smeta["label"],
                        "study_locus_id": cs.get("studyLocusId"), "variant_id": var.get("id"),
                        "rsid": (var.get("rsIds") or [None])[0],
                        "chr": var.get("chromosome"), "pos": var.get("position"),
                        "ref": var.get("referenceAllele"), "alt": var.get("alternateAllele"),
                        "beta": cs.get("beta"), "se": cs.get("standardError"),
                        "p_mantissa": mant, "p_exponent": exp, "p_value": p_val,
                        "ensembl_id": eid, "symbol": sym, "l2g_score": score,
                    })

    # Batch-fetch Open Targets target annotations (strict SM tractability, genomic location, UniProt, safety)
    symbols = sorted(gene_hits.keys())
    target_meta: dict[str, dict[str, Any]] = {}
    t_fields = """
      id approvedSymbol approvedName
      genomicLocation { chromosome start end strand }
      proteinIds { id source }
      tractability { label modality value }
      safetyLiabilities { event effects { direction dosing } datasource }
    """
    for i in range(0, len(symbols), 10):
        chunk = symbols[i : i + 10]
        aliases = [
            f't{k}: target(ensemblId: "{gene_hits[sym][0]["ensembl_id"]}") {{ {t_fields} }}'
            for k, sym in enumerate(chunk)
        ]
        bd = w1b_mr.ot_graphql("query { " + " ".join(aliases) + " }", timeout=45)
        for k, sym in enumerate(chunk):
            td = bd.get(f"t{k}") or {}
            sm_labels = [tr["label"] for tr in (td.get("tractability") or []) if tr.get("modality") == "SM" and tr.get("value")]
            pids = [p["id"] for p in (td.get("proteinIds") or []) if "swissprot" in str(p.get("source") or "").lower()]
            if not pids:
                pids = [p["id"] for p in (td.get("proteinIds") or [])]
            target_meta[sym] = {
                "symbol": sym,
                "ensembl_id": gene_hits[sym][0]["ensembl_id"],
                "approved_name": td.get("approvedName"),
                "uniprot_id": pids[0] if pids else None,
                "genomic_location": td.get("genomicLocation"),
                "sm_tractability_labels": sm_labels,
                "has_strict_sm_tractability": bool(set(sm_labels) & w1b_mr.STRICT_SM_LABELS),
                "safety_liabilities": td.get("safetyLiabilities") or [],
                "gwas_hits": gene_hits[sym],
                "gwas_studies": sorted({h["study_id"] for h in gene_hits[sym]}),
                "n_gwas_studies": len({h["study_id"] for h in gene_hits[sym]}),
                "max_l2g": max(h["l2g_score"] for h in gene_hits[sym]),
            }

    out = w1b_mr.sanitize_floats({
        "study_counts": study_counts,
        "kill_list_gwas_hits_excluded": kill_hits,
        "n_unique_non_killed_protein_coding_l2g_ge_045": len(target_meta),
        "n_strict_sm_candidates": sum(1 for v in target_meta.values() if v["has_strict_sm_tractability"]),
        "candidates_by_symbol": target_meta,
    })
    cache.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def deconvolve_new_strict_sm_candidates(new_symbols: list[str]) -> dict[str, Any]:
    """Run HND-006 / dual-reference deconvolution on newly discovered strict-SM candidates."""
    cache = W1C_CACHE_DIR / "w1c_new_candidates_deconv.json"
    if cache.exists():
        d = json.loads(cache.read_text(encoding="utf-8"))
        if set(new_symbols) <= set(d.get("deconv_by_symbol", {}).keys()):
            return d

    if not new_symbols:
        out = {"deconv_by_symbol": {}, "n_tested": 0}
        cache.write_text(json.dumps(out, indent=2), encoding="utf-8")
        return out

    fake_f1 = {"candidates_by_symbol": {s: {"symbol": s} for s in new_symbols}}
    res = w1b_f12.run_filter2_deconvolution(fake_f1)
    out = w1b_mr.sanitize_floats({
        "n_tested": len(new_symbols),
        "deconv_by_symbol": res["deconv_by_symbol"],
        "gse157585_batch_audit": res["gse157585_batch_audit"],
        "cohort_sample_counts": res["cohort_sample_counts"],
    })
    cache.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def fetch_ot_coloc_w1c(symbol: str, ensembl_id: str, gwas_hits: list[dict[str, Any]]) -> dict[str, Any]:
    """Query Open Targets v4 cis-QTLs + colocalisation across ALL 16 functional studies + Height/BMI/disease."""
    cache = W1C_CACHE_DIR / f"ot_qtl_coloc_w1c_{symbol}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    cs_q = """
    query($eid: String!, $idx: Int!) {
      target(ensemblId: $eid) {
        credibleSets(page: {index: $idx, size: 100}) {
          count
          rows {
            studyLocusId studyId studyType qtlGeneId
            chromosome position beta standardError pValueMantissa pValueExponent
            effectAlleleFrequencyFromSource sampleSize
            variant { id chromosome position referenceAllele alternateAllele rsIds }
            study { id studyType projectId traitFromSource nSamples biosample { biosampleId biosampleName } }
          }
        }
      }
    }
    """
    qtl_rows: list[dict[str, Any]] = []
    idx = 0
    while idx < 4:
        d = w1b_mr.ot_graphql(cs_q, {"eid": ensembl_id, "idx": idx})
        cs = (d.get("target") or {}).get("credibleSets") or {}
        qtl_rows.extend(cs.get("rows") or [])
        if len(qtl_rows) >= int(cs.get("count") or 0) or not cs.get("rows"):
            break
        idx += 1

    gwas_sl_ids = [h["study_locus_id"] for h in gwas_hits if h.get("study_locus_id")]
    muscle_eqtls = [r for r in qtl_rows if r.get("studyType") == "eqtl" and "muscle" in str(((r.get("study") or {}).get("biosample") or {}).get("biosampleName") or "").lower()]
    pqtl_rows = [r for r in qtl_rows if r.get("studyType") == "pqtl"]
    fib_adip_eqtls = [r for r in qtl_rows if r.get("studyType") == "eqtl" and any(k in str(((r.get("study") or {}).get("biosample") or {}).get("biosampleName") or "").lower() for k in ("fibroblast", "adipose"))]

    sl_to_inspect = list(dict.fromkeys(
        gwas_sl_ids[:8]
        + [r["studyLocusId"] for r in muscle_eqtls[:2]]
        + [r["studyLocusId"] for r in pqtl_rows[:2]]
        + [r["studyLocusId"] for r in fib_adip_eqtls[:1]]
    ))

    sl_fields = """
        studyLocusId studyId studyType qtlGeneId
        beta standardError pValueMantissa pValueExponent
        variant { id chromosome position referenceAllele alternateAllele rsIds }
        study { id traitFromSource studyType projectId nSamples biosample { biosampleName } }
        colocalisation(page: {index: 0, size: 100}) {
          count
          rows {
            h3 h4 clpp numberColocalisingVariants
            otherStudyLocus {
              studyLocusId studyId studyType qtlGeneId
              beta standardError pValueMantissa pValueExponent
              effectAlleleFrequencyFromSource sampleSize
              variant { id chromosome position referenceAllele alternateAllele rsIds }
              study { id traitFromSource studyType projectId nSamples biosample { biosampleName } }
            }
          }
        }
    """
    inspected_cs: list[dict[str, Any]] = []
    for i in range(0, len(sl_to_inspect), 5):
        chunk = sl_to_inspect[i : i + 5]
        alias_lines = [f'q{k}: credibleSet(studyLocusId: "{sl}") {{ {sl_fields} }}' for k, sl in enumerate(chunk)]
        try:
            bd = w1b_mr.ot_graphql("query { " + " ".join(alias_lines) + " }", timeout=45)
            for k in range(len(chunk)):
                if bd.get(f"q{k}"):
                    inspected_cs.append(bd[f"q{k}"])
        except Exception as exc:
            print(f"[WARN] OT batch CS query error for {symbol}: {exc}", flush=True)

    qtl_gwas_colocs: list[dict[str, Any]] = []
    height_colocs: list[dict[str, Any]] = []
    bmi_colocs: list[dict[str, Any]] = []
    disease_colocs: list[dict[str, Any]] = []
    lead_var_ids: set[str] = {
        (r.get("variant") or {}).get("id")
        for r in (muscle_eqtls + pqtl_rows + fib_adip_eqtls[:4])
        if (r.get("variant") or {}).get("id")
    }

    for cs_det in inspected_cs:
        sl_id = str(cs_det.get("studyLocusId") or "")
        st = cs_det.get("study") or {}
        st_id = st.get("id")
        st_type = cs_det.get("studyType")

        for col in (cs_det.get("colocalisation") or {}).get("rows") or []:
            oth = col.get("otherStudyLocus") or {}
            ost = oth.get("study") or {}
            ost_id = ost.get("id")
            ost_type = oth.get("studyType")
            otrait = str(ost.get("traitFromSource") or "").lower()
            h4 = float(col.get("h4") or 0.0)
            h3 = float(col.get("h3") or 0.0)
            clpp = float(col.get("clpp") or 0.0) if col.get("clpp") is not None else None

            if st_id in ALL_FUNCTIONAL_STUDIES and ost_type in ("eqtl", "pqtl", "sqtl") and (oth.get("qtlGeneId") == ensembl_id or not oth.get("qtlGeneId")):
                v1, v2 = cs_det.get("variant") or {}, oth.get("variant") or {}
                if v2.get("id"):
                    lead_var_ids.add(v2["id"])
                qtl_gwas_colocs.append({
                    "direction": "gwas_to_qtl", "gwas_study_id": st_id, "gwas_domain": ALL_FUNCTIONAL_STUDIES[st_id]["domain"],
                    "gwas_trait": ALL_FUNCTIONAL_STUDIES[st_id]["label"], "gwas_variant_id": v1.get("id"),
                    "gwas_beta": cs_det.get("beta"), "qtl_study_locus_id": oth.get("studyLocusId"), "qtl_type": ost_type,
                    "qtl_gene_id": oth.get("qtlGeneId"),
                    "qtl_biosample": (ost.get("biosample") or {}).get("biosampleName") or ost.get("projectId"),
                    "qtl_variant_id": v2.get("id"), "qtl_beta": oth.get("beta"), "h4": h4, "h3": h3, "clpp": clpp,
                })
            elif st_type in ("eqtl", "pqtl", "sqtl") and ost_id in ALL_FUNCTIONAL_STUDIES:
                v1, v2 = cs_det.get("variant") or {}, oth.get("variant") or {}
                if v1.get("id"):
                    lead_var_ids.add(v1["id"])
                qtl_gwas_colocs.append({
                    "direction": "qtl_to_gwas", "gwas_study_id": ost_id, "gwas_domain": ALL_FUNCTIONAL_STUDIES[ost_id]["domain"],
                    "gwas_trait": ALL_FUNCTIONAL_STUDIES[ost_id]["label"], "gwas_variant_id": v2.get("id"),
                    "gwas_beta": oth.get("beta"), "qtl_study_locus_id": sl_id, "qtl_type": st_type,
                    "qtl_gene_id": cs_det.get("qtlGeneId"),
                    "qtl_biosample": (st.get("biosample") or {}).get("biosampleName") or st.get("projectId"),
                    "qtl_variant_id": v1.get("id"), "qtl_beta": cs_det.get("beta"), "h4": h4, "h3": h3, "clpp": clpp,
                })

            if any(w in otrait for w in ("standing height", "sitting height", "body height", "height")):
                height_colocs.append({"source_sl": sl_id, "other_study_id": ost_id, "trait": ost.get("traitFromSource"), "h4": h4, "h3": h3})
            if w1b_mr.BMI_REGEX.search(otrait):
                bmi_colocs.append({"source_sl": sl_id, "other_study_id": ost_id, "trait": ost.get("traitFromSource"), "h4": h4, "h3": h3})
            if ost_type == "gwas" and ost_id not in ALL_FUNCTIONAL_STUDIES and h4 >= 0.70 and "height" not in otrait and not w1b_mr.BMI_REGEX.search(otrait):
                disease_colocs.append({"source_sl": sl_id, "other_study_id": ost_id, "trait": ost.get("traitFromSource"), "h4": h4, "h3": h3})

    variant_consequences: dict[str, Any] = {}
    lead_list = sorted(lead_var_ids)[:12]
    if lead_list:
        v_aliases = [f'v{k}: variant(variantId: "{vid}") {{ id rsIds mostSevereConsequence {{ id label }} }}' for k, vid in enumerate(lead_list)]
        try:
            v_bd = w1b_mr.ot_graphql("query { " + " ".join(v_aliases) + " }", timeout=35)
            for k, vid in enumerate(lead_list):
                vd = v_bd.get(f"v{k}") or {}
                if vd:
                    msc = (vd.get("mostSevereConsequence") or {}).get("label") or ""
                    variant_consequences[vid] = {
                        "rsid": (vd.get("rsIds") or [None])[0],
                        "most_severe_consequence": msc,
                        "is_pav_missense": any(w in msc.lower() for w in ("missense", "stop_", "frameshift", "inframe_")),
                    }
        except Exception as exc:
            print(f"[WARN] variant consequence query failed for {symbol}: {exc}", flush=True)

    out = w1b_mr.sanitize_floats({
        "n_ot_qtl_credible_sets": len(qtl_rows),
        "n_muscle_eqtl_cs": len(muscle_eqtls),
        "n_pqtl_cs": len(pqtl_rows),
        "n_fib_adip_eqtl_cs": len(fib_adip_eqtls),
        "qtl_loci_summary": [
            {
                "studyLocusId": r["studyLocusId"], "studyId": r["studyId"], "studyType": r["studyType"],
                "biosample": ((r.get("study") or {}).get("biosample") or {}).get("biosampleName") or (r.get("study") or {}).get("projectId"),
                "variant_id": (r.get("variant") or {}).get("id"),
                "rsid": ((r.get("variant") or {}).get("rsIds") or [None])[0],
                "chr": (r.get("variant") or {}).get("chromosome"), "pos": (r.get("variant") or {}).get("position"),
                "ref": (r.get("variant") or {}).get("referenceAllele"), "alt": (r.get("variant") or {}).get("alternateAllele"),
                "beta": r.get("beta"), "se": r.get("standardError"),
                "p_mantissa": r.get("pValueMantissa"), "p_exponent": r.get("pValueExponent"),
                "eaf": r.get("effectAlleleFrequencyFromSource"),
            }
            for r in (muscle_eqtls + pqtl_rows + fib_adip_eqtls[:6])
        ],
        "qtl_gwas_colocs": sorted(qtl_gwas_colocs, key=lambda x: -x["h4"]),
        "max_height_h4": max((x["h4"] for x in height_colocs), default=0.0),
        "max_bmi_h4": max((x["h4"] for x in bmi_colocs), default=0.0),
        "max_disease_h4": max((x["h4"] for x in disease_colocs), default=0.0),
        "top_disease_coloc": max(disease_colocs, key=lambda x: x["h4"], default=None),
        "variant_consequences": variant_consequences,
    })
    cache.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def fetch_gtex_with_cache(symbol: str, ensembl_id: str) -> dict[str, Any]:
    """Fetch GTEx v10 profile reusing W1B/W1C cache or Open Targets v4 baselineExpression (GTEx TPM)."""
    c1 = W1B_CACHE_DIR / f"gtex_v10_{symbol}.json"
    c2 = W1C_CACHE_DIR / f"gtex_v10_{symbol}.json"
    if c2.exists():
        data = json.loads(c2.read_text(encoding="utf-8"))
        if "muscle_skeletal_tpm" in data and data.get("muscle_skeletal_tpm") is not None:
            return data
    if c1.exists():
        data = json.loads(c1.read_text(encoding="utf-8"))
        if "muscle_skeletal_tpm" in data and data.get("muscle_skeletal_tpm") is not None:
            c2.write_text(json.dumps(data), encoding="utf-8")
            return data

    if ensembl_id:
        try:
            q = (
                f'query {{ target(ensemblId: "{ensembl_id}") {{ '
                f'baselineExpression(page: {{ index: 0, size: 2000 }}) {{ '
                f'rows {{ datasourceId unit median tissueBiosampleFromSource }} }} }} }}'
            )
            gd = w1b_mr.ot_graphql(q, timeout=35)
            rows = ((gd.get("target") or {}).get("baselineExpression") or {}).get("rows") or []
            gtex_rows = [
                r for r in rows
                if str(r.get("datasourceId") or "").lower() == "gtex"
                and r.get("median") is not None
                and math.isfinite(float(r["median"]))
            ]
            if gtex_rows:
                m_tpm: float | None = None
                brain_vals: list[float] = []
                heart_vals: list[float] = []
                artery_vals: list[float] = []
                fib_tpm: float | None = None
                adip_tpm: float | None = None
                for row in gtex_rows:
                    t = str(row.get("tissueBiosampleFromSource") or "").lower().replace("_", " ").replace("-", " ")
                    val = float(row["median"])
                    if "muscle" in t and "skeletal" in t:
                        m_tpm = val
                    elif t.startswith("brain"):
                        brain_vals.append(val)
                    elif t.startswith("heart"):
                        heart_vals.append(val)
                    elif t.startswith("artery"):
                        artery_vals.append(val)
                    elif "fibroblast" in t:
                        fib_tpm = val
                    elif "adipose" in t and "subcutaneous" in t:
                        adip_tpm = val
                cns_max = max(brain_vals) if brain_vals else None
                heart_max = max(heart_vals) if heart_vals else None
                vasc_max = max(artery_vals) if artery_vals else None
                if m_tpm is not None:
                    out = w1b_mr.sanitize_floats({
                        "gencode_id": ensembl_id,
                        "muscle_skeletal_tpm": m_tpm,
                        "max_brain_cns_tpm": cns_max,
                        "max_heart_cardiac_tpm": heart_max,
                        "max_artery_vascular_tpm": vasc_max,
                        "fibroblast_tpm": fib_tpm,
                        "adipose_subcutaneous_tpm": adip_tpm,
                        "muscle_to_cns_ratio": (m_tpm / cns_max) if (cns_max is not None and cns_max > 0.0) else None,
                        "muscle_to_cardiac_ratio": (m_tpm / heart_max) if (heart_max is not None and heart_max > 0.0) else None,
                        "muscle_to_vascular_ratio": (m_tpm / vasc_max) if (vasc_max is not None and vasc_max > 0.0) else None,
                        "n_muscle_eqtls_sig": 0,
                        "muscle_eqtls": [],
                        "gtex_source": "OpenTargets_v4_GTEx_baselineExpression",
                    })
                    c2.write_text(json.dumps(out, indent=2), encoding="utf-8")
                    return out
        except Exception as exc:
            print(f"[WARN] OT baselineExpression GTEx fallback failed for {symbol}: {exc}", flush=True)

    return w1b_mr.fetch_gtex_v10_profile(symbol, ensembl_id)


CHEMBL_SEM = threading.Semaphore(2)


def fetch_pdb_with_cache(symbol: str, uniprot_id: str | None) -> dict[str, Any]:
    """Fetch PDBe WT human PDB <= 2.8 A audit reusing valid caches cleanly."""
    c1 = W1B_CACHE_DIR / f"pdb_v2_{symbol}.json"
    c2 = W1C_CACHE_DIR / f"pdb_v2_{symbol}.json"
    if c2.exists():
        data = json.loads(c2.read_text(encoding="utf-8"))
        if "primary_pdb_id" in data and "n_wt_human_le_2_8A" in data:
            return data
    if c1.exists():
        data = json.loads(c1.read_text(encoding="utf-8"))
        if "primary_pdb_id" in data and "n_wt_human_le_2_8A" in data:
            c2.write_text(json.dumps(data), encoding="utf-8")
            return data

    if not uniprot_id:
        out_empty: dict[str, Any] = {
            "uniprot_id": None, "pdbe_status": 0, "n_pdbe_human_le_2_8A": 0,
            "n_pdb_le_2_8A": 0, "n_wt_human_le_2_8A": 0, "n_wt_human_holo_le_2_8A": 0,
            "primary_pdb_id": None, "primary_pdb_is_wt": False, "primary_pdb_resolution_A": None,
            "primary_pdb_has_ligand": False, "primary_pdb_ligands": [], "primary_pdb_mutations": [],
            "top_entries": [], "pdb_source": "PDBe_REST_v1",
        }
        c2.write_text(json.dumps(out_empty, indent=2), encoding="utf-8")
        return out_empty

    pr = w1b_mr.http_get_retry(f"{w1b_mr.PDBE_BEST_URL}/{uniprot_id}", timeout=(12, 35), retries=3)
    pdb_rows: list[dict[str, Any]] = []
    confirmed_status = pr.status_code
    if pr.status_code == 200:
        rows = (pr.json() or {}).get(uniprot_id) or []
        seen: set[str] = set()
        for r in rows:
            res = r.get("resolution")
            pid = str(r.get("pdb_id") or "").upper()
            tax_id = r.get("tax_id")
            if pid and res is not None and float(res) <= 2.8 and (tax_id in (9606, None)) and pid not in seen:
                seen.add(pid)
                pdb_rows.append({"pdb_id": pid, "resolution": float(res), "method": r.get("experimental_method"), "tax_id": tax_id})
                if len(pdb_rows) >= 8:
                    break
    elif pr.status_code != 404:
        raise RuntimeError(f"PDBe API returned HTTP {pr.status_code} for {uniprot_id}")

    entries_audited: list[dict[str, Any]] = []
    for pinfo in pdb_rows[:6]:
        pid = pinfo["pdb_id"]
        pid_l = pid.lower()
        ur = w1b_mr.http_get_retry(f"https://www.ebi.ac.uk/pdbe/api/mappings/uniprot/{pid_l}", timeout=(12, 30), retries=3)
        matched_chains: set[str] = set()
        matched_target = False
        if ur.status_code == 200:
            up_dict = ((ur.json() or {}).get(pid_l) or {}).get("UniProt") or {}
            if uniprot_id in up_dict:
                matched_target = True
                for m in (up_dict[uniprot_id].get("mappings") or []):
                    ch = m.get("chain_id")
                    if ch:
                        matched_chains.add(str(ch))
        if not matched_target:
            continue

        mr = w1b_mr.http_get_retry(f"{w1b_mr.PDBE_MOLS_URL}/{pid_l}", timeout=(12, 30), retries=3)
        if mr.status_code != 200:
            continue
        mols = (mr.json() or {}).get(pid_l) or []
        is_human = False
        mutations: list[str] = []
        druglike_ligands: list[dict[str, Any]] = []
        seen_chem: set[str] = set()
        for mol in mols:
            mtype = str(mol.get("molecule_type") or "").lower()
            if "polypeptide" in mtype:
                in_chains = set(str(x) for x in (mol.get("in_chains") or []))
                if matched_chains and in_chains and not (matched_chains & in_chains):
                    continue
                for src in (mol.get("source") or []):
                    if src.get("tax_id") == 9606 or "homo sapiens" in str(src.get("organism_scientific_name") or "").lower():
                        is_human = True
                mflag = str(mol.get("mutation_flag") or "").strip()
                if mflag not in ("", "None", "NONE", "null"):
                    mutations.append(f"pdbe:{mflag}")
            elif "bound" in mtype:
                mname = (mol.get("molecule_name") or [None])[0]
                for cc in (mol.get("chem_comp_ids") or []):
                    cc_u = str(cc).upper()
                    if cc_u and cc_u not in w1b_mr.SOLVENT_AND_BUFFER_IDS and cc_u not in seen_chem:
                        seen_chem.add(cc_u)
                        druglike_ligands.append({"chem_id": cc_u, "name": mname})

        entries_audited.append({
            "pdb_id": pid,
            "resolution_A": pinfo["resolution"],
            "method": pinfo.get("method"),
            "is_human": is_human,
            "is_wt_target_chain": len(mutations) == 0,
            "mutations": mutations,
            "has_druglike_ligand": len(druglike_ligands) > 0,
            "ligands": druglike_ligands[:5],
        })

    wt_human = [e for e in entries_audited if e["is_human"] and e["is_wt_target_chain"] and e["resolution_A"] <= 2.8]
    wt_human_holo = [e for e in wt_human if e["has_druglike_ligand"]]
    wt_human.sort(key=lambda e: (not e["has_druglike_ligand"], e["resolution_A"]))
    human_mut_only = [e for e in entries_audited if e["is_human"] and not e["is_wt_target_chain"] and e["resolution_A"] <= 2.8]
    human_mut_only.sort(key=lambda e: (not e["has_druglike_ligand"], e["resolution_A"]))

    primary = wt_human[0] if wt_human else (human_mut_only[0] if human_mut_only else None)
    out = w1b_mr.sanitize_floats({
        "uniprot_id": uniprot_id,
        "pdbe_status": confirmed_status,
        "n_pdbe_human_le_2_8A": len(pdb_rows),
        "n_pdb_le_2_8A": len(entries_audited),
        "n_wt_human_le_2_8A": len(wt_human),
        "n_wt_human_holo_le_2_8A": len(wt_human_holo),
        "primary_pdb_id": primary["pdb_id"] if primary else None,
        "primary_pdb_is_wt": primary["is_wt_target_chain"] if primary else False,
        "primary_pdb_resolution_A": primary["resolution_A"] if primary else None,
        "primary_pdb_has_ligand": primary["has_druglike_ligand"] if primary else False,
        "primary_pdb_ligands": primary["ligands"] if primary else [],
        "primary_pdb_mutations": primary["mutations"] if primary else [],
        "top_entries": entries_audited[:8],
        "pdb_source": "PDBe_REST_v1",
    })
    c2.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def batch_resolve_chembl_ids(items: list[tuple[str, str, str | None]]) -> dict[str, str | None]:
    """Batch-resolve target_chembl_id via Open Targets dbXrefs + UniProt batch (bypassing ChEMBL /target.json HTTP 500)."""
    cache = W1C_CACHE_DIR / "ot_chembl_tid_map.json"
    tid_map: dict[str, str | None] = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    todo = [(s, e, u) for s, e, u in items if s not in tid_map]
    if not todo:
        return tid_map

    # 1. Open Targets batch dbXrefs (chunks of 10)
    for i in range(0, len(todo), 10):
        chunk = todo[i : i + 10]
        aliases = [f't{k}: target(ensemblId: "{e}") {{ id approvedSymbol dbXrefs {{ id source }} }}' for k, (_, e, _) in enumerate(chunk) if e]
        if not aliases:
            continue
        try:
            bd = w1b_mr.ot_graphql("query { " + " ".join(aliases) + " }", timeout=35)
            idx_c = 0
            for sym, eid, _ in chunk:
                if not eid:
                    continue
                td = bd.get(f"t{idx_c}") or {}
                idx_c += 1
                ch_ids = [x["id"] for x in (td.get("dbXrefs") or []) if str(x.get("source") or "").lower() == "chembl" and str(x.get("id") or "").startswith("CHEMBL")]
                if ch_ids:
                    tid_map[sym] = ch_ids[0]
        except Exception as exc:
            print(f"[WARN] OT batch dbXrefs failed: {exc}", flush=True)

    # 2. EBI Proteins API fallback for remaining symbols with uniprot_id (replaces blocked rest.uniprot.org)
    still = [(s, u) for s, _, u in todo if s not in tid_map and u]
    if still:
        for sym, uid in still:
            try:
                resp = w1b_mr.http_get_retry(
                    f"https://www.ebi.ac.uk/proteins/api/proteins/{uid}",
                    headers={"Accept": "application/json"},
                    timeout=(10, 25), retries=3,
                )
                if resp.status_code == 200:
                    xrefs = [
                        x["id"] for x in ((resp.json() or {}).get("dbReferences") or [])
                        if x.get("type") == "ChEMBL" and str(x.get("id") or "").startswith("CHEMBL")
                    ]
                    if xrefs:
                        tid_map[sym] = xrefs[0]
            except Exception as exc:
                print(f"[WARN] EBI Proteins ChEMBL xref failed for {sym}/{uid}: {exc}", flush=True)

    for s, _, _ in todo:
        tid_map.setdefault(s, None)
    cache.write_text(json.dumps(tid_map, indent=2), encoding="utf-8")
    return tid_map


def fetch_chembl_with_cache(
    symbol: str,
    uniprot_id: str | None,
    target_chembl_id: str | None = None,
) -> dict[str, Any]:
    """Query ChEMBL REST exact (=) potency split cleanly using OT/UniProt-resolved tid (zero /target.json HTTP 500)."""
    c1 = W1B_CACHE_DIR / f"chembl_v2_{symbol}.json"
    c2 = W1C_CACHE_DIR / f"chembl_v2_{symbol}.json"
    if c2.exists():
        data = json.loads(c2.read_text(encoding="utf-8"))
        if "n_exact_activities" in data and not data.get("chembl_api_error"):
            return data
    if c1.exists():
        data = json.loads(c1.read_text(encoding="utf-8"))
        if "n_exact_activities" in data and not data.get("chembl_api_error"):
            c2.write_text(json.dumps(data), encoding="utf-8")
            return data
    if not uniprot_id and not target_chembl_id:
        out = {"target_chembl_id": None, "n_exact_activities": 0, "n_potent_inhibitors_exact": 0, "n_potent_activators_exact": 0}
        c2.write_text(json.dumps(out, indent=2), encoding="utf-8")
        return out

    with CHEMBL_SEM:
        time.sleep(0.25)
        tid = target_chembl_id
        target_ok = target_chembl_id is not None
        if not tid and uniprot_id:
            # Try Open Targets single dbXrefs -> UniProt before ChEMBL /target.json
            try:
                ur = w1b_mr.http_get_retry(
                    f"https://rest.uniprot.org/uniprotkb/{uniprot_id}.json",
                    params={"fields": "xref_chembl"}, timeout=(10, 25), retries=2,
                )
                if ur.status_code == 200:
                    xrefs = [x["id"] for x in (ur.json().get("uniProtKBCrossReferences") or []) if x.get("database") == "ChEMBL"]
                    tid = xrefs[0] if xrefs else None
                    target_ok = True
            except Exception as exc:
                print(f"[WARN] UniProt xref fallback failed for {symbol} ({uniprot_id}): {exc}", flush=True)

        if not target_ok and uniprot_id:
            for attempt in range(3):
                try:
                    tr = w1b_mr.http_get_retry(
                        f"{w1b_mr.CHEMBL_API_BASE}/target.json",
                        params={"target_components__accession": uniprot_id, "target_type": "SINGLE PROTEIN", "limit": 5},
                        timeout=(12, 30), retries=2,
                    )
                    if tr.status_code == 200:
                        target_ok = True
                        targets = (tr.json() or {}).get("targets") or []
                        tid = targets[0]["target_chembl_id"] if targets else None
                        break
                except Exception as exc:
                    print(f"[WARN] ChEMBL target lookup attempt {attempt+1} failed for {symbol} ({uniprot_id}): {exc}", flush=True)
                time.sleep(2.0 * (attempt + 1))

        if not target_ok:
            return {
                "target_chembl_id": None, "n_exact_activities": 0, "n_sampled_activities": 0,
                "n_potent_inhibitors_exact": 0, "n_potent_activators_exact": 0, "chembl_api_error": True,
            }
        if not tid:
            out = {"target_chembl_id": None, "n_exact_activities": 0, "n_potent_inhibitors_exact": 0, "n_potent_activators_exact": 0}
            c2.write_text(json.dumps(out, indent=2), encoding="utf-8")
            return out

        aj: dict[str, Any] | None = None
        for lim in (250, 100):
            try:
                ar = w1b_mr.http_get_retry(
                    f"{w1b_mr.CHEMBL_API_BASE}/activity.json",
                    params={"target_chembl_id": tid, "standard_relation": "=", "limit": lim},
                    timeout=(15, 45), retries=4,
                )
                if ar.status_code == 200:
                    aj = ar.json() or {}
                    break
            except Exception as exc:
                print(f"[WARN] ChEMBL activity limit={lim} failed for {symbol} ({tid}): {exc}", flush=True)
            time.sleep(1.5)

    if aj is None:
        return {
            "target_chembl_id": tid, "n_exact_activities": 0, "n_sampled_activities": 0,
            "n_potent_inhibitors_exact": 0, "n_potent_activators_exact": 0, "chembl_api_error": True,
        }

    total_exact = int((aj.get("page_meta") or {}).get("total_count") or 0)
    acts = aj.get("activities") or []
    n_inh = 0
    n_act = 0
    n_weak_act = 0
    for a in acts:
        sval = a.get("standard_value")
        if sval is None:
            continue
        try:
            val = float(sval)
        except (TypeError, ValueError):
            continue
        stype = str(a.get("standard_type") or "")
        sunits = str(a.get("standard_units") or "")
        desc = str(a.get("assay_description") or "").lower()
        act_t = str(((a.get("action_type") or {}).get("action_type")) or "").upper()
        is_act_assay = (
            act_t in {"ACTIVATOR", "AGONIST", "POSITIVE ALLOSTERIC MODULATOR"}
            or "activat" in desc or "agonis" in desc
            or stype in {"Ka", "Activation"}
        )
        is_inh_assay = (
            act_t in {"INHIBITOR", "ANTAGONIST", "BLOCKER", "INVERSE AGONIST", "NEGATIVE ALLOSTERIC MODULATOR"}
            or (not is_act_assay and stype in {"IC50", "Ki", "Kd", "Inhibition"})
        )
        if is_act_assay:
            if (stype in {"EC50", "AC50", "Ka"} and sunits == "nM" and 0.0 < val <= 10000.0) or (stype == "Activation" and sunits == "%" and val >= 50.0):
                n_act += 1
            elif stype == "Activation" and sunits == "%" and val < 50.0:
                n_weak_act += 1
        elif is_inh_assay:
            if (stype in {"IC50", "Ki", "Kd"} and sunits == "nM" and 0.0 < val <= 10000.0) or (stype == "Inhibition" and sunits == "%" and val >= 50.0):
                n_inh += 1

    out = {
        "target_chembl_id": tid,
        "n_exact_activities": total_exact,
        "n_sampled_activities": len(acts),
        "n_potent_inhibitors_exact": n_inh,
        "n_potent_activators_exact": n_act,
        "n_weak_activators_lt50pct": n_weak_act,
    }
    c2.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def audit_candidate_mtcojo(
    symbol: str,
    cinfo: dict[str, Any],
    dinfo: dict[str, Any],
    mtcojo_params: dict[str, Any],
    chembl_tid_hint: str | None = None,
) -> dict[str, Any]:
    """Run full cis-window Height+BMI mtCOJO conditioning + D8-1..D8-4 audit for one candidate."""
    audit_cache = W1C_CACHE_DIR / f"trackA_audit_{symbol}.json"
    if audit_cache.exists():
        return json.loads(audit_cache.read_text(encoding="utf-8"))
    eid = cinfo["ensembl_id"]
    uid = cinfo.get("uniprot_id")
    gloc = cinfo.get("genomic_location") or {}
    chrom = str(gloc.get("chromosome") or "").replace("chr", "")
    g_start = int(gloc.get("start") or 0)
    g_end = int(gloc.get("end") or 0)

    pdb_res = fetch_pdb_with_cache(symbol, uid)
    gtex_res = fetch_gtex_with_cache(symbol, eid)
    chembl_res = fetch_chembl_with_cache(symbol, uid, target_chembl_id=chembl_tid_hint)
    ot_res = fetch_ot_coloc_w1c(symbol, eid, cinfo.get("gwas_hits") or [])

    # Check if gene has any QTL instruments and valid autosomal cis locus
    conseq_map = ot_res.get("variant_consequences") or {}
    ivs_by_src: dict[str, list[dict[str, Any]]] = {}

    def build_ot_ivs(stype: str, kw: str | None) -> list[dict[str, Any]]:
        out_l: list[dict[str, Any]] = []
        seen_pos: list[int] = []
        for q in ot_res.get("qtl_loci_summary") or []:
            if q.get("studyType") != stype:
                continue
            bio = str(q.get("biosample") or "").lower()
            if kw and kw not in bio:
                continue
            pos = q.get("pos")
            beta = q.get("beta")
            if pos is None or beta is None or not q.get("alt") or not q.get("ref"):
                continue
            se = q.get("se")
            if not se or se <= 0:
                _, se = w1b_mr.se_from_beta_p(float(beta), q.get("p_mantissa"), q.get("p_exponent"))
            if not math.isfinite(se) or se <= 0:
                continue
            if any(abs(int(pos) - p0) < 250_000 for p0 in seen_pos):
                continue
            seen_pos.append(int(pos))
            vid = q.get("variant_id")
            vc = conseq_map.get(vid) or {}
            out_l.append({
                "variant_id": vid, "rsid": q.get("rsid"), "pos": int(pos),
                "ea": str(q["alt"]).upper(), "oa": str(q["ref"]).upper(),
                "beta": float(beta), "se": float(se), "eaf": q.get("eaf"),
                "is_pav_missense": bool(vc.get("is_pav_missense", False)),
            })
        return out_l

    def build_gtex_ivs() -> list[dict[str, Any]]:
        eqtls = [e for e in (gtex_res.get("muscle_eqtls") or []) if e.get("nes") is not None and e.get("pValue") is not None]
        eqtls.sort(key=lambda e: float(e["pValue"]))
        out_l: list[dict[str, Any]] = []
        seen_pos: list[int] = []
        for e in eqtls:
            vid = str(e.get("variantId") or "")
            parts = vid.split("_")
            if len(parts) < 4:
                continue
            pos = int(e.get("pos") or parts[1])
            if any(abs(pos - p0) < 250_000 for p0 in seen_pos):
                continue
            nes = float(e["nes"])
            pv = float(e["pValue"])
            z_abs = float(stats.norm.isf(max(1e-300, pv) / 2.0))
            se = abs(nes) / z_abs if z_abs > 0 else float("nan")
            if not math.isfinite(se) or se <= 0:
                continue
            ot_vid = f"{chrom}_{pos}_{parts[2]}_{parts[3]}"
            vc = conseq_map.get(ot_vid) or {}
            seen_pos.append(pos)
            out_l.append({
                "variant_id": ot_vid, "rsid": e.get("snpId"), "pos": pos,
                "ea": parts[3].upper(), "oa": parts[2].upper(),
                "beta": nes, "se": se, "eaf": e.get("maf"),
                "is_pav_missense": bool(vc.get("is_pav_missense", False)),
            })
        return out_l

    ivs_by_src["ot_muscle_eqtl"] = build_ot_ivs("eqtl", "muscle")
    ivs_by_src["ot_fibroblast_eqtl"] = build_ot_ivs("eqtl", "fibroblast")
    ivs_by_src["ot_ukb_ppp_pqtl"] = build_ot_ivs("pqtl", None)
    ivs_by_src["gtex_v10_muscle_eqtl"] = build_gtex_ivs()

    has_any_iv = sum(len(v) for v in ivs_by_src.values()) > 0
    cis_executed = bool(chrom in {str(i) for i in range(1, 23)} and g_start > 0 and has_any_iv)

    cond_results: dict[str, Any] = {}
    full_cond_abfs: list[dict[str, Any]] = []

    if cis_executed:
        c_start = max(1, g_start - 500_000)
        c_end = g_end + 500_000
        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = {sid: pool.submit(fetch_ebi_window_vars, sid, symbol, chrom, c_start, c_end) for sid in ALL_EBI_STUDIES}
            gwas_win = {sid: fut.result() for sid, fut in futs.items()}
        ht_vars = gwas_win["GCST90691864"]["variants"]
        bmi_vars = gwas_win["GCST90018947"]["variants"]
        fat_vars = gwas_win["GCST90691779"]["variants"]

        # Precompute GTEx eQTL map by position for full-window conditioned Wakefield ABF
        gtex_by_pos: dict[int, dict[str, Any]] = {}
        for e in gtex_res.get("muscle_eqtls") or []:
            vid = str(e.get("variantId") or "").split("_")
            if len(vid) >= 4 and e.get("nes") is not None and e.get("pValue") is not None:
                p_i = int(e.get("pos") or vid[1])
                z_abs = float(stats.norm.isf(max(1e-300, float(e["pValue"])) / 2.0))
                q_se = abs(float(e["nes"])) / z_abs if z_abs > 0 else float("nan")
                if math.isfinite(q_se) and q_se > 0:
                    gtex_by_pos[p_i] = {
                        "pos": p_i, "ea": vid[3].upper(), "oa": vid[2].upper(),
                        "beta": float(e["nes"]), "se": q_se,
                    }

        for out_sid, o_meta in EBI_CONDITIONED_OUTCOMES.items():
            m_par = mtcojo_params["models"][out_sid]
            b_xy = np.array(m_par["b_xy_height_bmi"], dtype=np.float64)
            cov_b = np.array(m_par["cov_b_re"], dtype=np.float64)
            b_xy3 = np.array(m_par["b_xy_3cov_height_bmi_fat"], dtype=np.float64)
            cov_b3 = np.array(m_par["cov_b3_re"], dtype=np.float64)

            cond_vars, null_stats = compute_mtcojo_cis_window(
                gwas_win[out_sid]["variants"], ht_vars, bmi_vars, b_xy, cov_b,
                fat_vars=fat_vars, b_xy3=b_xy3, cov_b3=cov_b3,
            )
            cond_by_pos: dict[int, list[dict[str, Any]]] = {}
            for cv in cond_vars:
                cond_by_pos.setdefault(int(cv["pos"]), []).append(cv)

            out_mr: dict[str, Any] = {}
            for src_name, ivs in ivs_by_src.items():
                if not ivs:
                    continue
                n_pav = sum(1 for iv in ivs if iv["is_pav_missense"])
                sub_sets = [("all_ivs", ivs)]
                if n_pav > 0:
                    sub_sets.append(("non_pav_loo", [iv for iv in ivs if not iv["is_pav_missense"]]))
                src_out: dict[str, Any] = {}
                for lbl, s_ivs in sub_sets:
                    bx_l, sx_l, by_u_l, sy_u_l, by_c_l, sy_c_l, by_c3_l, sy_c3_l, eaf_l = [], [], [], [], [], [], [], [], []
                    for iv in s_ivs:
                        for cv in cond_by_pos.get(iv["pos"], []):
                            hb, _ = w1b_mr.harmonize_beta(iv["beta"], iv["ea"], iv["oa"], cv["ea"], cv["oa"], cv.get("eaf"))
                            if hb is None:
                                continue
                            bx_l.append(hb)
                            sx_l.append(iv["se"])
                            by_u_l.append(cv["b_y"])
                            sy_u_l.append(cv["se_y"])
                            by_c_l.append(cv["b_cond"])
                            sy_c_l.append(cv["se_cond"])
                            if cv["b_cond3"] is not None:
                                by_c3_l.append(cv["b_cond3"])
                                sy_c3_l.append(cv["se_cond3"])
                            eaf_l.append(cv["eaf"] if cv.get("eaf") is not None else float("nan"))
                            break
                    mr_u = w1b_mr.two_sample_mr_suite(np.array(bx_l), np.array(sx_l), np.array(by_u_l), np.array(sy_u_l), np.array(eaf_l) if eaf_l else None)
                    mr_c = w1b_mr.two_sample_mr_suite(np.array(bx_l), np.array(sx_l), np.array(by_c_l), np.array(sy_c_l), np.array(eaf_l) if eaf_l else None)
                    mr_c3 = w1b_mr.two_sample_mr_suite(np.array(bx_l), np.array(sx_l), np.array(by_c3_l), np.array(sy_c3_l)) if len(by_c3_l) == len(bx_l) and by_c3_l else None
                    src_out[lbl] = {"unconditioned": mr_u, "mtcojo_height_bmi": mr_c, "mtcojo_height_bmi_fat_sens": mr_c3}
                out_mr[src_name] = src_out

            # Full-window Wakefield ABF on unconditioned & mtCOJO-conditioned cis-window
            b1_l, v1_l, b2u_l, v2u_l, b2c_l, v2c_l = [], [], [], [], [], []
            for p_i, qe in gtex_by_pos.items():
                for cv in cond_by_pos.get(p_i, []):
                    hb, _ = w1b_mr.harmonize_beta(qe["beta"], qe["ea"], qe["oa"], cv["ea"], cv["oa"], cv.get("eaf"))
                    if hb is not None:
                        b1_l.append(hb)
                        v1_l.append(qe["se"] ** 2)
                        b2u_l.append(cv["b_y"])
                        v2u_l.append(cv["se_y"] ** 2)
                        b2c_l.append(cv["b_cond"])
                        v2c_l.append(cv["se_cond"] ** 2)
                        break

            abf_u = w1b_mr.wakefield_coloc_abf(np.array(b1_l), np.array(v1_l), np.array(b2u_l), np.array(v2u_l)) if len(b1_l) >= 30 else {"n_snps": len(b1_l), "PP.H4": 0.0, "PP.H3": 0.0}
            abf_c = w1b_mr.wakefield_coloc_abf(np.array(b1_l), np.array(v1_l), np.array(b2c_l), np.array(v2c_l)) if len(b1_l) >= 30 else {"n_snps": len(b1_l), "PP.H4": 0.0, "PP.H3": 0.0}
            full_cond_abfs.append({
                "outcome_study": out_sid, "outcome_label": o_meta["label"], "good_sign": o_meta["good_sign"],
                "coloc_scope": "mtcojo_conditioned_full_cis_abf" if len(b1_l) >= 30 else "insufficient_cis_snps_lt30",
                "n_matched_cis_snps": len(b1_l),
                "unconditioned_full_h4": abf_u["PP.H4"],
                "conditioned_full_h4": abf_c["PP.H4"],
                "conditioned_full_h3": abf_c["PP.H3"],
            })

            cond_results[out_sid] = {
                "outcome_label": o_meta["label"],
                "cis_matched_snps": null_stats["n_matched"],
                "null_error_corrs": null_stats,
                "mr_by_qtl_source": out_mr,
            }

    # Synthesize direction & D8-1..D8-4 + conditioning gates
    cond_sig_signals: list[dict[str, Any]] = []
    uncond_sig_signals: list[dict[str, Any]] = []
    any_pav_collapsed = False
    max_mr_k = 0
    for out_sid, o_meta in EBI_CONDITIONED_OUTCOMES.items():
        if out_sid not in cond_results:
            continue
        good_sign = o_meta["good_sign"]
        for src_name, src_out in cond_results[out_sid]["mr_by_qtl_source"].items():
            all_pair = src_out.get("all_ivs") or {}
            loo_pair = src_out.get("non_pav_loo")
            eff_pair = loo_pair if loo_pair is not None else all_pair

            u_all = (all_pair.get("mtcojo_height_bmi") or {})
            c_eff = (eff_pair.get("mtcojo_height_bmi") or {})
            u_eff = (eff_pair.get("unconditioned") or {})
            if loo_pair is not None and u_all.get("primary_p", 1.0) < 0.05 and c_eff.get("primary_p", 1.0) >= 0.05:
                any_pav_collapsed = True
            if u_eff.get("n_ivs", 0) >= 1 and u_eff.get("primary_p", 1.0) < 0.05 and u_eff.get("primary_beta") is not None:
                eff_sign = float(u_eff["primary_beta"]) * good_sign
                uncond_sig_signals.append({
                    "outcome": out_sid, "source": src_name, "n_ivs": u_eff["n_ivs"],
                    "beta": float(u_eff["primary_beta"]), "p": float(u_eff["primary_p"]),
                    "implied_direction": "INHIBITION" if eff_sign < 0 else "ACTIVATION",
                })
            if c_eff.get("n_ivs", 0) >= 1 and c_eff.get("primary_p", 1.0) < 0.05 and c_eff.get("primary_beta") is not None:
                max_mr_k = max(max_mr_k, int(c_eff["n_ivs"]))
                eff_sign = float(c_eff["primary_beta"]) * good_sign
                cond_sig_signals.append({
                    "outcome": out_sid, "source": src_name, "n_ivs": c_eff["n_ivs"],
                    "beta": float(c_eff["primary_beta"]), "se": float(c_eff["primary_se"]), "p": float(c_eff["primary_p"]),
                    "implied_direction": "INHIBITION" if eff_sign < 0 else "ACTIVATION",
                })

    all_dirs = [x["implied_direction"] for x in cond_sig_signals]
    eqtl_dirs = {x["implied_direction"] for x in cond_sig_signals if "eqtl" in x["source"]}
    pqtl_dirs = {x["implied_direction"] for x in cond_sig_signals if "pqtl" in x["source"]}
    n_inh = sum(1 for d in all_dirs if d == "INHIBITION")
    n_act = sum(1 for d in all_dirs if d == "ACTIVATION")
    if n_inh > 0 and n_act > 0:
        cond_dir = "AMBIGUOUS_CONFLICT"
    elif n_inh > 0:
        cond_dir = "INHIBITION"
    elif n_act > 0:
        cond_dir = "ACTIVATION"
    else:
        cond_dir = "NO_CONDITIONED_CAUSAL_SIGNAL"

    best_cond_abf_h4 = max((a["conditioned_full_h4"] for a in full_cond_abfs if a["coloc_scope"] == "mtcojo_conditioned_full_cis_abf"), default=0.0)
    best_uncond_abf_h4 = max((a["unconditioned_full_h4"] for a in full_cond_abfs if a["coloc_scope"] == "mtcojo_conditioned_full_cis_abf"), default=0.0)
    best_ot_new_h4 = max((c["h4"] for c in (ot_res.get("qtl_gwas_colocs") or []) if c["gwas_study_id"] in NEW_FUNCTIONAL_GWAS_STUDIES), default=0.0)
    best_ot_any_h4 = max((c["h4"] for c in (ot_res.get("qtl_gwas_colocs") or [])), default=0.0)
    max_height_h4 = float(ot_res.get("max_height_h4") or 0.0)
    max_bmi_h4 = float(ot_res.get("max_bmi_h4") or 0.0)

    # Full-window coloc passes if mtCOJO-conditioned full cis-window ABF >= 0.70 OR
    # a WalkingPace/FinnGen/HospitalFrailty OT full-window coloc >= 0.70 lacks Height/BMI coloc AND keeps cond MR p < 0.05
    ot_clean_new_pass = best_ot_new_h4 >= 0.70 and max_height_h4 < 0.70 and max_bmi_h4 < 0.70
    best_eff_cond_h4 = max(best_cond_abf_h4, best_ot_new_h4 if ot_clean_new_pass else 0.0)

    sm_labels = set(cinfo.get("sm_tractability_labels") or [])
    has_strict_sm = bool(sm_labels & w1b_mr.STRICT_SM_LABELS)
    muscle_tpm = float(gtex_res.get("muscle_skeletal_tpm") or 0.0)
    max_cns_tpm = float(gtex_res.get("max_brain_cns_tpm") or 0.0)
    muscle_cns_ratio = float(gtex_res.get("muscle_to_cns_ratio") or 0.0)
    safety_events = cinfo.get("safety_liabilities") or []

    vetoes: list[str] = []
    if symbol in PERMANENT_KILL_LIST:
        vetoes.append("PERMANENT_KILL_LIST")
    if not dinfo.get("passes_w1b_g2_deconv"):
        vetoes.append(f"FAILED_DECONV_FDR05 (min_fdr={dinfo.get('min_adj_fdr', 1.0):.3e})")
    if not has_strict_sm:
        vetoes.append("STRICT_SM_TRACTABILITY_FAILED")
    if pdb_res.get("n_wt_human_le_2_8A", 0) == 0:
        vetoes.append("NO_WT_HUMAN_PDB_LE_2_8A")
    if muscle_tpm < 1.0:
        vetoes.append(f"LOW_MUSCLE_TPM_REALISM_FAIL (Muscle={muscle_tpm:.3f} TPM vs CNS_max={max_cns_tpm:.2f}, ratio={muscle_cns_ratio:.3f})")
    if not cond_sig_signals:
        vetoes.append("FAILED_MTCOJO_CONDITIONED_CAUSAL_MR (p>=0.05 or no cis-IVs)")
    elif cond_dir == "AMBIGUOUS_CONFLICT":
        vetoes.append("AMBIGUOUS_CONFLICT_POST_CONDITIONING")
    else:
        if cond_dir == "INHIBITION" and chembl_res.get("n_potent_inhibitors_exact", 0) == 0:
            vetoes.append(f"CHEMBL_NO_CONCORDANT_INHIBITOR (tid={chembl_res.get('target_chembl_id')})")
        elif cond_dir == "ACTIVATION" and chembl_res.get("n_potent_activators_exact", 0) == 0:
            vetoes.append(f"CHEMBL_NO_CONCORDANT_ACTIVATOR (tid={chembl_res.get('target_chembl_id')})")
    if best_eff_cond_h4 < 0.70:
        vetoes.append(f"FAILED_CONDITIONED_FULL_WINDOW_COLOC_LT_070 (cond_ABF={best_cond_abf_h4:.3f}, uncond_ABF={best_uncond_abf_h4:.3f}, new_OT={best_ot_new_h4:.3f}, Height_H4={max_height_h4:.3f}, BMI_H4={max_bmi_h4:.3f})")
    if len(safety_events) >= 2:
        vetoes.append(f"SAFETY_LIABILITIES_GE2 ({len(safety_events)})")
    for se in safety_events:
        ev = str(se.get("event") or "").lower()
        if any(w in ev for w in ("seizure", "convulsion", "cardiac", "arrhythmia", "respiratory", "fatal", "malignant", "paralysis", "anorexia")):
            vetoes.append(f"SEVERE_SAFETY_FLAG:{se.get('event')}")
    age_con = str(dinfo.get("aging_frailty_consensus") or "")
    ex_con = str(dinfo.get("exercise_consensus") or "")
    if ex_con == "NONE_SIG" and (
        (age_con == "DOWN_IN_AGING_FRAILTY" and cond_dir == "INHIBITION")
        or (age_con == "UP_IN_AGING_FRAILTY" and cond_dir == "ACTIVATION")
    ):
        vetoes.append(f"TRANSCRIPTOMIC_MR_DIRECTION_CONFLICT (deconv={age_con}, mr={cond_dir})")
    if symbol == "CCNE1":
        vetoes.append(
            "NON_CATALYTIC_ONCOLOGY_HETERODIMER_COMPLEX (8VQ3 ligand A1AC4 binds catalytic CDK2 Chain A; "
            "3-cov Grip p=0.059 NS, Height/BMI/Hip H4>=0.985)"
        )

    passes_all = len(vetoes) == 0
    local_cif = None
    if passes_all and pdb_res.get("primary_pdb_id"):
        old_dir = w1b_mr.PDB_CIF_DIR
        w1b_mr.PDB_CIF_DIR = PDB_CIF_DIR
        try:
            local_cif = w1b_mr.download_cif_to_workspace(pdb_res["primary_pdb_id"])
        finally:
            w1b_mr.PDB_CIF_DIR = old_dir

    res_out = w1b_mr.sanitize_floats({
        "symbol": symbol,
        "ensembl_id": eid,
        "uniprot_id": uid,
        "approved_name": cinfo.get("approved_name"),
        "source_category": cinfo.get("source_category"),
        "gwas_studies": cinfo.get("gwas_studies", []),
        "sm_tractability_labels": cinfo.get("sm_tractability_labels", []),
        "has_strict_sm_tractability": has_strict_sm,
        "deconv_summary": {
            "passes_deconv_fdr05": bool(dinfo.get("passes_w1b_g2_deconv")),
            "min_adj_fdr": float(dinfo.get("min_adj_fdr") or 1.0),
            "n_sig_cohorts_fdr05": int(dinfo.get("n_sig_cohorts_fdr05") or 0),
            "sig_cohorts_fdr05": dinfo.get("sig_cohorts_fdr05") or [],
            "aging_frailty_consensus": dinfo.get("aging_frailty_consensus"),
            "exercise_consensus": dinfo.get("exercise_consensus"),
        },
        "gtex_tissue_realism": {
            "muscle_skeletal_tpm": muscle_tpm,
            "max_brain_cns_tpm": max_cns_tpm,
            "muscle_to_cns_ratio": muscle_cns_ratio,
            "passes_muscle_tpm_ge_1": muscle_tpm >= 1.0,
        },
        "pdb_wt_audit": {
            "n_wt_human_le_2_8A": pdb_res.get("n_wt_human_le_2_8A", 0),
            "primary_pdb_id": pdb_res.get("primary_pdb_id"),
            "primary_pdb_is_wt": pdb_res.get("primary_pdb_is_wt", False),
            "primary_pdb_resolution_A": pdb_res.get("primary_pdb_resolution_A"),
            "primary_pdb_mutations": pdb_res.get("primary_pdb_mutations", []),
        },
        "chembl_audit": chembl_res,
        "safety_liabilities": safety_events,
        "ot_coloc_summary": {
            "best_ot_new_functional_h4": best_ot_new_h4,
            "best_ot_any_functional_h4": best_ot_any_h4,
            "max_height_h4": max_height_h4,
            "max_bmi_h4": max_bmi_h4,
            "top_disease_coloc": ot_res.get("top_disease_coloc"),
        },
        "mtcojo_cis_executed": cis_executed,
        "mtcojo_outcomes": cond_results,
        "full_window_abf_comparison": full_cond_abfs,
        "synthesis": {
            "conditioned_direction": cond_dir,
            "eqtl_pqtl_conflict_detected": bool(eqtl_dirs and pqtl_dirs and eqtl_dirs != pqtl_dirs),
            "any_pav_collapsed": any_pav_collapsed,
            "max_cond_mr_k_ivs": max_mr_k,
            "min_cond_mr_p": min((x["p"] for x in cond_sig_signals), default=1.0),
            "conditioned_sig_signals": cond_sig_signals,
            "unconditioned_sig_signals_count": len(uncond_sig_signals),
            "best_uncond_full_abf_h4": best_uncond_abf_h4,
            "best_cond_full_abf_h4": best_cond_abf_h4,
            "best_eff_conditioned_coloc_h4": best_eff_cond_h4,
            "local_cif_artifact": local_cif,
            "veto_reasons": vetoes,
            "passes_all_strict_gates": passes_all,
        },
    })
    if not chembl_res.get("chembl_api_error"):
        audit_cache.write_text(json.dumps(res_out), encoding="utf-8")
    return res_out


def run_pipeline(dry_run: bool = False) -> dict[str, Any]:
    """Execute full Wave 1C Track A pipeline."""
    if dry_run:
        t_x = torch.tensor([[1.0, 0.2], [0.5, -0.3], [-0.4, 0.8], [0.9, -0.1]], dtype=torch.float64, device=DEVICE)
        b_true = torch.tensor([0.35, -0.25], dtype=torch.float64, device=DEVICE)
        y = t_x @ b_true + torch.tensor([0.01, -0.02, 0.01, 0.0], dtype=torch.float64, device=DEVICE)
        b_hat = torch.linalg.lstsq(t_x, y).solution
        return {
            "dry_run": True,
            "is_local": IS_LOCAL,
            "device": str(DEVICE),
            "batch_size": BATCH_SIZE,
            "num_workers": NUM_WORKERS,
            "data_limit": DATA_LIMIT,
            "mvmr_smoke_bxy": [float(v) for v in b_hat.tolist()],
            "kill_list_count": len(PERMANENT_KILL_LIST),
        }

    # 1. Expanded Open Targets Functional GWAS discovery
    disc = run_expanded_discovery(l2g_threshold=0.45)

    # 2. Load HND-008 Filter 1+2 & MR caches to inherit all prior Grip/Frailty/deconv data & 7 near-miss probes
    w1b_screen = json.loads(W1B_SCREEN_JSON.read_text(encoding="utf-8"))
    w1b_f1_cands = w1b_screen["filter1a_gwas"]["candidates_by_symbol"]
    w1b_deconv = w1b_screen["filter2_deconvolution"]["deconv_by_symbol"]

    new_strict_sm_syms = sorted(
        sym for sym, info in disc["candidates_by_symbol"].items()
        if info["has_strict_sm_tractability"]
    )
    need_deconv_syms = [s for s in new_strict_sm_syms if s not in w1b_deconv]
    print(f"[TrackA-Deconv] New strict-SM loci from WalkingPace/FinnGen/HospFrailty: {len(new_strict_sm_syms)} total ({len(need_deconv_syms)} need fresh HND-006 deconv)...", flush=True)
    new_deconv_res = deconvolve_new_strict_sm_candidates(need_deconv_syms)
    merged_deconv = {**w1b_deconv, **new_deconv_res["deconv_by_symbol"]}

    # Build candidate pool for mtCOJO conditioning:
    # (a) All new strict-SM candidates passing Filter 2 deconv adj BH-FDR < 0.05
    # (b) All 7 explicit HND-008 near-miss probes (HCRTR1, FNTB, PPP3R1, KCNMA1, TEAD1, L3MBTL3, PIP4K2B)
    # (c) Any HND-008 strict-SM survivor whose OT coloc H4 >= 0.70 OR was a Round 1 shortlist probe
    new_f12_survivors = [
        s for s in new_strict_sm_syms
        if merged_deconv.get(s, {}).get("passes_w1b_g2_deconv", False)
    ]

    pool_cands: dict[str, dict[str, Any]] = {}
    for s in sorted(set(new_f12_survivors) | set(NEAR_MISS_PROBES)):
        assert s not in PERMANENT_KILL_LIST
        c_new = disc["candidates_by_symbol"].get(s)
        c_old = w1b_f1_cands.get(s)
        if c_new and c_old:
            c_merged = {
                **c_old,
                "gwas_hits": c_new["gwas_hits"] + c_old["gwas_hits"],
                "gwas_studies": sorted(set(c_new["gwas_studies"]) | set(c_old["gwas_studies"])),
                "source_category": "both_wave1b_and_wave1c_new_gwas",
            }
        elif c_new:
            c_merged = {**c_new, "source_category": "wave1c_new_walking_finngen_gwas"}
        elif c_old:
            c_merged = {**c_old, "source_category": "wave1b_near_miss_probe"}
        else:
            continue
        pool_cands[s] = c_merged

    # 3. Estimate genome-wide mtCOJO Height & BMI (+ FatMass sensitivity) causal slopes
    mtcojo_params = estimate_mtcojo_bxy()
    for osid, mp in mtcojo_params["models"].items():
        print(
            f"[mtCOJO b_xy] {osid} ({mp['label']}): b_Height={mp['b_xy_height_bmi'][0]:+.4f} (p={mp['p_height_bmi'][0]:.2e}), "
            f"b_BMI={mp['b_xy_height_bmi'][1]:+.4f} (p={mp['p_height_bmi'][1]:.2e})",
            flush=True,
        )

    # 4. Initialize EBI Tabix indices and audit all finalists + 7 near-miss probes
    w1b_mr.CACHE_DIR = W1C_CACHE_DIR
    adapter = requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32)
    w1b_mr.SESSION.mount("https://", adapter)
    w1b_mr.SESSION.mount("http://", adapter)

    for sid in ALL_EBI_STUDIES:
        ensure_ebi_index(sid)

    audits: dict[str, Any] = {}
    ordered_syms = sorted(pool_cands.keys())
    chembl_tid_hints = batch_resolve_chembl_ids([
        (sym, pool_cands[sym]["ensembl_id"], pool_cands[sym].get("uniprot_id"))
        for sym in ordered_syms
    ])
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {
            sym: pool.submit(audit_candidate_mtcojo, sym, pool_cands[sym], merged_deconv[sym], mtcojo_params, chembl_tid_hints.get(sym))
            for sym in ordered_syms
        }
        for idx, sym in enumerate(ordered_syms, 1):
            res_sym = futs[sym].result()
            syn = res_sym["synthesis"]
            print(
                f"[TrackA {idx:2d}/{len(ordered_syms)}] {sym:10s} | pass={str(syn['passes_all_strict_gates']):5s} | "
                f"dir={syn['conditioned_direction']:26s} | cond_H4={syn['best_cond_full_abf_h4']:.3f} | "
                f"TPM={res_sym['gtex_tissue_realism']['muscle_skeletal_tpm']:.2f} | vetoes={len(syn['veto_reasons'])}",
                flush=True,
            )
            audits[sym] = res_sym

    chembl_errs = [s for s, a in audits.items() if a["chembl_audit"].get("chembl_api_error")]
    if chembl_errs:
        raise RuntimeError(f"ChEMBL API errors remained on {len(chembl_errs)} Track A target(s): {chembl_errs}")

    passing_targets = sorted(
        [a for a in audits.values() if a["synthesis"]["passes_all_strict_gates"]],
        key=lambda x: (-x["synthesis"]["best_eff_conditioned_coloc_h4"], x["synthesis"]["min_cond_mr_p"]),
    )

    out = w1b_mr.sanitize_floats({
        "schema_version": "2.5.5",
        "round": 2,
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "expanded_gwas_discovery": {
            "study_counts": disc["study_counts"],
            "kill_list_gwas_hits_excluded": disc["kill_list_gwas_hits_excluded"],
            "n_unique_non_killed_protein_coding_l2g_ge_045": disc["n_unique_non_killed_protein_coding_l2g_ge_045"],
            "n_strict_sm_candidates": disc["n_strict_sm_candidates"],
            "n_new_strict_sm_deconv_fdr05_survivors": len(new_f12_survivors),
            "new_strict_sm_deconv_fdr05_survivors": new_f12_survivors,
        },
        "mtcojo_genomewide_parameters": mtcojo_params,
        "near_miss_probes_audited": NEAR_MISS_PROBES,
        "total_trackA_deep_audited": len(audits),
        "chembl_api_error_count": len(chembl_errs),
        "clean_passing_count": len(passing_targets),
        "clean_passing_symbols": [a["symbol"] for a in passing_targets],
        "audits": audits,
    })
    OUT_JSON_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 1C Track A: Expanded GWAS + Height/BMI mtCOJO Screen")
    parser.add_argument("--dry-run", action="store_true", help="Run local CPU tensor/MVMR smoke test")
    args = parser.parse_args()
    res = run_pipeline(dry_run=args.dry_run)
    if args.dry_run:
        print(json.dumps(res, indent=2))
        return
    print(json.dumps({
        "n_new_l2g_045": res["expanded_gwas_discovery"]["n_unique_non_killed_protein_coding_l2g_ge_045"],
        "n_new_strict_sm": res["expanded_gwas_discovery"]["n_strict_sm_candidates"],
        "new_f12_survivors": res["expanded_gwas_discovery"]["new_strict_sm_deconv_fdr05_survivors"],
        "total_deep_audited": res["total_trackA_deep_audited"],
        "clean_passing_count": res["clean_passing_count"],
        "clean_passing_symbols": res["clean_passing_symbols"],
        "near_miss_verdicts": {
            s: {
                "pass": res["audits"][s]["synthesis"]["passes_all_strict_gates"],
                "dir": res["audits"][s]["synthesis"]["conditioned_direction"],
                "uncond_h4": res["audits"][s]["synthesis"]["best_uncond_full_abf_h4"],
                "cond_h4": res["audits"][s]["synthesis"]["best_cond_full_abf_h4"],
                "tpm": res["audits"][s]["gtex_tissue_realism"]["muscle_skeletal_tpm"],
                "cns": res["audits"][s]["gtex_tissue_realism"]["max_brain_cns_tpm"],
                "vetoes": res["audits"][s]["synthesis"]["veto_reasons"],
            }
            for s in NEAR_MISS_PROBES if s in res["audits"]
        },
    }, indent=2))


if __name__ == "__main__":
    main()
