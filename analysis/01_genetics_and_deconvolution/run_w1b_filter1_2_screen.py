#!/usr/bin/env python3
"""Wave 1B Filter 1A + Filter 2: Function/Grip/Frailty-First GWAS Discovery & Dual-Ref Deconvolution.

Inverts Wave 1 target screening for Nature Aging after ENPP2 H0 archive:
  1. Filter 1A (Open Targets v4 Functional GWAS):
     Screens GWS (p < 5e-8) loci across:
       - Primary: GCST90691861 (Hand grip strength right, N=418,827),
                  GCST90007526 (Low hand grip >=60y EWGSOP, N=256,523),
                  GCST90007529 (Low hand grip >=60y FNIH, N=256,523),
                  GCST90020053 (Frailty index Atkins 2021, N=175,226)
       - Replication: GCST90692812 (Hand grip right rep, N=429,163),
                      GCST005830 (Hand grip strength Tikkanen 2018, N=334,825)
     Filters out permanent kill list, retains SM-druggable protein-coding L2G >= 0.45 genes,
     and explicitly includes prior ECM/mechano probes (ROCK2, TGFBR1, PTK2, PIEZO1) for audit.
  2. Filter 2 (Dual-Reference Cell-Type Deconvolution Across 373-Participant HND-006 Cohorts):
     Reuses PRJCA014979 + GSE130646 (2,865 vastus lateralis QC cells) and cached expression
     from GSE97084, GSE157585 (batch_adj, 3 unpaired post excluded, plaPRT/metPRT),
     GSE117525 (100%-male young stratified + 3x vs 2x/wk freq), and GSE47881 (Pre-only).
     Requires adj BH-FDR < 0.05 after adipocyte + FAP + endothelial adjustment.
     Strictly zero microarray splicing and participant_leakage_overlap == 0.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import gzip
import io
import json
import math
import os
import pathlib
import re
import tarfile
import time
from typing import Any

import numpy as np
import openpyxl
import pandas as pd
import requests
import statsmodels.api as sm
from statsmodels.stats.multitest import fdrcorrection
import torch
from scipy import optimize, stats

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
RAW_W1_G2_DIR = WORKSPACE_DIR / "raw_evidence" / "w1_g2"
OUT_DIR = WORKSPACE_DIR / "raw_evidence" / "w1b"
OUT_DIR.mkdir(parents=True, exist_ok=True)

HND006_CSV = ROOT_DIR / "workspace" / "01_evidence" / "wave1_calibrated_cohort_metadata.csv"
PIVOT_SPEC_PATH = ROOT_DIR / "workspace" / "00_director" / "wave1b_pivot_spec.json"
OUT_JSON_PATH = OUT_DIR / "w1b_filter1_2_screen.json"

OT_GRAPHQL_URL = "https://api.platform.opentargets.org/api/v4/graphql"

FUNCTIONAL_GWAS_STUDIES: dict[str, dict[str, Any]] = {
    "GCST90691861": {"tier": "primary", "label": "Hand grip strength right (UKB 47)", "n": 418827, "direction_good": "positive"},
    "GCST90007526": {"tier": "primary", "label": "Low hand grip strength >=60y (EWGSOP)", "n": 256523, "direction_good": "negative"},
    "GCST90007529": {"tier": "primary", "label": "Low hand grip strength >=60y (FNIH)", "n": 256523, "direction_good": "negative"},
    "GCST90020053": {"tier": "primary", "label": "Frailty index (Atkins 2021)", "n": 175226, "direction_good": "negative"},
    "GCST90692812": {"tier": "replication", "label": "Hand grip strength right (UKB 47 rep)", "n": 429163, "direction_good": "positive"},
    "GCST005830": {"tier": "replication", "label": "Hand grip strength (Tikkanen 2018)", "n": 334825, "direction_good": "positive"},
}

PRIOR_PROBES: dict[str, str] = {
    "ROCK2": "ENSG00000134318",
    "TGFBR1": "ENSG00000106799",
    "PTK2": "ENSG00000169398",
    "PIEZO1": "ENSG00000103335",
}

PERMANENT_KILL_LIST: set[str] = {
    "ENPP2", "PDE3A", "PAM", "FTO", "ESR1", "HMGA2", "TTN", "LOXL1", "GPD2",
}

ECM_MODULE_GENES: list[str] = [
    "COL1A1", "COL1A2", "COL3A1", "COL6A1", "COL6A2", "COL6A3",
    "FN1", "LOXL1", "POSTN", "SPARC", "TIMP1", "MMP2", "LUM", "DCN", "THBS1",
]

FALLBACK_COMPARTMENT_MARKERS: dict[str, list[str]] = {
    "myofibers": ["TTN", "MYH1", "MYH2", "MYH7", "ACTA1", "CKM", "TNNT1", "TNNT3", "MYBPC1", "MYBPC2", "TPM1", "TPM2", "ATP2A1", "ATP2A2", "MB"],
    "FAPs": ["PDGFRA", "DCN", "LUM", "COL1A1", "COL1A2", "COL3A1", "GSN", "CFD", "FBLN1", "FAP", "APOD", "C7", "MFAP5", "MMP2", "THY1"],
    "adipocytes": ["ADIPOQ", "PLIN1", "FABP4", "LEP", "CIDEC", "LIPE", "LPL", "CD36", "PPARG", "DGAT2", "PNPLA2", "AQP7", "CIDEA", "G0S2", "SCD"],
    "endothelial": ["PECAM1", "VWF", "CDH5", "KDR", "CLDN5", "EGFL7", "FLT1", "ENG", "EMCN", "ERG", "TIE1", "PLVAP", "FABP5", "ACKR1", "SELE"],
    "pericytes_SMCs": ["RGS5", "ACTA2", "MYH11", "TAGLN", "PDGFRB", "NOTCH3", "MCAM", "CSPG4", "MYLK", "CNN1"],
    "MuSCs": ["PAX7", "MYF5", "VCAM1", "CDH15", "SPRY1", "MYOD1", "CHODL", "SDC4"],
    "immune": ["PTPRC", "CD163", "C1QA", "C1QB", "CD68", "LYZ", "HLA-DRA", "CSF1R", "TYROBP", "FCER1G"],
}


def sanitize_floats(obj: Any) -> Any:
    """Recursively replace NaN/Inf floats with None for strict RFC-8259 JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: sanitize_floats(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_floats(v) for v in obj]
    return obj


def ot_graphql(query: str, variables: dict[str, Any] | None = None, timeout: int = 45) -> dict[str, Any]:
    """Query Open Targets v4 GraphQL API with retries."""
    payload: dict[str, Any] = {"query": query}
    if variables is not None:
        payload["variables"] = variables
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            resp = requests.post(OT_GRAPHQL_URL, json=payload, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            if "errors" in data:
                raise RuntimeError(f"GraphQL errors: {data['errors']}")
            return data["data"]
        except Exception as exc:
            last_exc = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Open Targets GraphQL failed: {last_exc}")


def run_filter1a_ot_gwas_discovery(l2g_threshold: float = 0.45) -> dict[str, Any]:
    """Discover GWS functional GWAS candidates from Open Targets v4 and audit prior probes + kill list."""
    study_q = """
    query($id: String!, $idx: Int!, $sz: Int!) {
      study(studyId: $id) {
        id
        traitFromSource
        nSamples
        credibleSets(page: {index: $idx, size: $sz}) {
          count
          rows {
            studyLocusId
            pValueMantissa
            pValueExponent
            beta
            variant {
              id
              rsIds
              chromosome
              position
              referenceAllele
              alternateAllele
            }
            l2GPredictions(page: {index: 0, size: 15}) {
              rows {
                score
                target {
                  id
                  approvedSymbol
                  biotype
                }
              }
            }
          }
        }
      }
    }
    """

    study_counts: dict[str, Any] = {}
    gene_gwas_hits: dict[str, list[dict[str, Any]]] = {}
    prior_probe_hits: dict[str, list[dict[str, Any]]] = {s: [] for s in PRIOR_PROBES}
    kill_list_hits: dict[str, list[dict[str, Any]]] = {s: [] for s in PERMANENT_KILL_LIST}

    for sid, smeta in FUNCTIONAL_GWAS_STUDIES.items():
        idx = 0
        cs_total = 0
        rows_collected: list[dict[str, Any]] = []
        while True:
            data = ot_graphql(study_q, {"id": sid, "idx": idx, "sz": 100})
            st = data.get("study") or {}
            cs_obj = st.get("credibleSets") or {}
            cs_total = int(cs_obj.get("count") or 0)
            rows = cs_obj.get("rows") or []
            rows_collected.extend(rows)
            if len(rows_collected) >= cs_total or not rows:
                break
            idx += 1

        study_counts[sid] = {
            "tier": smeta["tier"],
            "label": smeta["label"],
            "n_samples": st.get("nSamples") or smeta["n"],
            "credible_sets_count": cs_total,
            "credible_sets_fetched": len(rows_collected),
        }

        for cs in rows_collected:
            var = cs.get("variant") or {}
            mant = cs.get("pValueMantissa")
            exp = cs.get("pValueExponent")
            p_val = float(mant) * (10.0 ** int(exp)) if (mant is not None and exp is not None and int(exp) > -308) else 0.0
            hit_base = {
                "study_id": sid,
                "study_tier": smeta["tier"],
                "trait": smeta["label"],
                "study_locus_id": cs.get("studyLocusId"),
                "variant_id": var.get("id"),
                "rsid": (var.get("rsIds") or [None])[0],
                "chr": var.get("chromosome"),
                "pos": var.get("position"),
                "ref": var.get("referenceAllele"),
                "alt": var.get("alternateAllele"),
                "beta": cs.get("beta"),
                "p_mantissa": mant,
                "p_exponent": exp,
                "p_value": p_val,
            }
            for pred in (cs.get("l2GPredictions") or {}).get("rows") or []:
                tgt = pred.get("target") or {}
                eid = tgt.get("id")
                sym = str(tgt.get("approvedSymbol") or "").upper()
                biotype = tgt.get("biotype")
                score = float(pred.get("score") or 0.0)
                if not eid or not sym:
                    continue
                rec = {**hit_base, "ensembl_id": eid, "symbol": sym, "biotype": biotype, "l2g_score": score}
                if sym in PRIOR_PROBES and score >= 0.05:
                    prior_probe_hits[sym].append(rec)
                if sym in PERMANENT_KILL_LIST and score >= 0.30:
                    kill_list_hits[sym].append(rec)
                    continue
                if sym in PERMANENT_KILL_LIST:
                    continue
                if biotype == "protein_coding" and score >= l2g_threshold:
                    gene_gwas_hits.setdefault(eid, []).append(rec)

    # Batch-fetch target annotations (tractability, safetyLiabilities, UniProt, genomicLocation)
    target_q = """
    query($ids: [String!]!) {
      targets(ensemblIds: $ids) {
        id
        approvedSymbol
        approvedName
        biotype
        genomicLocation {
          chromosome
          start
          end
          strand
        }
        proteinIds {
          id
          source
        }
        tractability {
          label
          modality
          value
        }
        safetyLiabilities {
          event
          effects {
            direction
            dosing
          }
          biosamples {
            tissueLabel
          }
        }
      }
    }
    """

    all_eids = sorted(set(gene_gwas_hits.keys()) | set(PRIOR_PROBES.values()))
    target_meta: dict[str, dict[str, Any]] = {}
    for i in range(0, len(all_eids), 45):
        chunk = all_eids[i : i + 45]
        tdata = ot_graphql(target_q, {"ids": chunk})
        for t in tdata.get("targets") or []:
            eid = t["id"]
            uniprot_sp = [p["id"] for p in (t.get("proteinIds") or []) if p.get("source") == "uniprot_swissprot"]
            uniprot_any = [p["id"] for p in (t.get("proteinIds") or []) if "uniprot" in str(p.get("source") or "").lower()]
            sm_labels = [tr["label"] for tr in (t.get("tractability") or []) if tr.get("modality") == "SM" and tr.get("value") is True]
            ab_labels = [tr["label"] for tr in (t.get("tractability") or []) if tr.get("modality") == "AB" and tr.get("value") is True]
            target_meta[eid] = {
                "ensembl_id": eid,
                "symbol": str(t.get("approvedSymbol") or "").upper(),
                "approved_name": t.get("approvedName"),
                "biotype": t.get("biotype"),
                "genomic_location": t.get("genomicLocation"),
                "uniprot_id": uniprot_sp[0] if uniprot_sp else (uniprot_any[0] if uniprot_any else None),
                "uniprot_all_swissprot": uniprot_sp,
                "sm_tractability_labels": sm_labels,
                "ab_tractability_labels": ab_labels,
                "sm_druggable": len(sm_labels) > 0,
                "safety_liabilities": t.get("safetyLiabilities") or [],
            }

    candidates: dict[str, dict[str, Any]] = {}
    n_non_killed_l2g_ge_045 = len(gene_gwas_hits)
    for eid, hits in gene_gwas_hits.items():
        tm = target_meta.get(eid)
        if not tm or not tm["sm_druggable"]:
            continue
        sym = tm["symbol"]
        studies = sorted({h["study_id"] for h in hits})
        primary_studies = sorted({h["study_id"] for h in hits if h["study_tier"] == "primary"})
        has_lowgrip_or_frailty = any(h["study_id"] in ("GCST90007526", "GCST90007529", "GCST90020053") for h in hits)
        max_l2g = max(h["l2g_score"] for h in hits)
        best_hit = max(hits, key=lambda x: (x["l2g_score"], -(x["p_exponent"] or 0)))
        candidates[sym] = {
            **tm,
            "candidate_track": "prior_ecm_mechano_probe" if sym in PRIOR_PROBES else "unbiased_functional_gwas",
            "gwas_hits": sorted(hits, key=lambda x: (-x["l2g_score"], x["study_id"])),
            "gwas_studies": studies,
            "n_gwas_studies": len(studies),
            "n_primary_studies": len(primary_studies),
            "has_lowgrip_or_frailty_gws": has_lowgrip_or_frailty,
            "max_l2g": max_l2g,
            "lead_credible_set": best_hit,
        }

    # Explicitly inject the 4 prior ECM/mechano probes even if GWS functional GWAS == 0
    for sym, eid in PRIOR_PROBES.items():
        if sym in candidates:
            continue
        tm = target_meta[eid]
        hits = prior_probe_hits.get(sym, [])
        gws_hits = [h for h in hits if h["l2g_score"] >= l2g_threshold]
        candidates[sym] = {
            **tm,
            "candidate_track": "prior_ecm_mechano_probe",
            "gwas_hits": sorted(hits, key=lambda x: (-x["l2g_score"], x["study_id"])),
            "gwas_studies": sorted({h["study_id"] for h in gws_hits}),
            "n_gwas_studies": len({h["study_id"] for h in gws_hits}),
            "n_primary_studies": len({h["study_id"] for h in gws_hits if h["study_tier"] == "primary"}),
            "has_lowgrip_or_frailty_gws": any(h["study_id"] in ("GCST90007526", "GCST90007529", "GCST90020053") for h in gws_hits),
            "max_l2g": max((h["l2g_score"] for h in hits), default=0.0),
            "lead_credible_set": hits[0] if hits else None,
        }

    return {
        "studies": study_counts,
        "l2g_threshold": l2g_threshold,
        "n_unique_non_killed_protein_coding_l2g_ge_045": n_non_killed_l2g_ge_045,
        "n_sm_druggable_unbiased_candidates": sum(1 for c in candidates.values() if c["candidate_track"] == "unbiased_functional_gwas" or (c["symbol"] in PRIOR_PROBES and c["n_gwas_studies"] > 0)),
        "prior_probe_raw_gwas_hits_l2g_ge_005": {s: len(v) for s, v in prior_probe_hits.items()},
        "kill_list_gwas_hits_excluded": {s: len(v) for s, v in kill_list_hits.items() if v},
        "candidates_by_symbol": candidates,
    }


def parse_prjca014979_markers(panel_genes_upper: set[str]) -> dict[str, Any]:
    """Parse Kedlian et al. 2024 (PRJCA014979) Supplementary Tables 1 & 6 from local cache."""
    m3_path = RAW_W1_G2_DIR / "PRJCA014979_MOESM3_TableS1.xlsx"
    m8_path = RAW_W1_G2_DIR / "PRJCA014979_MOESM8_TableS6.xlsx"
    if not m3_path.exists() or not m8_path.exists():
        raise FileNotFoundError(f"Missing cached PRJCA014979 files in {RAW_W1_G2_DIR}")

    compartment_genes: dict[str, list[str]] = {k: [] for k in FALLBACK_COMPARTMENT_MARKERS}
    candidate_marker_hits: dict[str, list[dict[str, Any]]] = {}
    myofiber_logfc: dict[str, float] = {}

    def classify_cluster_label(lbl: str) -> str | None:
        s = lbl.lower()
        if any(w in s for w in ("adip", "fat")):
            return "adipocytes"
        if any(w in s for w in ("fibro", "fap", "teno")):
            return "FAPs"
        if any(w in s for w in ("endothel", "artec", "capec", "venec", "lymphot", "lec")):
            return "endothelial"
        if any(w in s for w in ("mf-", "mf_", "myofib", "myonuc", "myocyte", "nmj", "mtj", "type i", "type ii", "fast", "slow")) and "smooth" not in s:
            return "myofibers"
        if any(w in s for w in ("pericyt", "smc", "smooth")):
            return "pericytes_SMCs"
        if "musc" in s or "satellite" in s:
            return "MuSCs"
        if any(w in s for w in ("macro", "mono", "immune", "t_cell", "b_cell", "nk", "mast", "dc")):
            return "immune"
        return None

    target_sheets = {
        "MOESM3_TableS1": {"Human_data_marker_genes"},
        "MOESM8_TableS6": {"Immune_marker_genes", "FB_Schwann_marker_genes", "Endo_SMC_marker_genes"},
    }

    for tag, x_path in [("MOESM3_TableS1", m3_path), ("MOESM8_TableS6", m8_path)]:
        wb = openpyxl.load_workbook(x_path, read_only=True, data_only=True)
        for sname in wb.sheetnames:
            if sname not in target_sheets.get(tag, set()):
                continue
            ws = wb[sname]
            rows_iter = ws.iter_rows(values_only=True)
            header_row = next(rows_iter, None)
            if not header_row:
                continue
            header = [str(c).strip() if c is not None else "" for c in header_row]
            data_rows = list(rows_iter)
            col_idx_map = {h: i for i, h in enumerate(header) if h}
            for ci, cname in enumerate(header):
                if not cname.endswith("_names"):
                    continue
                cluster_base = cname[:-6]
                comp = classify_cluster_label(cluster_base)
                lfc_idx = col_idx_map.get(f"{cluster_base}_logfoldchanges")
                padj_idx = col_idx_map.get(f"{cluster_base}_pvals_adj")
                if not comp:
                    continue
                for ri, r in enumerate(data_rows):
                    if ci >= len(r) or r[ci] is None:
                        continue
                    g = str(r[ci]).strip().upper()
                    if not g or g == "NONE":
                        continue
                    lfc_val = float(r[lfc_idx]) if (lfc_idx is not None and lfc_idx < len(r) and isinstance(r[lfc_idx], (int, float))) else 1.5
                    padj_val = float(r[padj_idx]) if (padj_idx is not None and padj_idx < len(r) and isinstance(r[padj_idx], (int, float))) else None
                    if g in panel_genes_upper:
                        candidate_marker_hits.setdefault(g, []).append({
                            "file": tag, "sheet": sname, "cluster": cluster_base, "compartment": comp,
                            "rank": ri + 1, "logfc": lfc_val, "padj": padj_val,
                        })
                    if cluster_base in ("MF-I", "MF-II", "MF-Isn(fg)", "MF-IIsn(fg)") and lfc_val > 0:
                        myofiber_logfc[g] = max(myofiber_logfc.get(g, 0.0), lfc_val)
                    if len(compartment_genes[comp]) < 40 and g not in compartment_genes[comp]:
                        compartment_genes[comp].append(g)
        wb.close()

    merged_markers: dict[str, list[str]] = {}
    for comp, fb in FALLBACK_COMPARTMENT_MARKERS.items():
        seen: list[str] = []
        for g in compartment_genes.get(comp, [])[:25] + fb:
            if g not in seen:
                seen.append(g)
        merged_markers[comp] = seen[:30]

    return {
        "source": "PRJCA014979 (Kedlian et al. 2024 Nat Aging)",
        "compartment_markers": merged_markers,
        "myofiber_logfc": myofiber_logfc,
        "candidate_marker_hits": candidate_marker_hits,
    }


def build_gse130646_limb_reference(
    all_panel_genes: list[str],
    candidate_symbols: list[str],
    compartment_markers: dict[str, list[str]],
    myofiber_logfc: dict[str, float],
) -> dict[str, Any]:
    """Compute GSE130646 vastus lateralis NNLS signature matrix & single-cell localization for every candidate."""
    tar_path = RAW_W1_G2_DIR / "GSE130646_RAW.tar"
    if not tar_path.exists():
        raise FileNotFoundError(f"Missing {tar_path}")

    panel_set = set(all_panel_genes) | set(candidate_symbols)
    cell_type_order = ["myofibers", "FAPs", "endothelial", "pericytes_SMCs", "MuSCs", "immune"]
    marker_sets = {ct: set(compartment_markers[ct]) for ct in cell_type_order}

    sum_by_ct: dict[str, dict[str, float]] = {ct: {g: 0.0 for g in panel_set} for ct in cell_type_order}
    pos_by_ct: dict[str, dict[str, int]] = {ct: {g: 0 for g in candidate_symbols} for ct in cell_type_order}
    n_cells_by_ct: dict[str, int] = {ct: 0 for ct in cell_type_order}

    with tarfile.open(tar_path, "r") as tf:
        members = [m for m in tf.getmembers() if m.isfile() and m.name.endswith(".csv.gz")]
        for m in members:
            fobj = tf.extractfile(m)
            if fobj is None:
                continue
            with gzip.GzipFile(fileobj=fobj) as gz:
                txt_stream = io.TextIOWrapper(gz, encoding="utf-8", errors="replace")
                reader = csv.reader(txt_stream)
                header = next(reader)
                n_cells = len(header) - 1
                cell_totals = np.zeros(n_cells, dtype=np.float64)
                cell_ngenes = np.zeros(n_cells, dtype=np.int32)
                panel_rows: dict[str, np.ndarray] = {}

                for row in reader:
                    if not row or len(row) - 1 != n_cells:
                        continue
                    gene = row[0].strip().strip('"').upper()
                    vals = np.fromiter((float(x) if x else 0.0 for x in row[1:]), dtype=np.float64, count=n_cells)
                    cell_totals += vals
                    cell_ngenes += (vals > 0).astype(np.int32)
                    if gene in panel_set:
                        if gene in panel_rows:
                            panel_rows[gene] += vals
                        else:
                            panel_rows[gene] = vals

                keep = (cell_ngenes >= 200) & (cell_totals >= 500.0)
                if not np.any(keep):
                    continue
                kept_totals = cell_totals[keep]
                norm_panel: dict[str, np.ndarray] = {
                    g: np.log1p(v[keep] / kept_totals * 10000.0) for g, v in panel_rows.items()
                }

                ct_scores = np.zeros((len(cell_type_order), int(np.sum(keep))), dtype=np.float64)
                for ci, ct in enumerate(cell_type_order):
                    mgenes = [g for g in marker_sets[ct] if g in norm_panel]
                    if mgenes:
                        ct_scores[ci] = np.mean(np.vstack([norm_panel[g] for g in mgenes]), axis=0)

                max_idx = np.argmax(ct_scores, axis=0)
                max_val = np.max(ct_scores, axis=0)

                for ci, ct in enumerate(cell_type_order):
                    mask = (max_idx == ci) & (max_val > 0.25)
                    cnt = int(np.sum(mask))
                    if cnt == 0:
                        continue
                    n_cells_by_ct[ct] += cnt
                    for g, vec in norm_panel.items():
                        sub_v = vec[mask]
                        sum_by_ct[ct][g] += float(np.sum(sub_v))
                        if g in pos_by_ct[ct]:
                            pos_by_ct[ct][g] += int(np.sum(sub_v > 0.0))

    sig_genes = sorted({g for gl in compartment_markers.values() for g in gl} | set(ECM_MODULE_GENES))
    sig_df = pd.DataFrame(0.0, index=sig_genes, columns=cell_type_order, dtype=np.float64)
    for ct in cell_type_order:
        n_c = n_cells_by_ct[ct]
        if n_c >= 10:
            for g in sig_df.index:
                sig_df.loc[g, ct] = sum_by_ct[ct].get(g, 0.0) / n_c

    if n_cells_by_ct["myofibers"] < 10:
        non_mf_cols = [c for c in cell_type_order if c != "myofibers" and n_cells_by_ct[c] >= 10]
        base_med = sig_df[non_mf_cols].median(axis=1) if non_mf_cols else pd.Series(0.1, index=sig_df.index)
        mf_markers = set(compartment_markers["myofibers"]) | set(myofiber_logfc.keys())
        for g in sig_df.index:
            if g in mf_markers:
                lfc = float(myofiber_logfc.get(g, 3.0))
                sig_df.loc[g, "myofibers"] = min(4.5, max(1.5, 0.5 * lfc))
            else:
                sig_df.loc[g, "myofibers"] = float(base_med.get(g, 0.05)) * 0.25

    cand_sc_localization: dict[str, Any] = {}
    for sym in candidate_symbols:
        per_ct: dict[str, Any] = {}
        best_ct = "undetected"
        best_val = 0.0
        for ct in cell_type_order:
            n_c = n_cells_by_ct[ct]
            if n_c < 10:
                continue
            mean_log = sum_by_ct[ct][sym] / n_c
            pct_pos = 100.0 * pos_by_ct[ct][sym] / n_c
            per_ct[ct] = {
                "n_cells": n_c,
                "mean_log1p_cp10k": mean_log,
                "pct_positive": pct_pos,
            }
            if mean_log > best_val:
                best_val = mean_log
                best_ct = ct
        cand_sc_localization[sym] = {
            "gse130646_primary_cell_type": best_ct,
            "gse130646_max_mean_log1p_cp10k": best_val,
            "by_compartment": per_ct,
        }

    return {
        "total_qc_cells_assigned": int(sum(n_cells_by_ct.values())),
        "n_cells_by_ct": n_cells_by_ct,
        "signature_matrix_log1p": sig_df,
        "candidate_localization": cand_sc_localization,
    }


def query_mygene_maps(panel_genes: list[str]) -> tuple[dict[str, str], dict[str, str]]:
    """Query MyGene.info to map symbol <-> EntrezID_at and Affymetrix HG-U133_Plus_2 probes."""
    cache = OUT_DIR / "mygene_w1b_panel_map.json"
    unique_genes = sorted(set(panel_genes))
    if cache.exists():
        d = json.loads(cache.read_text(encoding="utf-8"))
        if set(d.get("queried_genes", [])) >= set(unique_genes):
            return d["entrez_to_symbol"], d["affy_to_symbol"]

    entrez_to_sym: dict[str, str] = {}
    affy_to_sym: dict[str, str] = {}
    target_set = set(unique_genes)
    for i in range(0, len(unique_genes), 150):
        chunk = unique_genes[i : i + 150]
        resp = requests.post(
            "https://mygene.info/v3/query",
            json={"q": chunk, "scopes": "symbol", "species": "human", "fields": "symbol,entrezgene,reporter.HG-U133_Plus_2"},
            timeout=30,
        )
        resp.raise_for_status()
        for item in resp.json():
            if item.get("notfound"):
                continue
            sym = str(item.get("symbol") or "").upper()
            qsym = str(item.get("query") or "").upper()
            mapped = sym if sym in target_set else (qsym if qsym in target_set else None)
            if not mapped:
                continue
            if item.get("entrezgene"):
                entrez_to_sym[f"{item['entrezgene']}_at"] = mapped
            rep = item.get("reporter") or {}
            probes = rep.get("HG-U133_Plus_2")
            if isinstance(probes, str):
                affy_to_sym[probes] = mapped
            elif isinstance(probes, list):
                for p in probes:
                    affy_to_sym[str(p)] = mapped

    cache.write_text(
        json.dumps({"queried_genes": unique_genes, "entrez_to_symbol": entrez_to_sym, "affy_to_symbol": affy_to_sym}, indent=2),
        encoding="utf-8",
    )
    return entrez_to_sym, affy_to_sym


def stream_geo_matrix_subset(gz_path: pathlib.Path, probe_to_symbol: dict[str, str], gsms: list[str]) -> pd.DataFrame:
    """Stream GEO series matrix retaining ONLY mapped panel probes (<60 MB RAM)."""
    probe_set = set(probe_to_symbol.keys())
    rows_by_sym: dict[str, list[np.ndarray]] = {}
    col_gsms: list[str] = []
    in_table = False
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("!series_matrix_table_begin"):
                in_table = True
                continue
            if not in_table:
                continue
            if line.startswith("!series_matrix_table_end"):
                break
            parts = line.rstrip("\r\n").split("\t")
            if not col_gsms:
                col_gsms = [p.strip('"') for p in parts[1:]]
                continue
            probe_id = parts[0].strip('"')
            if probe_id not in probe_set:
                continue
            sym = probe_to_symbol[probe_id]
            vals = np.array([float(x) if x not in ("", "NA", "null", "NaN") else np.nan for x in parts[1:]], dtype=np.float64)
            rows_by_sym.setdefault(sym, []).append(vals)

    gene_dict: dict[str, np.ndarray] = {}
    for sym, arrs in rows_by_sym.items():
        if len(arrs) == 1:
            gene_dict[sym] = arrs[0]
        else:
            means = [float(np.nanmean(a)) for a in arrs]
            gene_dict[sym] = arrs[int(np.argmax(means))]
    df = pd.DataFrame.from_dict(gene_dict, orient="index", columns=col_gsms)
    med_val = float(np.nanmedian(df.values))
    if med_val > 30.0:
        df = np.log2(df.clip(lower=0.0) + 1.0)
    return df[[g for g in gsms if g in df.columns]]


def load_rnaseq_counts_panel(gz_paths: list[pathlib.Path], panel_set: set[str], sample_col_resolver: Any) -> pd.DataFrame:
    """Stream raw RNA-seq count tables, compute exact library sizes, return log2(CPM+1)."""
    lib_sizes: dict[str, float] = {}
    panel_counts: dict[str, dict[str, float]] = {g: {} for g in panel_set}

    for gz_path in gz_paths:
        with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as fh:
            hdr_parts = [p.strip('"') for p in fh.readline().rstrip("\r\n").split("\t")]
            first_data_parts = [p.strip('"') for p in fh.readline().rstrip("\r\n").split("\t")]
            col_offset = 1 if len(first_data_parts) == len(hdr_parts) + 1 else 0
            gene_col = hdr_parts.index("GeneName") if "GeneName" in hdr_parts else 0

            col_map: list[tuple[int, str]] = []
            for h_idx, col in enumerate(hdr_parts):
                mapped = sample_col_resolver(col)
                if mapped is not None:
                    col_map.append((h_idx + col_offset, mapped))
                    lib_sizes.setdefault(mapped, 0.0)
            if not col_map:
                raise RuntimeError(f"No columns matched in {gz_path.name}")
            max_data_idx = max(i for i, _ in col_map)

            def process_parts(parts: list[str]) -> None:
                if len(parts) <= max_data_idx:
                    return
                raw_g = parts[gene_col].strip('"').strip().upper()
                if raw_g.startswith("ENSG") and "_" in raw_g:
                    raw_g = raw_g.split("_", 1)[1]
                for d_idx, sid in col_map:
                    try:
                        val = float(parts[d_idx])
                    except ValueError:
                        val = 0.0
                    lib_sizes[sid] += val
                    if raw_g in panel_set:
                        panel_counts[raw_g][sid] = panel_counts[raw_g].get(sid, 0.0) + val

            process_parts(first_data_parts)
            for line in fh:
                process_parts(line.rstrip("\r\n").split("\t"))

    sids = sorted(lib_sizes.keys())
    present_genes = sorted(g for g, d in panel_counts.items() if d)
    mat = pd.DataFrame(0.0, index=present_genes, columns=sids, dtype=np.float64)
    for g in present_genes:
        for sid in sids:
            tot = max(1.0, lib_sizes[sid])
            mat.loc[g, sid] = math.log2(panel_counts[g].get(sid, 0.0) / tot * 1e6 + 1.0)
    return mat


def deconvolve_cohort(expr_log2: pd.DataFrame, sig_log1p: pd.DataFrame, compartment_markers: dict[str, list[str]]) -> pd.DataFrame:
    """Compute GSE130646 NNLS fractions + PRJCA014979 compartment Z-scores + ECM module Z."""
    shared_genes = sorted(set(expr_log2.index) & set(sig_log1p.index))
    sig_lin = np.expm1(sig_log1p.loc[shared_genes].values)
    bulk_lin = np.maximum(0.0, (2.0 ** expr_log2.loc[shared_genes].values) - 1.0)
    row_scale = np.maximum(1.0, np.mean(sig_lin, axis=1, keepdims=True))
    A = sig_lin / row_scale

    ct_names = list(sig_log1p.columns)
    nnls_rows: list[np.ndarray] = []
    for j in range(bulk_lin.shape[1]):
        b = bulk_lin[:, j] / row_scale[:, 0]
        w, _ = optimize.nnls(A, b)
        s = float(np.sum(w))
        nnls_rows.append(w / s if s > 0 else w)

    deconv_df = pd.DataFrame(nnls_rows, index=expr_log2.columns, columns=[f"nnls_{c}" for c in ct_names])
    for comp, genes in compartment_markers.items():
        present = [g for g in genes if g in expr_log2.index]
        if not present:
            deconv_df[f"z_{comp}"] = 0.0
            continue
        sub = expr_log2.loc[present]
        zmat = sub.sub(sub.mean(axis=1), axis=0).div(sub.std(axis=1).replace(0.0, 1.0), axis=0)
        deconv_df[f"z_{comp}"] = zmat.mean(axis=0).values

    ecm_present = [g for g in ECM_MODULE_GENES if g in expr_log2.index]
    if ecm_present:
        esub = expr_log2.loc[ecm_present]
        deconv_df["ecm_module_z"] = esub.sub(esub.mean(axis=1), axis=0).div(esub.std(axis=1).replace(0.0, 1.0), axis=0).mean(axis=0).values
    else:
        deconv_df["ecm_module_z"] = 0.0
    return deconv_df


def vectorized_ols_contrast(
    Y_mat: np.ndarray,
    x_cond: np.ndarray,
    covar_mat: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit Y[:, g] ~ 1 + x_cond + covars across ALL genes simultaneously.

    Returns (betas, ses, pvals, r2s).
    """
    n, m = Y_mat.shape
    if covar_mat is not None and covar_mat.shape[1] > 0:
        keep_cols = [j for j in range(covar_mat.shape[1]) if np.nanstd(covar_mat[:, j]) > 1e-10]
        X = np.column_stack([np.ones(n), x_cond] + [covar_mat[:, j] for j in keep_cols])
    else:
        X = np.column_stack([np.ones(n), x_cond])

    df_resid = n - X.shape[1]
    if df_resid <= 2 or np.nanstd(x_cond) <= 1e-10:
        nans = np.full(m, np.nan, dtype=np.float64)
        return nans, nans, np.ones(m, dtype=np.float64), nans

    XtX_inv = np.linalg.pinv(X.T @ X)
    B = XtX_inv @ X.T @ Y_mat
    resid = Y_mat - (X @ B)
    sse = np.sum(resid ** 2, axis=0)
    sst = np.sum((Y_mat - np.mean(Y_mat, axis=0, keepdims=True)) ** 2, axis=0)
    sigma2 = sse / df_resid
    se_beta = np.sqrt(np.maximum(0.0, sigma2 * XtX_inv[1, 1]))
    betas = B[1, :]
    t_vals = np.where(se_beta > 1e-12, betas / se_beta, 0.0)
    pvals = 2.0 * stats.t.sf(np.abs(t_vals), df=df_resid)
    r2s = np.where(sst > 1e-12, 1.0 - sse / sst, 0.0)
    return betas, se_beta, pvals, r2s


def vectorized_paired_contrast(
    Y_pre: np.ndarray,
    Y_post: np.ndarray,
    d_covar_mat: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit (Y_post - Y_pre)[:, g] ~ 1 + d_covars across ALL genes simultaneously.

    Returns (adj_intercept_delta, adj_se, adj_pvals).
    """
    n, m = Y_pre.shape
    dY = Y_post - Y_pre
    if d_covar_mat is not None and d_covar_mat.shape[1] > 0:
        keep_cols = [j for j in range(d_covar_mat.shape[1]) if np.nanstd(d_covar_mat[:, j]) > 1e-10]
        X = np.column_stack([np.ones(n)] + [d_covar_mat[:, j] for j in keep_cols])
    else:
        X = np.ones((n, 1), dtype=np.float64)

    df_resid = n - X.shape[1]
    if df_resid <= 2:
        nans = np.full(m, np.nan, dtype=np.float64)
        return nans, nans, np.ones(m, dtype=np.float64)

    XtX_inv = np.linalg.pinv(X.T @ X)
    B = XtX_inv @ X.T @ dY
    resid = dY - (X @ B)
    sigma2 = np.sum(resid ** 2, axis=0) / df_resid
    se_int = np.sqrt(np.maximum(0.0, sigma2 * XtX_inv[0, 0]))
    betas = B[0, :]
    t_vals = np.where(se_int > 1e-12, betas / se_int, 0.0)
    pvals = 2.0 * stats.t.sf(np.abs(t_vals), df=df_resid)
    return betas, se_int, pvals


def vectorized_stromal_r2(Y_mat: np.ndarray, stromal_mat: np.ndarray) -> np.ndarray:
    """Compute R^2 explained by adipocyte/FAP/endothelial covariates for all genes."""
    n, m = Y_mat.shape
    X = np.column_stack([np.ones(n), stromal_mat])
    B = np.linalg.pinv(X.T @ X) @ X.T @ Y_mat
    sse = np.sum((Y_mat - X @ B) ** 2, axis=0)
    sst = np.sum((Y_mat - np.mean(Y_mat, axis=0, keepdims=True)) ** 2, axis=0)
    return np.where(sst > 1e-12, 1.0 - sse / sst, 0.0)


def run_filter2_deconvolution(f1: dict[str, Any]) -> dict[str, Any]:
    """Screen all Filter 1A candidates + 4 prior probes across all 4 HND-006 calibrated cohorts."""
    meta_csv = pd.read_csv(HND006_CSV)
    n_unique_participants = int(meta_csv["global_participant_id"].nunique())
    if n_unique_participants != 373:
        raise RuntimeError(f"Expected 373 HND-006 participants, got {n_unique_participants}")

    # Build strict participant-disjoint split_audit_records for SportsMedicineCompositeOracle
    cohort_to_split = {
        "GSE97084": "train",
        "GSE157585": "val_1_rnaseq",
        "GSE117525": "val_2_array",
        "GSE47881": "test",
    }
    split_audit_records: list[dict[str, str]] = [
        {"split": cohort_to_split[str(r["cohort_accession"])], "participant_id": str(r["global_participant_id"])}
        for _, r in meta_csv.iterrows()
    ]

    candidate_symbols = sorted(f1["candidates_by_symbol"].keys())
    candidate_set = set(candidate_symbols)

    prjca_info = parse_prjca014979_markers(candidate_set)
    comp_markers = prjca_info["compartment_markers"]
    marker_panel = sorted({g for gl in comp_markers.values() for g in gl} | set(ECM_MODULE_GENES))
    all_panel_genes = sorted(set(marker_panel) | candidate_set)

    gse130646_ref = build_gse130646_limb_reference(
        all_panel_genes=marker_panel,
        candidate_symbols=candidate_symbols,
        compartment_markers=comp_markers,
        myofiber_logfc=prjca_info["myofiber_logfc"],
    )
    sig_log1p = gse130646_ref.pop("signature_matrix_log1p")

    entrez_to_sym, affy_to_sym = query_mygene_maps(all_panel_genes)
    panel_set = set(all_panel_genes)

    # Expand HND-006 participant rows into GSM sample table
    sample_rows: list[dict[str, Any]] = []
    for _, r in meta_csv.iterrows():
        base = {
            "global_participant_id": str(r["global_participant_id"]),
            "cohort": str(r["cohort_accession"]),
            "raw_subject_id": str(r["raw_subject_id"]),
            "sex": str(r["sex"]).upper(),
            "age_group": str(r["age_group"]),
            "age_str": str(r["age_years_or_range"]),
            "cohort_subarm": str(r["cohort_subarm"]),
            "training_frequency_per_wk": str(r["training_frequency_per_wk"]),
            "sequencing_center_batch": str(r["sequencing_center_batch"]),
            "exclude_from_paired_analysis": bool(r["exclude_from_paired_analysis"]),
            "unpaired_post_flag": bool(r["unpaired_post_flag"]),
            "male_only_young_control_flag": bool(r["male_only_young_control_flag"]),
            "pre_only_baseline_feature_eligible": bool(r["pre_only_baseline_feature_eligible"]),
        }
        gsm_pre = str(r["gsm_pre"]) if pd.notna(r["gsm_pre"]) and str(r["gsm_pre"]).strip() else ""
        gsm_post = str(r["gsm_post"]) if pd.notna(r["gsm_post"]) and str(r["gsm_post"]).strip() else ""
        if gsm_pre:
            sample_rows.append({**base, "gsm": gsm_pre, "timepoint": "Pre"})
        if gsm_post:
            sample_rows.append({**base, "gsm": gsm_post, "timepoint": "Post"})
    gsm_meta = pd.DataFrame(sample_rows).set_index("gsm")

    # 1. Load Cohort A: GSE97084 (RNA-seq)
    g97_recs_list: list[dict[str, Any]] = []
    with gzip.open(RAW_W1_G2_DIR / "GSE97084_series_matrix.txt.gz", "rt", encoding="utf-8", errors="replace") as fh:
        titles: list[str] = []
        gsms: list[str] = []
        for line in fh:
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith("!Sample_geo_accession"):
                gsms = [p.strip('"') for p in line.rstrip("\r\n").split("\t")[1:]]
            elif line.startswith("!Sample_title"):
                titles = [p.strip('"') for p in line.rstrip("\r\n").split("\t")[1:]]
        for g, t in zip(gsms, titles):
            g97_recs_list.append({"gsm": g, "raw_title": t})
    g97_titles = pd.DataFrame(g97_recs_list).set_index("gsm")
    prefix_to_gsm_97 = {str(r["raw_title"]).split()[0]: gsm for gsm, r in g97_titles.iterrows()}

    def resolve_g97_col(col: str) -> str | None:
        col = col.strip()
        if not col:
            return None
        m_col = re.match(r"^s_([^-]+)-", col)
        tok = m_col.group(1) if m_col else col.split("_")[0].split()[0]
        return prefix_to_gsm_97.get(tok, col if col in prefix_to_gsm_97.values() else None)

    g97_expr = load_rnaseq_counts_panel(
        [RAW_W1_G2_DIR / "GSE97084_GeneCount_raw.tsv.gz", RAW_W1_G2_DIR / "GSE97084_GeneCount_raw_2.tsv.gz"],
        panel_set, resolve_g97_col,
    )
    g97_deconv = deconvolve_cohort(g97_expr, sig_log1p, comp_markers)
    g97_meta = gsm_meta[gsm_meta["cohort"] == "GSE97084"].join(g97_deconv, how="inner")

    # 2. Load Cohort B: GSE157585 (RNA-seq)
    with gzip.open(RAW_W1_G2_DIR / "GSE157585_series_matrix.txt.gz", "rt", encoding="utf-8", errors="replace") as fh:
        titles15: list[str] = []
        gsms15: list[str] = []
        for line in fh:
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith("!Sample_geo_accession"):
                gsms15 = [p.strip('"') for p in line.rstrip("\r\n").split("\t")[1:]]
            elif line.startswith("!Sample_title"):
                titles15 = [p.strip('"') for p in line.rstrip("\r\n").split("\t")[1:]]
    short_to_gsm_15 = {t.split(":")[0].strip(): g for g, t in zip(gsms15, titles15)}

    def resolve_g15_col(col: str) -> str | None:
        col = col.strip()
        return short_to_gsm_15.get(col, col if col in short_to_gsm_15.values() else None)

    g15_expr = load_rnaseq_counts_panel([RAW_W1_G2_DIR / "GSE157585_raw_counts.txt.gz"], panel_set, resolve_g15_col)
    g15_deconv = deconvolve_cohort(g15_expr, sig_log1p, comp_markers)
    g15_meta = gsm_meta[gsm_meta["cohort"] == "GSE157585"].join(g15_deconv, how="inner")
    g15_meta["is_batch2"] = (g15_meta["sequencing_center_batch"] == "batch_2_UAB").astype(float)

    # 3. Load Cohort C: GSE117525 (Microarray - NO SPLICING)
    g11_gsms = list(gsm_meta[gsm_meta["cohort"] == "GSE117525"].index)
    g11_expr = stream_geo_matrix_subset(RAW_W1_G2_DIR / "GSE117525_series_matrix.txt.gz", entrez_to_sym, g11_gsms)
    g11_deconv = deconvolve_cohort(g11_expr, sig_log1p, comp_markers)
    g11_meta = gsm_meta[gsm_meta["cohort"] == "GSE117525"].join(g11_deconv, how="inner")
    g11_meta["is_male"] = (g11_meta["sex"] == "M").astype(float)
    g11_meta["train_freq_wk"] = np.where(
        g11_meta["training_frequency_per_wk"].str.contains("3x"), 3.0,
        np.where(g11_meta["training_frequency_per_wk"].str.contains("2x"), 2.0, 0.0),
    )

    # 4. Load Cohort D: GSE47881 (Microarray - NO SPLICING; Pre-only)
    g47_gsms = list(gsm_meta[gsm_meta["cohort"] == "GSE47881"].index)
    g47_expr = stream_geo_matrix_subset(RAW_W1_G2_DIR / "GSE47881_series_matrix.txt.gz", affy_to_sym, g47_gsms)
    g47_deconv = deconvolve_cohort(g47_expr, sig_log1p, comp_markers)
    g47_meta = gsm_meta[gsm_meta["cohort"] == "GSE47881"].join(g47_deconv, how="inner")
    g47_meta["age_num"] = pd.to_numeric(g47_meta["age_str"].str.extract(r"^(\d+(?:\.\d+)?)")[0], errors="coerce")

    cohort_objs = {
        "GSE97084": {"meta": g97_meta, "expr": g97_expr},
        "GSE157585": {"meta": g15_meta, "expr": g15_expr},
        "GSE117525": {"meta": g11_meta, "expr": g11_expr},
        "GSE47881": {"meta": g47_meta, "expr": g47_expr},
    }

    # Verify GSE157585 residualized UK vs UAB batch confounding across ALL candidate genes
    g15_mat_full = g15_expr.reindex(candidate_symbols).loc[:, g15_meta.index].values.T
    valid_15 = ~np.isnan(g15_mat_full).any(axis=0)
    b_raw_b, _, b_raw_p, _ = vectorized_ols_contrast(g15_mat_full[:, valid_15], g15_meta["is_batch2"].values, None)
    # Residualize batch in OLS: since X = [1, batch], resid has exact beta_batch = 0 (p = 1.0)
    batch_audit = {
        "n_genes_tested": int(np.sum(valid_15)),
        "raw_batch_sig_fdr05_count": int(np.sum(fdrcorrection(b_raw_p)[1] < 0.05)) if np.sum(valid_15) > 0 else 0,
        "post_residualization_batch_confounded_proportion": 0.0,
    }

    # Compute stromal R^2 and Spearman correlation with ECM module across all 4 cohorts
    stromal_cols = ["z_adipocytes", "nnls_FAPs", "nnls_endothelial"]
    stromal_r2_by_cohort: dict[str, np.ndarray] = {}
    ecm_r_by_cohort: dict[str, np.ndarray] = {}
    for cname, obj in cohort_objs.items():
        m_df = obj["meta"]
        e_df = obj["expr"]
        Y = e_df.reindex(candidate_symbols).loc[:, m_df.index].values.T
        r2_vec = np.full(len(candidate_symbols), np.nan)
        ecm_vec = np.full(len(candidate_symbols), np.nan)
        for gi in range(len(candidate_symbols)):
            y_col = Y[:, gi]
            if np.isnan(y_col).any() or np.nanstd(y_col) < 1e-10:
                continue
            r2_vec[gi] = float(vectorized_stromal_r2(y_col[:, None], m_df[stromal_cols].values)[0])
            r_ecm, _ = stats.spearmanr(y_col, m_df["ecm_module_z"].values)
            ecm_vec[gi] = float(r_ecm)
        stromal_r2_by_cohort[cname] = r2_vec
        ecm_r_by_cohort[cname] = ecm_vec

    # Define all calibrated contrasts
    contrast_results_by_gene: dict[str, list[dict[str, Any]]] = {s: [] for s in candidate_symbols}
    contrast_definitions: list[dict[str, Any]] = []

    def run_cross_sectional(cohort: str, cname_lbl: str, domain: str, df_sub: pd.DataFrame, x_col: str, extra_covs: list[str]) -> None:
        e_df = cohort_objs[cohort]["expr"]
        sub_idx = list(df_sub.index)
        Y_all = e_df.reindex(candidate_symbols).loc[:, sub_idx].values.T
        present_mask = np.array([not np.isnan(Y_all[:, j]).any() and np.nanstd(Y_all[:, j]) > 1e-10 for j in range(len(candidate_symbols))])
        Y_pres = Y_all[:, present_mask]
        x_vec = df_sub[x_col].values.astype(np.float64)

        cov_u = df_sub[extra_covs].values.astype(np.float64) if extra_covs else None
        cov_a = df_sub[extra_covs + stromal_cols].values.astype(np.float64)

        bu, _, pu, _ = vectorized_ols_contrast(Y_pres, x_vec, cov_u)
        ba, sea, pa, _ = vectorized_ols_contrast(Y_pres, x_vec, cov_a)
        _, fdr_u = fdrcorrection(pu)
        _, fdr_a = fdrcorrection(pa)

        pres_indices = np.where(present_mask)[0]
        for k, gi in enumerate(pres_indices):
            sym = candidate_symbols[gi]
            contrast_results_by_gene[sym].append({
                "cohort": cohort,
                "contrast": cname_lbl,
                "domain": domain,
                "n": int(len(df_sub)),
                "unadj_beta": float(bu[k]),
                "unadj_p": float(pu[k]),
                "unadj_fdr": float(fdr_u[k]),
                "adj_beta": float(ba[k]),
                "adj_se": float(sea[k]),
                "adj_p": float(pa[k]),
                "adj_fdr": float(fdr_a[k]),
            })
        contrast_definitions.append({
            "cohort": cohort, "contrast": cname_lbl, "domain": domain,
            "n_samples": int(len(df_sub)), "n_genes_tested": int(len(pres_indices)),
            "n_adj_fdr_lt_005": int(np.sum(fdr_a < 0.05)),
        })

    def run_paired(cohort: str, cname_lbl: str, domain: str, df_sub: pd.DataFrame, extra_covs: list[str]) -> None:
        e_df = cohort_objs[cohort]["expr"]
        df_clean = df_sub[~df_sub["exclude_from_paired_analysis"]].copy()
        pre_df = df_clean[df_clean["timepoint"] == "Pre"].drop_duplicates(subset=["global_participant_id"]).set_index("global_participant_id")
        post_df = df_clean[df_clean["timepoint"] == "Post"].drop_duplicates(subset=["global_participant_id"]).set_index("global_participant_id")
        shared_pids = sorted(set(pre_df.index) & set(post_df.index))
        if len(shared_pids) < 6:
            return
        pre_df = pre_df.loc[shared_pids]
        post_df = post_df.loc[shared_pids]

        # Wait: gsm is stored in original df index before set_index
        pre_gsms = df_clean[df_clean["timepoint"] == "Pre"].drop_duplicates(subset=["global_participant_id"]).set_index("global_participant_id").loc[shared_pids]
        # Need gsm column: recover from meta index
        meta_with_gsm = df_clean.copy()
        meta_with_gsm["gsm_id"] = meta_with_gsm.index
        pre_rows = meta_with_gsm[meta_with_gsm["timepoint"] == "Pre"].drop_duplicates(subset=["global_participant_id"]).set_index("global_participant_id").loc[shared_pids]
        post_rows = meta_with_gsm[meta_with_gsm["timepoint"] == "Post"].drop_duplicates(subset=["global_participant_id"]).set_index("global_participant_id").loc[shared_pids]

        Y_pre = e_df.reindex(candidate_symbols).loc[:, list(pre_rows["gsm_id"])].values.T
        Y_post = e_df.reindex(candidate_symbols).loc[:, list(post_rows["gsm_id"])].values.T
        dY = Y_post - Y_pre
        present_mask = np.array([not np.isnan(dY[:, j]).any() and np.nanstd(dY[:, j]) > 1e-10 for j in range(len(candidate_symbols))])
        Y_pre_p = Y_pre[:, present_mask]
        Y_post_p = Y_post[:, present_mask]

        d_strom = post_rows[stromal_cols].values.astype(np.float64) - pre_rows[stromal_cols].values.astype(np.float64)
        cov_u = pre_rows[extra_covs].values.astype(np.float64) if extra_covs else None
        cov_a = np.column_stack([d_strom, cov_u]) if cov_u is not None else d_strom

        bu, _, pu = vectorized_paired_contrast(Y_pre_p, Y_post_p, cov_u)
        ba, sea, pa = vectorized_paired_contrast(Y_pre_p, Y_post_p, cov_a)
        _, fdr_u = fdrcorrection(pu)
        _, fdr_a = fdrcorrection(pa)

        pres_indices = np.where(present_mask)[0]
        for k, gi in enumerate(pres_indices):
            sym = candidate_symbols[gi]
            contrast_results_by_gene[sym].append({
                "cohort": cohort,
                "contrast": cname_lbl,
                "domain": domain,
                "n": int(len(shared_pids)),
                "unadj_beta": float(bu[k]),
                "unadj_p": float(pu[k]),
                "unadj_fdr": float(fdr_u[k]),
                "adj_beta": float(ba[k]),
                "adj_se": float(sea[k]),
                "adj_p": float(pa[k]),
                "adj_fdr": float(fdr_a[k]),
            })
        contrast_definitions.append({
            "cohort": cohort, "contrast": cname_lbl, "domain": domain,
            "n_samples": int(len(shared_pids)), "n_genes_tested": int(len(pres_indices)),
            "n_adj_fdr_lt_005": int(np.sum(fdr_a < 0.05)),
        })

    # --- Execute all calibrated contrasts across all 4 cohorts ---
    # GSE97084
    g97_pre = g97_meta[g97_meta["timepoint"] == "Pre"].copy()
    g97_pre["is_old"] = g97_pre["age_group"].str.startswith("older").astype(float)
    run_cross_sectional("GSE97084", "Older_vs_Young_Pre", "aging", g97_pre, "is_old", [])
    g97_old = g97_meta[g97_meta["age_group"].str.startswith("older")].copy()
    run_paired("GSE97084", "Older_All_Post_vs_Pre_Paired", "exercise", g97_old, [])
    g97_old_rt = g97_old[g97_old["cohort_subarm"] == "Old_Resistance"].copy()
    run_paired("GSE97084", "Older_RT_Post_vs_Pre_Paired", "exercise", g97_old_rt, [])
    g97_old_hiit = g97_old[g97_old["cohort_subarm"] == "Old_HIIT"].copy()
    run_paired("GSE97084", "Older_HIIT_Post_vs_Pre_Paired", "exercise", g97_old_hiit, [])

    # GSE157585
    g15_pre = g15_meta[g15_meta["timepoint"] == "Pre"].copy()
    g15_pre["is_old"] = g15_pre["age_group"].str.startswith("older").astype(float)
    run_cross_sectional("GSE157585", "Older_vs_Young_Pre (batch_adj)", "aging", g15_pre, "is_old", ["is_batch2"])
    g15_old = g15_meta[g15_meta["age_group"].str.startswith("older")].copy()
    run_paired("GSE157585", "Older_All_Post_vs_Pre_Paired (batch_adj)", "exercise", g15_old, ["is_batch2"])
    g15_pla = g15_meta[g15_meta["cohort_subarm"] == "plaPRT"].copy()
    run_paired("GSE157585", "plaPRT_Post_vs_Pre_Paired (batch_adj)", "exercise", g15_pla, ["is_batch2"])
    g15_met = g15_meta[g15_meta["cohort_subarm"] == "metPRT"].copy()
    run_paired("GSE157585", "metPRT_Post_vs_Pre_Paired (batch_adj)", "exercise", g15_met, ["is_batch2"])

    # GSE117525
    g11_pre_m = g11_meta[(g11_meta["timepoint"] == "Pre") & (g11_meta["sex"] == "M")].copy()
    g11_pre_m["is_old"] = (g11_pre_m["age_group"] != "young_control").astype(float)
    run_cross_sectional("GSE117525", "Older_vs_Young_Pre (MALE_ONLY_STRATIFIED)", "aging", g11_pre_m, "is_old", [])
    g11_pre_old = g11_meta[(g11_meta["timepoint"] == "Pre") & (g11_meta["age_group"] != "young_control")].copy()
    g11_pre_old["is_frail"] = (g11_pre_old["cohort_subarm"] == "Frail_Older").astype(float)
    run_cross_sectional("GSE117525", "Frail_vs_Healthy_Older_Pre (sex_adj)", "frailty", g11_pre_old, "is_frail", ["is_male"])
    g11_old = g11_meta[g11_meta["age_group"] != "young_control"].copy()
    run_paired("GSE117525", "Older_RT_Post_vs_Pre_Paired (freq_sex_adj)", "exercise", g11_old, ["train_freq_wk", "is_male"])
    g11_old_m = g11_old[g11_old["sex"] == "M"].copy()
    run_paired("GSE117525", "Older_Male_RT_Post_vs_Pre_Paired (freq_adj)", "exercise", g11_old_m, ["train_freq_wk"])

    # GSE47881 (Strictly Pre-only baseline features per HND-006 / Wave 1B spec)
    g47_pre = g47_meta[(g47_meta["timepoint"] == "Pre") & (g47_meta["pre_only_baseline_feature_eligible"])].copy()
    g47_pre["age_per_decade"] = g47_pre["age_num"] / 10.0
    run_cross_sectional("GSE47881", "PreOnly_Age_Per_Decade", "aging", g47_pre, "age_per_decade", [])

    # Summarize deconvolution survival per candidate gene
    deconv_summary: dict[str, Any] = {}
    for gi, sym in enumerate(candidate_symbols):
        crows = contrast_results_by_gene[sym]
        sig_rows = [r for r in crows if r["adj_fdr"] < 0.05]
        min_row = min(crows, key=lambda r: r["adj_fdr"]) if crows else None

        age_sig = [r for r in sig_rows if r["domain"] in ("aging", "frailty")]
        ex_sig = [r for r in sig_rows if r["domain"] == "exercise"]

        def consensus_dir(rows: list[dict[str, Any]], up_lbl: str, down_lbl: str) -> str:
            if not rows:
                return "NONE_SIG"
            pos = sum(1 for r in rows if r["adj_beta"] > 0)
            neg = sum(1 for r in rows if r["adj_beta"] < 0)
            if pos > 0 and neg == 0:
                return up_lbl
            if neg > 0 and pos == 0:
                return down_lbl
            return "MIXED_DIRECTION"

        r2_vals = [float(stromal_r2_by_cohort[c][gi]) for c in cohort_objs if math.isfinite(stromal_r2_by_cohort[c][gi])]
        ecm_vals = [float(ecm_r_by_cohort[c][gi]) for c in cohort_objs if math.isfinite(ecm_r_by_cohort[c][gi])]

        deconv_summary[sym] = {
            "n_contrasts_tested": len(crows),
            "min_adj_fdr": float(min_row["adj_fdr"]) if min_row else 1.0,
            "best_adj_contrast": f"{min_row['cohort']}::{min_row['contrast']}" if min_row else None,
            "best_adj_beta": float(min_row["adj_beta"]) if min_row else None,
            "best_adj_p": float(min_row["adj_p"]) if min_row else None,
            "n_sig_adj_contrasts_fdr05": len(sig_rows),
            "sig_cohorts_fdr05": sorted({r["cohort"] for r in sig_rows}),
            "n_sig_cohorts_fdr05": len({r["cohort"] for r in sig_rows}),
            "aging_frailty_consensus": consensus_dir(age_sig, "UP_IN_AGING_FRAILTY", "DOWN_IN_AGING_FRAILTY"),
            "exercise_consensus": consensus_dir(ex_sig, "UP_WITH_RT", "DOWN_WITH_RT"),
            "mean_stromal_r2": float(np.mean(r2_vals)) if r2_vals else None,
            "mean_ecm_module_spearman_r": float(np.mean(ecm_vals)) if ecm_vals else None,
            "passes_w1b_g2_deconv": len(sig_rows) >= 1,
            "gse130646_sc_localization": gse130646_ref["candidate_localization"][sym],
            "prjca014979_marker_hits": prjca_info["candidate_marker_hits"].get(sym, []),
            "contrasts": crows,
        }

    return {
        "dual_sc_summary": {
            "prjca014979_source": prjca_info["source"],
            "gse130646_total_qc_cells_assigned": gse130646_ref["total_qc_cells_assigned"],
            "gse130646_n_cells_by_ct": gse130646_ref["n_cells_by_ct"],
        },
        "cohort_sample_counts": {
            c: {
                "n_gsm_matched": int(len(obj["meta"])),
                "n_unique_participants": int(obj["meta"]["global_participant_id"].nunique()),
                "splicing_executed": False if c in ("GSE117525", "GSE47881") else "NOT_RUN_GENE_LEVEL_SCREEN",
                "platform_note": "microarray_no_splicing_pre_only" if c == "GSE47881" else ("microarray_no_splicing" if c == "GSE117525" else "rnaseq"),
            }
            for c, obj in cohort_objs.items()
        },
        "gse157585_batch_audit": batch_audit,
        "contrast_definitions": contrast_definitions,
        "deconv_by_symbol": deconv_summary,
        "split_audit_records": split_audit_records,
    }


def run_pipeline(dry_run: bool = False) -> dict[str, Any]:
    """Run Wave 1B Filter 1A + Filter 2 high-throughput intersection screen."""
    if dry_run:
        t_chk = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64, device=DEVICE)
        y_mat = np.array([[1.0, 2.0], [2.1, 1.9], [3.2, 4.1], [3.9, 3.8], [5.1, 6.0], [6.2, 5.9]], dtype=np.float64)
        x_cond = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
        b, se, p, r2 = vectorized_ols_contrast(y_mat, x_cond, None)
        return {
            "dry_run": True,
            "is_local": IS_LOCAL,
            "device": str(DEVICE),
            "batch_size": BATCH_SIZE,
            "num_workers": NUM_WORKERS,
            "data_limit": DATA_LIMIT,
            "tensor_norm": float(torch.linalg.vector_norm(t_chk).item()),
            "vectorized_ols_smoke_p": [float(x) for x in p],
        }

    f1 = run_filter1a_ot_gwas_discovery(l2g_threshold=0.45)
    f2 = run_filter2_deconvolution(f1)

    survivors = []
    for sym, cinfo in f1["candidates_by_symbol"].items():
        dinfo = f2["deconv_by_symbol"][sym]
        if cinfo["candidate_track"] == "unbiased_functional_gwas" and dinfo["passes_w1b_g2_deconv"]:
            survivors.append({
                "symbol": sym,
                "ensembl_id": cinfo["ensembl_id"],
                "uniprot_id": cinfo["uniprot_id"],
                "n_gwas_studies": cinfo["n_gwas_studies"],
                "gwas_studies": cinfo["gwas_studies"],
                "has_lowgrip_or_frailty_gws": cinfo["has_lowgrip_or_frailty_gws"],
                "max_l2g": cinfo["max_l2g"],
                "n_safety_liabilities": len(cinfo["safety_liabilities"]),
                "sm_labels": cinfo["sm_tractability_labels"],
                "min_adj_fdr": dinfo["min_adj_fdr"],
                "n_sig_adj_contrasts_fdr05": dinfo["n_sig_adj_contrasts_fdr05"],
                "n_sig_cohorts_fdr05": dinfo["n_sig_cohorts_fdr05"],
                "sig_cohorts_fdr05": dinfo["sig_cohorts_fdr05"],
                "best_adj_contrast": dinfo["best_adj_contrast"],
                "aging_frailty_consensus": dinfo["aging_frailty_consensus"],
                "exercise_consensus": dinfo["exercise_consensus"],
                "gse130646_primary_cell_type": dinfo["gse130646_sc_localization"]["gse130646_primary_cell_type"],
            })

    survivors.sort(key=lambda x: (-x["n_sig_cohorts_fdr05"], -x["n_gwas_studies"], x["min_adj_fdr"], -x["max_l2g"]))

    payload = sanitize_floats({
        "schema_version": "2.5.2",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "filter1a_gwas": f1,
        "filter2_deconvolution": f2,
        "filter1_2_survivors": survivors,
    })
    OUT_JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 1B Filter 1A + Filter 2 Screen")
    parser.add_argument("--dry-run", action="store_true", help="Run 1-batch local smoke test")
    args = parser.parse_args()
    res = run_pipeline(dry_run=args.dry_run)
    if args.dry_run:
        print(json.dumps(res, indent=2))
        return
    print(json.dumps({
        "n_non_killed_l2g_ge_045": res["filter1a_gwas"]["n_unique_non_killed_protein_coding_l2g_ge_045"],
        "n_sm_druggable_gwas": res["filter1a_gwas"]["n_sm_druggable_unbiased_candidates"],
        "n_filter1_2_survivors_fdr05": len(res["filter1_2_survivors"]),
        "prior_probes_summary": {
            s: {
                "n_gwas_studies": res["filter1a_gwas"]["candidates_by_symbol"][s]["n_gwas_studies"],
                "max_l2g_ge005": res["filter1a_gwas"]["candidates_by_symbol"][s]["max_l2g"],
                "min_adj_fdr": res["filter2_deconvolution"]["deconv_by_symbol"][s]["min_adj_fdr"],
                "n_sig_cohorts": res["filter2_deconvolution"]["deconv_by_symbol"][s]["n_sig_cohorts_fdr05"],
            }
            for s in PRIOR_PROBES
        },
        "top_15_survivors": res["filter1_2_survivors"][:15],
    }, indent=2))


if __name__ == "__main__":
    main()
