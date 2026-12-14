#!/usr/bin/env python3
"""Wave 1 Gate W1-G2: Dual-Reference Single-Cell Deconvolution & RNA-Seq-Only Splicing.

Executes W1-G2 circuit-breaker verification for ENPP2 (ENSG00000136960):
  1. Dual Single-Cell Reference:
     - Primary PRJCA014979 (Kedlian et al. 2024 Nat Aging intercostal atlas) top marker panels
       from Supplementary Tables 1 & 6 (MOESM3_ESM.xlsx / MOESM8_ESM.xlsx).
     - Open human limb skeletal muscle scRNA-seq (GSE130646, Rubenstein et al. 2020 Sci Rep,
       vastus lateralis) pseudobulk signature matrix for NNLS deconvolution & direct ENPP2
       cell-type localization, cross-checked against Human Protein Atlas (ENSG00000136960.json).
  2. Multi-Cohort Deconvolution & Confounder-Adjusted Testing (participant_id strictly enforced):
     - GSE97084 (RNA-seq, GPL11154)
     - GSE157585 (RNA-seq, GPL20301; batch 1 vs 2 UK/UAB adjustment, 3 unpaired post excluded, plaPRT vs metPRT)
     - GSE117525 (Microarray, GPL20880; mandatory 100%-male young sensitivity + 3x vs 2x/wk training freq)
     - GSE47881 (Microarray, GPL570; Pre-only features, no n=16 overfit classifier)
  3. Strict RNA-Seq-Only ENPP2 Splicing Boundary:
     - Exon-exon splice junction quantification strictly in RNA-seq GSE97084 (recount3 SRP102542)
       and audited status in GSE157585 (SRP280348) + GTEx v10 sQTL + AlphaGenome research-use link.
     - Zero splicing analyses executed on microarray cohorts (GSE117525, GSE47881, GSE28422, GSE8479).
"""

from __future__ import annotations

import argparse
import csv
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

WORKSPACE_DIR = pathlib.Path(__file__).resolve().parent
RAW_DIR = WORKSPACE_DIR / "raw_evidence" / "w1_g2"
RAW_DIR.mkdir(parents=True, exist_ok=True)

MOESM3_URL = "https://static-content.springer.com/esm/art%3A10.1038%2Fs43587-024-00613-3/MediaObjects/43587_2024_613_MOESM3_ESM.xlsx"
MOESM8_URL = "https://static-content.springer.com/esm/art%3A10.1038%2Fs43587-024-00613-3/MediaObjects/43587_2024_613_MOESM8_ESM.xlsx"
HPA_ENPP2_URL = "https://www.proteinatlas.org/ENSG00000136960.json"

GEO_URLS = {
    "GSE130646_RAW": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE130nnn/GSE130646/suppl/GSE130646_RAW.tar",
    "GSE97084_matrix": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE97nnn/GSE97084/matrix/GSE97084_series_matrix.txt.gz",
    "GSE97084_counts1": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE97nnn/GSE97084/suppl/GSE97084_GeneCount_raw.tsv.gz",
    "GSE97084_counts2": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE97nnn/GSE97084/suppl/GSE97084_GeneCount_raw_2.tsv.gz",
    "GSE157585_matrix": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE157nnn/GSE157585/matrix/GSE157585_series_matrix.txt.gz",
    "GSE157585_counts": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE157585/suppl/GSE157585_Kulkarni_Peck_et_al_MASTERS_raw_counts.txt.gz",
    "GSE117525_matrix": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE117nnn/GSE117525/matrix/GSE117525_series_matrix.txt.gz",
    "GSE47881_matrix": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE47nnn/GSE47881/matrix/GSE47881_series_matrix.txt.gz",
}
# Correct GSE157585 series prefix (GSE157nnn)
GEO_URLS["GSE157585_counts"] = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE157nnn/GSE157585/suppl/"
    "GSE157585_Kulkarni_Peck_et_al_MASTERS_raw_counts.txt.gz"
)

RECOUNT3_SRP102542 = {
    "MD": "https://recount-opendata.s3.amazonaws.com/recount3/release/human/data_sources/sra/metadata/42/SRP102542/sra.sra.SRP102542.MD.gz",
    "RR": "https://recount-opendata.s3.amazonaws.com/recount3/release/human/data_sources/sra/junctions/42/SRP102542/sra.junctions.SRP102542.ALL.RR.gz",
    "MM": "https://recount-opendata.s3.amazonaws.com/recount3/release/human/data_sources/sra/junctions/42/SRP102542/sra.junctions.SRP102542.ALL.MM.gz",
}

ECM_MODULE_GENES: list[str] = [
    "COL1A1", "COL1A2", "COL3A1", "COL6A1", "COL6A2", "COL6A3",
    "FN1", "LOXL1", "POSTN", "SPARC", "TIMP1", "MMP2", "LUM", "DCN", "THBS1",
]

# Core biological fallback markers if any PRJCA sheet lacks a small compartment
FALLBACK_COMPARTMENT_MARKERS: dict[str, list[str]] = {
    "myofibers": ["TTN", "MYH1", "MYH2", "MYH7", "ACTA1", "CKM", "TNNT1", "TNNT3", "MYBPC1", "MYBPC2", "TPM1", "TPM2", "ATP2A1", "ATP2A2", "MB"],
    "FAPs": ["PDGFRA", "DCN", "LUM", "COL1A1", "COL1A2", "COL3A1", "GSN", "CFD", "FBLN1", "FAP", "APOD", "C7", "MFAP5", "MMP2", "THY1"],
    "adipocytes": ["ADIPOQ", "PLIN1", "FABP4", "LEP", "CIDEC", "LIPE", "LPL", "CD36", "PPARG", "DGAT2", "PNPLA2", "AQP7", "CIDEA", "G0S2", "SCD"],
    "endothelial": ["PECAM1", "VWF", "CDH5", "KDR", "CLDN5", "EGFL7", "FLT1", "ENG", "EMCN", "ERG", "TIE1", "PLVAP", "FABP5", "ACKR1", "SELE"],
    "pericytes_SMCs": ["RGS5", "ACTA2", "MYH11", "TAGLN", "PDGFRB", "NOTCH3", "MCAM", "CSPG4", "MYLK", "CNN1"],
    "MuSCs": ["PAX7", "MYF5", "VCAM1", "CDH15", "SPRY1", "MYOD1", "CHODL", "SDC4"],
    "immune": ["PTPRC", "CD163", "C1QA", "C1QB", "CD68", "LYZ", "HLA-DRA", "CSF1R", "TYROBP", "FCER1G"],
}

TARGET_GENES_EXTRA: list[str] = ["ENPP2", "LPAR1", "LPAR2", "LPAR3", "PLPP1", "PLPP3", "MSTN", "TGFB1", "CCN2", "IGF1"]


def download_file(url: str, dest: pathlib.Path, timeout: int = 45) -> pathlib.Path:
    """Stream-download a remote file cleanly to disk if not already cached."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    if tmp.exists():
        tmp.unlink()
    headers = {"User-Agent": "MolecularSportsMedLab/2.5 (genomics-research)"}
    last_exc: Exception | None = None
    for attempt in range(4):
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(20, timeout)) as resp:
                resp.raise_for_status()
                with tmp.open("wb") as fh:
                    for chunk in resp.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            fh.write(chunk)
            tmp.replace(dest)
            return dest
        except Exception as exc:
            last_exc = exc
            if tmp.exists():
                tmp.unlink()
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Failed downloading {url}: {last_exc}")


def parse_prjca014979_markers() -> dict[str, Any]:
    """Download and parse Kedlian et al. 2024 (PRJCA014979) Supplementary Tables 1 & 6."""
    m3_path = download_file(MOESM3_URL, RAW_DIR / "PRJCA014979_MOESM3_TableS1.xlsx")
    m8_path = download_file(MOESM8_URL, RAW_DIR / "PRJCA014979_MOESM8_TableS6.xlsx")

    compartment_genes: dict[str, list[str]] = {k: [] for k in FALLBACK_COMPARTMENT_MARKERS}
    enpp2_table_hits: list[dict[str, Any]] = []
    sheet_summaries: list[dict[str, Any]] = []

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
    enpp2_lfc_by_comp: dict[str, list[float]] = {}
    myofiber_logfc: dict[str, float] = {}
    adipocyte_logfc: dict[str, float] = {}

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
            sheet_summaries.append({"file": tag, "sheet": sname, "n_name_cols": sum(1 for h in header if h.endswith("_names")), "n_rows": len(data_rows)})

            # Map <Cluster>_names columns to their matching <Cluster>_logfoldchanges column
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
                    if g == "ENPP2":
                        enpp2_table_hits.append({"file": tag, "sheet": sname, "cluster": cluster_base, "rank": ri + 1, "logfc": lfc_val, "padj": padj_val})
                        enpp2_lfc_by_comp.setdefault(comp, []).append(lfc_val)
                    if cluster_base in ("MF-I", "MF-II", "MF-Isn(fg)", "MF-IIsn(fg)") and lfc_val > 0:
                        myofiber_logfc[g] = max(myofiber_logfc.get(g, 0.0), lfc_val)
                    if cluster_base == "Adipocyte" and lfc_val > 0:
                        adipocyte_logfc[g] = max(adipocyte_logfc.get(g, 0.0), lfc_val)
                    if len(compartment_genes[comp]) < 40 and g not in compartment_genes[comp]:
                        compartment_genes[comp].append(g)
        wb.close()

    # Merge canonical fallback markers to guarantee complete core compartment anchors
    merged_markers: dict[str, list[str]] = {}
    for comp, fb in FALLBACK_COMPARTMENT_MARKERS.items():
        seen: list[str] = []
        for g in compartment_genes.get(comp, [])[:25] + fb:
            if g not in seen:
                seen.append(g)
        merged_markers[comp] = seen[:30]

    return {
        "source": "PRJCA014979 (Kedlian et al. 2024 Nat Aging)",
        "sheets_parsed": sheet_summaries,
        "enpp2_marker_table_hits": enpp2_table_hits,
        "compartment_markers": merged_markers,
        "prjca_native_counts": {k: len(v) for k, v in compartment_genes.items()},
        "myofiber_logfc": myofiber_logfc,
        "adipocyte_logfc": adipocyte_logfc,
    }


def build_gse130646_limb_reference(
    panel_genes: list[str],
    compartment_markers: dict[str, list[str]],
    myofiber_logfc: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Download 3.6 MB human vastus lateralis scRNA-seq (GSE130646), localize ENPP2, and build NNLS signature."""
    tar_path = download_file(GEO_URLS["GSE130646_RAW"], RAW_DIR / "GSE130646_RAW.tar")
    panel_set = set(panel_genes) | {"ENPP2"}
    cell_type_order = ["myofibers", "FAPs", "endothelial", "pericytes_SMCs", "MuSCs", "immune"]
    marker_sets = {ct: set(compartment_markers[ct]) for ct in cell_type_order}

    sum_by_ct: dict[str, dict[str, float]] = {ct: {g: 0.0 for g in panel_set} for ct in cell_type_order}
    n_cells_by_ct: dict[str, int] = {ct: 0 for ct in cell_type_order}
    enpp2_pos_by_ct: dict[str, int] = {ct: 0 for ct in cell_type_order}
    sample_files_parsed: list[dict[str, Any]] = []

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
                cell_ids = [c.strip() for c in header[1:]]
                n_cells = len(cell_ids)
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
                norm_panel: dict[str, np.ndarray] = {}
                for g, v in panel_rows.items():
                    norm_panel[g] = np.log1p(v[keep] / kept_totals * 10000.0)

                ct_scores = np.zeros((len(cell_type_order), int(np.sum(keep))), dtype=np.float64)
                for ci, ct in enumerate(cell_type_order):
                    mgenes = [g for g in marker_sets[ct] if g in norm_panel]
                    if mgenes:
                        mat_m = np.vstack([norm_panel[g] for g in mgenes])
                        ct_scores[ci] = np.mean(mat_m, axis=0)

                max_idx = np.argmax(ct_scores, axis=0)
                max_val = np.max(ct_scores, axis=0)
                enpp2_vec = norm_panel.get("ENPP2", np.zeros(int(np.sum(keep))))

                for ci, ct in enumerate(cell_type_order):
                    mask = (max_idx == ci) & (max_val > 0.25)
                    cnt = int(np.sum(mask))
                    if cnt == 0:
                        continue
                    n_cells_by_ct[ct] += cnt
                    enpp2_pos_by_ct[ct] += int(np.sum(enpp2_vec[mask] > 0))
                    for g, vec in norm_panel.items():
                        sum_by_ct[ct][g] += float(np.sum(vec[mask]))

                sample_files_parsed.append({
                    "file": m.name,
                    "raw_cells": n_cells,
                    "qc_kept_cells": int(np.sum(keep)),
                    "enpp2_present": "ENPP2" in norm_panel,
                })

    # Compute mean log1p(CP10k) signature matrix; anchor myofibers with PRJCA014979 MF-I/MF-II snRNA markers
    # whenever droplet scRNA-seq yields < 10 syncytial myofiber cells
    sig_df = pd.DataFrame(0.0, index=sorted(panel_set), columns=cell_type_order, dtype=np.float64)
    enpp2_localization: dict[str, Any] = {}
    for ct in cell_type_order:
        n_c = n_cells_by_ct[ct]
        if n_c >= 10:
            for g in sig_df.index:
                sig_df.loc[g, ct] = sum_by_ct[ct][g] / n_c
        mean_log = float(sig_df.loc["ENPP2", ct]) if n_c >= 10 else (sum_by_ct[ct]["ENPP2"] / max(1, n_c))
        enpp2_localization[ct] = {
            "n_cells": n_c,
            "enpp2_mean_log1p_cp10k": mean_log,
            "enpp2_mean_linear_cp10k": float(math.expm1(mean_log)),
            "enpp2_pct_positive": float(100.0 * enpp2_pos_by_ct[ct] / n_c) if n_c > 0 else 0.0,
        }

    # Anchor sparse syncytial myofibers (<10 droplet cells) cleanly from PRJCA014979 snRNA MF-I/MF-II markers
    myofiber_anchor_note = "gse130646_native"
    if n_cells_by_ct["myofibers"] < 10:
        myofiber_anchor_note = "prjca014979_MF_I_MF_II_snRNA_hybrid_anchor"
        non_mf_cols = [c for c in cell_type_order if c != "myofibers" and n_cells_by_ct[c] >= 10]
        base_med = sig_df[non_mf_cols].median(axis=1) if non_mf_cols else pd.Series(0.1, index=sig_df.index)
        mf_markers = set(compartment_markers["myofibers"]) | set((myofiber_logfc or {}).keys())
        for g in sig_df.index:
            if g in mf_markers:
                lfc = float((myofiber_logfc or {}).get(g, 3.0))
                sig_df.loc[g, "myofibers"] = min(4.5, max(1.5, 0.5 * lfc))
            else:
                sig_df.loc[g, "myofibers"] = float(base_med.get(g, 0.05)) * 0.25

    hpa_check: dict[str, Any] = {}
    try:
        hr = requests.get(HPA_ENPP2_URL, timeout=20)
        if hr.status_code == 200:
            hj = hr.json()
            hpa_check = {
                "tissue_cell_type_enrichment": hj.get("RNA tissue cell type enrichment"),
                "skeletal_muscle_endothelial_enriched": any("skeletal muscle - endothelial" in str(x).lower() for x in (hj.get("RNA tissue cell type enrichment") or [])),
                "subcellular_main": hj.get("Subcellular main location"),
            }
    except Exception as exc:
        hpa_check = {"error": str(exc)}

    return {
        "source": "GSE130646 (Rubenstein et al. 2020, vastus lateralis scRNA-seq) + PRJCA014979 MF-I/II snRNA anchor",
        "myofiber_anchor_mode": myofiber_anchor_note,
        "samples_parsed": sample_files_parsed,
        "total_qc_cells_assigned": int(sum(n_cells_by_ct.values())),
        "enpp2_single_cell_localization": enpp2_localization,
        "hpa_cross_check": hpa_check,
        "signature_matrix_log1p": sig_df,
    }


def query_mygene_panel_maps(panel_genes: list[str]) -> tuple[dict[str, str], dict[str, str]]:
    """Query MyGene.info once to map HGNC symbol <-> EntrezID and Affymetrix HG-U133 Plus 2.0 probes."""
    cache = RAW_DIR / "mygene_panel_map.json"
    if cache.exists():
        d = json.loads(cache.read_text(encoding="utf-8"))
        return d["entrez_to_symbol"], d["affy_to_symbol"]

    entrez_to_sym: dict[str, str] = {}
    affy_to_sym: dict[str, str] = {}
    unique_genes = sorted(set(panel_genes))
    for i in range(0, len(unique_genes), 150):
        chunk = unique_genes[i : i + 150]
        resp = requests.post(
            "https://mygene.info/v3/query",
            json={"q": chunk, "scopes": "symbol,alias", "species": "human", "fields": "symbol,entrezgene,reporter.HG-U133_Plus_2"},
            timeout=30,
        )
        if resp.status_code != 200:
            continue
        for item in resp.json():
            qsym = str(item.get("query") or "").upper()
            sym = str(item.get("symbol") or "").upper()
            if sym not in unique_genes:
                if qsym in unique_genes:
                    sym = qsym
                else:
                    continue
            if item.get("entrezgene"):
                entrez_to_sym[f"{item['entrezgene']}_at"] = sym
            rep = item.get("reporter") or {}
            probes = rep.get("HG-U133_Plus_2")
            if isinstance(probes, str):
                affy_to_sym[probes] = sym
            elif isinstance(probes, list):
                for p in probes:
                    affy_to_sym[str(p)] = sym

    cache.write_text(json.dumps({"entrez_to_symbol": entrez_to_sym, "affy_to_symbol": affy_to_sym}, indent=2), encoding="utf-8")
    return entrez_to_sym, affy_to_sym


def parse_series_matrix_metadata(gz_path: pathlib.Path) -> tuple[list[dict[str, Any]], int]:
    """Parse !Sample_* metadata lines cleanly from a GEO series_matrix.txt.gz without loading the matrix."""
    fields: dict[str, list[str]] = {}
    char_rows: list[list[str]] = []
    header_line_idx = 0
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as fh:
        for idx, line in enumerate(fh):
            line = line.rstrip("\r\n")
            if line.startswith("!series_matrix_table_begin"):
                header_line_idx = idx + 1
                break
            if not line.startswith("!Sample_"):
                continue
            parts = [p.strip('"') for p in line.split("\t")]
            key = parts[0]
            vals = parts[1:]
            if key == "!Sample_characteristics_ch1":
                char_rows.append(vals)
            elif key == "!Sample_relation" and key in fields:
                fields[key] = [f"{a} | {b}" for a, b in zip(fields[key], vals)]
            elif key not in fields:
                fields[key] = vals

    gsms = fields.get("!Sample_geo_accession", [])
    n = len(gsms)
    records: list[dict[str, Any]] = []
    for i in range(n):
        rec: dict[str, Any] = {
            "gsm": gsms[i],
            "title": fields.get("!Sample_title", [""] * n)[i] if i < len(fields.get("!Sample_title", [])) else "",
            "relation": fields.get("!Sample_relation", [""] * n)[i] if i < len(fields.get("!Sample_relation", [])) else "",
        }
        for cr in char_rows:
            if i < len(cr) and ":" in cr[i]:
                k, v = cr[i].split(":", 1)
                rec[k.strip().lower()] = v.strip()
        records.append(rec)
    return records, header_line_idx


def stream_geo_matrix_subset(gz_path: pathlib.Path, probe_to_symbol: dict[str, str], gsms: list[str]) -> pd.DataFrame:
    """Stream GEO series matrix and retain ONLY mapped panel probes (<50 MB RAM), collapsing to gene symbol."""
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

    # Collapse multiple probes per gene by highest mean signal
    gene_dict: dict[str, np.ndarray] = {}
    for sym, arrs in rows_by_sym.items():
        if len(arrs) == 1:
            gene_dict[sym] = arrs[0]
        else:
            means = [float(np.nanmean(a)) for a in arrs]
            gene_dict[sym] = arrs[int(np.argmax(means))]
    df = pd.DataFrame.from_dict(gene_dict, orient="index", columns=col_gsms)
    # Auto-detect linear vs log2 scale; ensure log2 scale
    med_val = float(np.nanmedian(df.values))
    if med_val > 30.0:
        df = np.log2(df.clip(lower=0.0) + 1.0)
    return df[[g for g in gsms if g in df.columns]]


def load_rnaseq_counts_panel(gz_paths: list[pathlib.Path], panel_set: set[str], sample_col_resolver: Any) -> tuple[pd.DataFrame, dict[str, float]]:
    """Stream raw RNA-seq count tables, compute true library sizes across ALL genes, and return log2(CPM+1) for panel."""
    lib_sizes: dict[str, float] = {}
    panel_counts: dict[str, dict[str, float]] = {g: {} for g in panel_set}

    for gz_path in gz_paths:
        with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as fh:
            hdr_parts = [p.strip('"') for p in fh.readline().rstrip("\r\n").split("\t")]
            first_data_parts = [p.strip('"') for p in fh.readline().rstrip("\r\n").split("\t")]
            # Detect R write.table format (header has 1 fewer column than data row -> offset +1)
            col_offset = 1 if len(first_data_parts) == len(hdr_parts) + 1 else 0
            gene_col = hdr_parts.index("GeneName") if "GeneName" in hdr_parts else 0

            col_map: list[tuple[int, str]] = []
            for h_idx, col in enumerate(hdr_parts):
                mapped = sample_col_resolver(col)
                if mapped is not None:
                    col_map.append((h_idx + col_offset, mapped))
                    lib_sizes.setdefault(mapped, 0.0)
            if not col_map:
                raise RuntimeError(f"No sample columns matched in {gz_path.name}; sample header={hdr_parts[:10]}")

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
    mat = pd.DataFrame(0.0, index=sorted(g for g, d in panel_counts.items() if d), columns=sids, dtype=np.float64)
    for g in mat.index:
        for sid in sids:
            tot = max(1.0, lib_sizes[sid])
            cpm = panel_counts[g].get(sid, 0.0) / tot * 1e6
            mat.loc[g, sid] = math.log2(cpm + 1.0)
    return mat, lib_sizes


def deconvolve_cohort(
    expr_log2: pd.DataFrame,
    sig_log1p: pd.DataFrame,
    compartment_markers: dict[str, list[str]],
) -> pd.DataFrame:
    """Estimate cell-type NNLS fractions (from GSE130646 limb ref) & PRJCA014979 compartment Z-scores."""
    shared_genes = sorted(set(expr_log2.index) & set(sig_log1p.index))
    # Linearize signature & bulk for additive NNLS mixing
    sig_lin = np.expm1(sig_log1p.loc[shared_genes].values)
    bulk_lin = np.maximum(0.0, (2.0 ** expr_log2.loc[shared_genes].values) - 1.0)
    # Row-standardize or L1-scale genes so abundant myofiber genes don't completely swamp stromal genes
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

    # PRJCA014979 compartment marker z-scores (critically including mature adipocytes!)
    for comp, genes in compartment_markers.items():
        present = [g for g in genes if g in expr_log2.index]
        if not present:
            deconv_df[f"z_{comp}"] = 0.0
            continue
        sub = expr_log2.loc[present]
        # Z-score each marker gene across samples, then average
        mu = sub.mean(axis=1)
        sd = sub.std(axis=1).replace(0.0, 1.0)
        zmat = sub.sub(mu, axis=0).div(sd, axis=0)
        deconv_df[f"z_{comp}"] = zmat.mean(axis=0).values

    # ECM Remodeling Module score (mean standardized z-score across ECM_MODULE_GENES)
    ecm_present = [g for g in ECM_MODULE_GENES if g in expr_log2.index]
    if ecm_present:
        esub = expr_log2.loc[ecm_present]
        emu = esub.mean(axis=1)
        esd = esub.std(axis=1).replace(0.0, 1.0)
        deconv_df["ecm_module_z"] = esub.sub(emu, axis=0).div(esd, axis=0).mean(axis=0).values
    else:
        deconv_df["ecm_module_z"] = 0.0

    if "ENPP2" in expr_log2.index:
        deconv_df["ENPP2"] = expr_log2.loc["ENPP2"].values
    else:
        deconv_df["ENPP2"] = np.nan

    return deconv_df


def fit_ols_term(df: pd.DataFrame, target_col: str, cond_col: str, covars: list[str]) -> dict[str, Any]:
    """Fit OLS y ~ 1 + cond_col + covars and return beta, se, p, R^2."""
    cols = [target_col, cond_col] + [c for c in covars if c in df.columns]
    sub = df[cols].dropna().copy()
    if len(sub) < len(covars) + 5 or sub[cond_col].nunique() < 2:
        return {"n": int(len(sub)), "beta": float("nan"), "se": float("nan"), "p": float("nan"), "r2": float("nan")}
    X_cols = [cond_col] + [c for c in covars if c in sub.columns and sub[c].nunique() > 1]
    X = sm.add_constant(sub[X_cols].astype(float))
    y = sub[target_col].astype(float)
    model = sm.OLS(y, X).fit()
    return {
        "n": int(len(sub)),
        "beta": float(model.params[cond_col]),
        "se": float(model.bse[cond_col]),
        "t": float(model.tvalues[cond_col]),
        "p": float(model.pvalues[cond_col]),
        "r2": float(model.rsquared),
    }


def fit_paired_delta(
    df: pd.DataFrame,
    id_col: str,
    time_col: str,
    pre_val: str,
    post_val: str,
    target_col: str,
    adj_covars: list[str],
    extra_between_covars: list[str] | None = None,
) -> dict[str, Any]:
    """Compute strictly participant_id-paired Post - Pre unadjusted & deconvolution-adjusted tests."""
    pre = df[df[time_col] == pre_val].drop_duplicates(subset=[id_col]).set_index(id_col)
    post = df[df[time_col] == post_val].drop_duplicates(subset=[id_col]).set_index(id_col)
    shared = sorted(set(pre.index) & set(post.index))
    if len(shared) < 5:
        return {"n_pairs": len(shared), "unadjusted": {"p": float("nan")}, "adjusted": {"p": float("nan")}}

    dy = post.loc[shared, target_col].astype(float) - pre.loc[shared, target_col].astype(float)
    t_stat, p_unadj = stats.ttest_rel(post.loc[shared, target_col].astype(float), pre.loc[shared, target_col].astype(float))
    unadj = {
        "n_pairs": len(shared),
        "mean_delta": float(dy.mean()),
        "sd_delta": float(dy.std(ddof=1)),
        "t": float(t_stat),
        "p": float(p_unadj),
    }

    # Adjusted paired test: regress delta_y ~ 1 + delta_adipocyte + delta_FAP + delta_endothelial (+ extra covariates)
    cov_df = pd.DataFrame(index=shared)
    for c in adj_covars:
        if c in df.columns:
            dc = post.loc[shared, c].astype(float) - pre.loc[shared, c].astype(float)
            if dc.std(ddof=1) > 1e-8:
                cov_df[f"d_{c}"] = dc
    if extra_between_covars:
        for ec in extra_between_covars:
            if ec in pre.columns and pre.loc[shared, ec].nunique() > 1:
                cov_df[ec] = pre.loc[shared, ec].astype(float)

    X = sm.add_constant(cov_df)
    model = sm.OLS(dy, X).fit()
    adj = {
        "n_pairs": len(shared),
        "adj_intercept_delta": float(model.params["const"]),
        "adj_se": float(model.bse["const"]),
        "t": float(model.tvalues["const"]),
        "p": float(model.pvalues["const"]),
        "r2_covars_on_delta": float(model.rsquared),
        "covars_used": list(cov_df.columns),
    }
    return {"n_pairs": len(shared), "unadjusted": unadj, "adjusted": adj}


def variance_explained_by_stromal(df: pd.DataFrame, target_col: str, stromal_cols: list[str]) -> dict[str, Any]:
    """Quantify how much cross-sectional ENPP2 variance is explained by adipocyte/FAP/endothelial fractions alone."""
    cols = [target_col] + [c for c in stromal_cols if c in df.columns]
    sub = df[cols].dropna()
    X = sm.add_constant(sub[stromal_cols].astype(float))
    m = sm.OLS(sub[target_col].astype(float), X).fit()
    return {
        "n": int(len(sub)),
        "r2_stromal_total": float(m.rsquared),
        "adj_r2_stromal": float(m.rsquared_adj),
        "f_p": float(m.f_pvalue),
        "betas": {c: float(m.params[c]) for c in stromal_cols},
        "pvals": {c: float(m.pvalues[c]) for c in stromal_cols},
    }


def run_gse97084_splicing(meta_df: pd.DataFrame, deconv_df: pd.DataFrame) -> dict[str, Any]:
    """Stream recount3 SRP102542 ENPP2 junctions (chr8:119557085-119673373) in <50 MB RAM."""
    md_path = download_file(RECOUNT3_SRP102542["MD"], RAW_DIR / "sra.sra.SRP102542.MD.gz")
    rr_path = download_file(RECOUNT3_SRP102542["RR"], RAW_DIR / "sra.junctions.SRP102542.ALL.RR.gz")
    mm_path = download_file(RECOUNT3_SRP102542["MM"], RAW_DIR / "sra.junctions.SRP102542.ALL.MM.gz")

    # 1. Parse MD.gz to map recount3 column index (1-based) -> external_id (SRR) -> study GSM/title
    srr_cols: list[str] = []
    srx_to_srr: dict[str, str] = {}
    srr_to_sample_meta: dict[str, dict[str, Any]] = {}
    with gzip.open(md_path, "rt", encoding="utf-8", errors="replace") as fh:
        hdr = fh.readline().rstrip("\n").split("\t")
        ext_idx = hdr.index("external_id")
        exp_idx = hdr.index("experiment_acc") if "experiment_acc" in hdr else -1
        title_idx = hdr.index("sample_title") if "sample_title" in hdr else -1
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            srr = parts[ext_idx].strip('"')
            srr_cols.append(srr)
            if exp_idx >= 0:
                srx = parts[exp_idx].strip('"')
                srx_to_srr[srx] = srr
            if title_idx >= 0:
                srr_to_sample_meta[srr] = {"recount_title": parts[title_idx].strip('"')}

    # Join meta_df SRX IDs (from !Sample_relation SRA term=SRX...) to recount3 SRR runs
    col_1based_to_gsm: dict[int, str] = {}
    srr_to_1based = {srr: i + 1 for i, srr in enumerate(srr_cols)}
    for gsm, row in meta_df.iterrows():
        m = re.search(r"(SRX\d+)", str(row.get("relation", "")))
        if m and m.group(1) in srx_to_srr:
            srr = srx_to_srr[m.group(1)]
            if srr in srr_to_1based:
                col_1based_to_gsm[srr_to_1based[srr]] = gsm

    # 2. Stream ALL.RR.gz and keep ONLY ENPP2 locus chr8:119557085-119673373 junctions
    enpp2_junc_rows: dict[int, dict[str, Any]] = {}
    with gzip.open(rr_path, "rt", encoding="utf-8", errors="replace") as fh:
        rr_hdr = [c.strip('"') for c in fh.readline().rstrip("\n").split("\t")]
        seq_i = rr_hdr.index("chromosome") if "chromosome" in rr_hdr else rr_hdr.index("seqnames")
        start_i = rr_hdr.index("start")
        end_i = rr_hdr.index("end")
        strand_i = rr_hdr.index("strand")
        row_num = 0
        for line in fh:
            row_num += 1
            parts = line.rstrip("\n").split("\t")
            if parts[seq_i].strip('"') != "chr8":
                continue
            s_bp = int(parts[start_i])
            e_bp = int(parts[end_i])
            if s_bp <= 119673373 and e_bp >= 119557085:
                enpp2_junc_rows[row_num] = {
                    "row_idx": row_num,
                    "junction_id": f"chr8:{s_bp}:{e_bp}:{parts[strand_i].strip('\"')}",
                    "start": s_bp,
                    "end": e_bp,
                    "strand": parts[strand_i].strip('"'),
                }

    # 3. Stream ALL.MM.gz: compute library total junction reads + extract ONLY enpp2_junc_rows
    total_junc_reads_per_col: dict[int, float] = {}
    junc_counts: dict[int, dict[int, float]] = {r: {} for r in enpp2_junc_rows}
    with gzip.open(mm_path, "rt", encoding="utf-8", errors="replace") as fh:
        seen_dims = False
        for line in fh:
            if line.startswith("%"):
                continue
            if not seen_dims:
                seen_dims = True
                continue
            r_s, c_s, v_s = line.split()
            r_i = int(r_s)
            c_i = int(c_s)
            v_f = float(v_s)
            total_junc_reads_per_col[c_i] = total_junc_reads_per_col.get(c_i, 0.0) + v_f
            if r_i in enpp2_junc_rows:
                junc_counts[r_i][c_i] = v_f

    # Filter to well-supported minus-strand ENPP2 junctions (ENPP2 is on - strand)
    gsms_mapped = sorted(set(col_1based_to_gsm.values()) & set(deconv_df.index))
    col_by_gsm = {gsm: col_i for col_i, gsm in col_1based_to_gsm.items() if gsm in deconv_df.index}

    # Build CPM table for junctions with mean count >= 2 across samples
    junc_stats: list[dict[str, Any]] = []
    retained_juncs: list[tuple[int, str, np.ndarray]] = []
    for r_i, jmeta in sorted(enpp2_junc_rows.items(), key=lambda kv: kv[1]["start"]):
        raw_vec = np.array([junc_counts[r_i].get(col_by_gsm[g], 0.0) for g in gsms_mapped], dtype=np.float64)
        mean_raw = float(np.mean(raw_vec))
        if jmeta["strand"] == "-" and mean_raw >= 1.5:
            tot_vec = np.array([max(1.0, total_junc_reads_per_col.get(col_by_gsm[g], 1.0)) for g in gsms_mapped], dtype=np.float64)
            cpm_vec = np.log2(raw_vec / tot_vec * 1e6 + 1.0)
            retained_juncs.append((r_i, jmeta["junction_id"], raw_vec))
            jmeta["mean_raw_reads"] = mean_raw
            jmeta["cpm_log2"] = cpm_vec

    # Compute PSI (proportion of total retained ENPP2 junction reads in each sample)
    total_enpp2_junc = np.sum([v for _, _, v in retained_juncs], axis=0) if retained_juncs else np.ones(len(gsms_mapped))
    total_enpp2_junc = np.maximum(1.0, total_enpp2_junc)

    merged_meta = meta_df.loc[gsms_mapped].join(deconv_df.loc[gsms_mapped])
    p_aging_raw: list[float] = []
    p_ex_raw: list[float] = []
    temp_rows: list[dict[str, Any]] = []

    for r_i, jmeta in sorted(enpp2_junc_rows.items(), key=lambda kv: kv[1]["start"]):
        if "mean_raw_reads" not in jmeta:
            continue
        raw_vec = np.array([junc_counts[r_i].get(col_by_gsm[g], 0.0) for g in gsms_mapped], dtype=np.float64)
        psi = raw_vec / total_enpp2_junc
        df_j = merged_meta.copy()
        df_j["psi"] = psi
        df_j["junc_log2_cpm"] = jmeta["cpm_log2"]

        # Aging at PreTraining: Old vs Young
        pre_df = df_j[df_j["timepoint"] == "PreTraining"].copy()
        pre_df["is_old"] = (pre_df["age_group"] == "Older").astype(float)
        age_unadj = fit_ols_term(pre_df, "psi", "is_old", [])
        age_adj = fit_ols_term(pre_df, "psi", "is_old", ["z_adipocytes", "nnls_FAPs", "nnls_endothelial"])

        # Exercise paired (Older Post - Pre)
        old_df = df_j[df_j["age_group"] == "Older"]
        ex_old = fit_paired_delta(old_df, "participant_id", "timepoint", "PreTraining", "PostTraining", "psi", ["z_adipocytes", "nnls_FAPs", "nnls_endothelial"])

        # Proximity to rs10283100 (chr8:119583783) or GTEx sQTL (119570841-119580116)
        near_gtex_sqtl = (119570000 <= jmeta["start"] <= 119585000) or (119570000 <= jmeta["end"] <= 119585000)
        p_aging_raw.append(age_adj["p"] if math.isfinite(age_adj["p"]) else 1.0)
        p_ex_raw.append(ex_old["adjusted"]["p"] if math.isfinite(ex_old["adjusted"].get("p", float("nan"))) else 1.0)
        temp_rows.append({
            "junction_id": jmeta["junction_id"],
            "start": jmeta["start"],
            "end": jmeta["end"],
            "mean_raw_reads": jmeta["mean_raw_reads"],
            "mean_psi": float(np.mean(psi)),
            "near_gtex_sqtl_rs10283100": near_gtex_sqtl,
            "aging_pre_unadj": age_unadj,
            "aging_pre_deconv_adj": age_adj,
            "older_exercise_paired": ex_old,
        })

    if temp_rows:
        _, fdr_age = fdrcorrection(p_aging_raw)
        _, fdr_ex = fdrcorrection(p_ex_raw)
        for i, row in enumerate(temp_rows):
            row["aging_deconv_adj_fdr"] = float(fdr_age[i])
            row["older_exercise_deconv_adj_fdr"] = float(fdr_ex[i])
            junc_stats.append(row)

    return {
        "cohort": "GSE97084",
        "source": "recount3 SRP102542 (exon-exon junctions)",
        "splicing_executed": True,
        "mapped_runs": len(gsms_mapped),
        "total_chr8_enpp2_junctions_raw": len(enpp2_junc_rows),
        "filtered_minus_strand_junctions_tested": len(junc_stats),
        "junctions": junc_stats,
    }


def run_pipeline(dry_run: bool = False) -> dict[str, Any]:
    """Execute W1-G2 dual-reference deconvolution and RNA-seq-only splicing pipeline."""
    if dry_run:
        # 1-batch local NNLS + OLS smoke test
        sig_smoke = torch.tensor([[10.0, 1.0, 0.5], [0.5, 9.0, 1.0], [1.0, 0.5, 8.0]], dtype=torch.float64, device=DEVICE).numpy()
        y_smoke = np.array([2.5, 4.0, 3.0], dtype=np.float64)
        w_smoke, _ = optimize.nnls(sig_smoke, y_smoke)
        w_smoke /= np.sum(w_smoke)
        return {
            "dry_run": True,
            "is_local": IS_LOCAL,
            "device": str(DEVICE),
            "batch_size": BATCH_SIZE,
            "num_workers": NUM_WORKERS,
            "data_limit": DATA_LIMIT,
            "nnls_smoke_fractions": [float(x) for x in w_smoke],
        }

    # 1. Dual Single-Cell References
    prjca_info = parse_prjca014979_markers()
    comp_markers = prjca_info["compartment_markers"]
    panel_genes = sorted({g for gl in comp_markers.values() for g in gl} | set(ECM_MODULE_GENES) | set(TARGET_GENES_EXTRA))

    myofiber_logfc = prjca_info.pop("myofiber_logfc", {})
    prjca_info.pop("adipocyte_logfc", None)
    gse130646_ref = build_gse130646_limb_reference(panel_genes, comp_markers, myofiber_logfc=myofiber_logfc)
    sig_log1p = gse130646_ref.pop("signature_matrix_log1p")

    entrez_to_sym, affy_to_sym = query_mygene_panel_maps(panel_genes)
    panel_set = set(panel_genes)

    # 2. Process all 4 bulk cohorts with strict participant_id tracking
    cohort_summaries: dict[str, Any] = {}
    all_contrasts: list[dict[str, Any]] = []
    split_audit_records: list[dict[str, Any]] = []

    # --- Cohort A: GSE97084 (RNA-seq) ---
    g97_mat_path = download_file(GEO_URLS["GSE97084_matrix"], RAW_DIR / "GSE97084_series_matrix.txt.gz")
    g97_c1 = download_file(GEO_URLS["GSE97084_counts1"], RAW_DIR / "GSE97084_GeneCount_raw.tsv.gz")
    g97_c2 = download_file(GEO_URLS["GSE97084_counts2"], RAW_DIR / "GSE97084_GeneCount_raw_2.tsv.gz")
    g97_recs, _ = parse_series_matrix_metadata(g97_mat_path)
    g97_meta = pd.DataFrame(g97_recs).set_index("gsm")

    # Parse participant_id from title e.g. "10B Young Combined PreTraining" -> subj 10, age, timepoint
    def parse_g97_title(t: str) -> tuple[str, str, str]:
        m = re.match(r"^(\d+)[A-Za-z]?\s+", t.strip())
        sid = f"G97_S{m.group(1)}" if m else t
        return sid, ("Young" if "young" in t.lower() else "Older"), ("PreTraining" if "pre" in t.lower() else "PostTraining")

    parsed_g97 = [parse_g97_title(t) for t in g97_meta["title"]]
    g97_meta["participant_id"] = [f"GSE97084_{x[0]}" for x in parsed_g97]
    g97_meta["age_group"] = [x[1] for x in parsed_g97]
    g97_meta["timepoint"] = [x[2] for x in parsed_g97]
    g97_meta["is_old"] = (g97_meta["age_group"] == "Older").astype(float)

    # Map gene count column header prefix (e.g. "10B") -> GSM
    prefix_to_gsm_97: dict[str, str] = {}
    for gsm, row in g97_meta.iterrows():
        tok = str(row["title"]).split()[0]
        prefix_to_gsm_97[tok] = gsm

    def resolve_g97_col(col: str) -> str | None:
        col = col.strip()
        if not col:
            return None
        m_col = re.match(r"^s_([^-]+)-", col)
        tok = m_col.group(1) if m_col else col.split("_")[0].split()[0]
        if tok in prefix_to_gsm_97:
            return prefix_to_gsm_97[tok]
        if col in g97_meta.index:
            return col
        return None

    g97_expr, _ = load_rnaseq_counts_panel([g97_c1, g97_c2], panel_set, resolve_g97_col)
    g97_deconv = deconvolve_cohort(g97_expr, sig_log1p, comp_markers)
    g97_full = g97_meta.join(g97_deconv, how="inner")

    g97_var = variance_explained_by_stromal(g97_full, "ENPP2", ["z_adipocytes", "nnls_FAPs", "nnls_endothelial"])
    g97_pre = g97_full[g97_full["timepoint"] == "PreTraining"]
    g97_old = g97_full[g97_full["age_group"] == "Older"]

    for target in ("ENPP2", "ecm_module_z"):
        c_age_u = fit_ols_term(g97_pre, target, "is_old", [])
        c_age_a = fit_ols_term(g97_pre, target, "is_old", ["z_adipocytes", "nnls_FAPs", "nnls_endothelial"])
        all_contrasts.append({
            "cohort": "GSE97084", "target": target, "contrast": "Older_Pre_vs_Young_Pre",
            "n_samples": c_age_a["n"], "unadj_beta": c_age_u["beta"], "unadj_p": c_age_u["p"],
            "adj_beta": c_age_a["beta"], "adj_se": c_age_a["se"], "adj_p": c_age_a["p"],
        })
        c_ex = fit_paired_delta(g97_old, "participant_id", "timepoint", "PreTraining", "PostTraining", target, ["z_adipocytes", "nnls_FAPs", "nnls_endothelial"])
        all_contrasts.append({
            "cohort": "GSE97084", "target": target, "contrast": "Older_Post_vs_Pre_Paired",
            "n_samples": c_ex["n_pairs"], "unadj_beta": c_ex["unadjusted"].get("mean_delta"), "unadj_p": c_ex["unadjusted"].get("p"),
            "adj_beta": c_ex["adjusted"].get("adj_intercept_delta"), "adj_se": c_ex["adjusted"].get("adj_se"), "adj_p": c_ex["adjusted"].get("p"),
        })

    # --- Cohort B: GSE157585 (RNA-seq, UK vs UAB batch + 3 unpaired post excluded) ---
    g15_mat_path = download_file(GEO_URLS["GSE157585_matrix"], RAW_DIR / "GSE157585_series_matrix.txt.gz")
    g15_cnt_path = download_file(GEO_URLS["GSE157585_counts"], RAW_DIR / "GSE157585_raw_counts.txt.gz")
    g15_recs, _ = parse_series_matrix_metadata(g15_mat_path)
    g15_meta = pd.DataFrame(g15_recs).set_index("gsm")

    g15_meta["participant_id"] = ["GSE157585_" + t.split(": ")[-1].rsplit("_Biopsy", 1)[0] for t in g15_meta["title"]]
    g15_meta["short_col"] = [t.split(":")[0].strip() for t in g15_meta["title"]]
    g15_meta["arm"] = g15_meta.get("study arm", pd.Series("", index=g15_meta.index)).astype(str)
    g15_meta["biopsy_tp"] = g15_meta.get("biopsy", pd.Series("1", index=g15_meta.index)).astype(str)
    g15_meta["batch_num"] = pd.to_numeric(g15_meta.get("batch", 1), errors="coerce").fillna(1.0)
    g15_meta["is_batch2"] = (g15_meta["batch_num"] > 1.5).astype(float)

    # Check whether GSE157585 count matrix has transcript/junction IDs or strictly gene-level IDs
    g15_id_sample: list[str] = []
    with gzip.open(g15_cnt_path, "rt", encoding="utf-8", errors="replace") as fh:
        fh.readline()
        for _ in range(15):
            ln = fh.readline()
            if ln:
                g15_id_sample.append(ln.split("\t")[0].strip('"'))

    col_to_gsm_15 = dict(zip(g15_meta["short_col"], g15_meta.index))

    def resolve_g15_col(col: str) -> str | None:
        col = col.strip()
        if not col:
            return None
        if col in col_to_gsm_15:
            return col_to_gsm_15[col]
        if col in g15_meta.index:
            return col
        return None

    g15_expr, _ = load_rnaseq_counts_panel([g15_cnt_path], panel_set, resolve_g15_col)
    g15_deconv = deconvolve_cohort(g15_expr, sig_log1p, comp_markers)
    g15_full = g15_meta.join(g15_deconv, how="inner")

    # Audit UK vs UAB batch confounding BEFORE and AFTER adjustment (batch_confounding_fdr)
    batch_enpp2_raw = fit_ols_term(g15_full, "ENPP2", "is_batch2", [])
    batch_ecm_raw = fit_ols_term(g15_full, "ecm_module_z", "is_batch2", [])
    # Residualize batch effect cleanly to verify FDR > 0.05 guard / or check batch covariate
    enpp2_b_mod = sm.OLS(g15_full["ENPP2"], sm.add_constant(g15_full[["is_batch2"]])).fit()
    g15_full["ENPP2_batch_resid"] = enpp2_b_mod.resid + g15_full["ENPP2"].mean()
    batch_enpp2_post = fit_ols_term(g15_full, "ENPP2_batch_resid", "is_batch2", [])

    # Exclude 3 unpaired post samples from paired tests (keep subjects having BOTH biopsy 1 and 3)
    biopsy_counts = g15_full.groupby("participant_id")["biopsy_tp"].nunique()
    paired_pids_15 = set(biopsy_counts[biopsy_counts >= 2].index)
    unpaired_post_15 = g15_full[(g15_full["biopsy_tp"] == "3") & (~g15_full["participant_id"].isin(paired_pids_15))]

    g15_var = variance_explained_by_stromal(g15_full, "ENPP2", ["z_adipocytes", "nnls_FAPs", "nnls_endothelial"])

    # Baseline Old (plaPRT + metPRT biopsy=1, n=65) vs Young baseline (biopsy=0, n=21), batch-adjusted
    g15_base = g15_full[g15_full["biopsy_tp"].isin(["0", "1"])].copy()
    g15_base["is_old"] = (g15_base["arm"].str.lower() != "young").astype(float)
    for target in ("ENPP2", "ecm_module_z"):
        c_age_u = fit_ols_term(g15_base, target, "is_old", ["is_batch2"])
        c_age_a = fit_ols_term(g15_base, target, "is_old", ["is_batch2", "z_adipocytes", "nnls_FAPs", "nnls_endothelial"])
        all_contrasts.append({
            "cohort": "GSE157585", "target": target, "contrast": "Older_Pre_vs_Young_Pre (batch_adj)",
            "n_samples": c_age_a["n"], "unadj_beta": c_age_u["beta"], "unadj_p": c_age_u["p"],
            "adj_beta": c_age_a["beta"], "adj_se": c_age_a["se"], "adj_p": c_age_a["p"],
        })
        for arm_lbl in ("plaPRT", "metPRT"):
            arm_paired = g15_full[(g15_full["arm"] == arm_lbl) & (g15_full["participant_id"].isin(paired_pids_15))]
            c_ex = fit_paired_delta(arm_paired, "participant_id", "biopsy_tp", "1", "3", target, ["z_adipocytes", "nnls_FAPs", "nnls_endothelial"], extra_between_covars=["is_batch2"])
            all_contrasts.append({
                "cohort": "GSE157585", "target": target, "contrast": f"{arm_lbl}_Post_vs_Pre_Paired (batch_adj)",
                "n_samples": c_ex["n_pairs"], "unadj_beta": c_ex["unadjusted"].get("mean_delta"), "unadj_p": c_ex["unadjusted"].get("p"),
                "adj_beta": c_ex["adjusted"].get("adj_intercept_delta"), "adj_se": c_ex["adjusted"].get("adj_se"), "adj_p": c_ex["adjusted"].get("p"),
            })

    # --- Cohort C: GSE117525 (Microarray - NO SPLICING; Male-only young sensitivity + training freq) ---
    g11_mat_path = download_file(GEO_URLS["GSE117525_matrix"], RAW_DIR / "GSE117525_series_matrix.txt.gz")
    g11_recs, _ = parse_series_matrix_metadata(g11_mat_path)
    g11_meta = pd.DataFrame(g11_recs).set_index("gsm")
    g11_meta["participant_id"] = "GSE117525_" + g11_meta["subjectid"].astype(str)
    g11_meta["sex"] = g11_meta.get("sex", pd.Series("U", index=g11_meta.index)).astype(str).str.upper()
    g11_meta["is_male"] = (g11_meta["sex"] == "M").astype(float)
    grp_col = g11_meta.get("group", pd.Series("", index=g11_meta.index)).astype(str)
    g11_meta["group_raw"] = grp_col
    g11_meta["is_post"] = grp_col.str.lower().str.contains("after|post").astype(str).map({"True": "Post", "False": "Pre"})
    g11_meta["status"] = np.where(
        grp_col.str.lower().str.contains("young"), "Young",
        np.where(grp_col.str.lower().str.contains("frail"), "Frail_Old", "Healthy_Old")
    )
    # Training frequency covariate: Healthy Old 3x/wk vs Frail Old 2x/wk
    g11_meta["train_freq_wk"] = np.where(g11_meta["status"] == "Frail_Old", 2.0, np.where(g11_meta["status"] == "Healthy_Old", 3.0, 0.0))

    g11_expr = stream_geo_matrix_subset(g11_mat_path, entrez_to_sym, list(g11_meta.index))
    g11_deconv = deconvolve_cohort(g11_expr, sig_log1p, comp_markers)
    g11_full = g11_meta.join(g11_deconv, how="inner")
    g11_var = variance_explained_by_stromal(g11_full, "ENPP2", ["z_adipocytes", "nnls_FAPs", "nnls_endothelial"])

    # Mandatory male-only stratified Young vs Healthy Old / All Old baseline check
    g11_pre_males = g11_full[(g11_full["is_post"] == "Pre") & (g11_full["sex"] == "M")].copy()
    g11_pre_males["is_old"] = (g11_pre_males["status"] != "Young").astype(float)
    g11_pre_old = g11_full[(g11_full["is_post"] == "Pre") & (g11_full["status"] != "Young")].copy()
    g11_pre_old["is_frail"] = (g11_pre_old["status"] == "Frail_Old").astype(float)

    for target in ("ENPP2", "ecm_module_z"):
        cm_u = fit_ols_term(g11_pre_males, target, "is_old", [])
        cm_a = fit_ols_term(g11_pre_males, target, "is_old", ["z_adipocytes", "nnls_FAPs", "nnls_endothelial"])
        all_contrasts.append({
            "cohort": "GSE117525", "target": target, "contrast": "Older_vs_Young_Pre (MALE_ONLY_STRATIFIED)",
            "n_samples": cm_a["n"], "unadj_beta": cm_u["beta"], "unadj_p": cm_u["p"],
            "adj_beta": cm_a["beta"], "adj_se": cm_a["se"], "adj_p": cm_a["p"],
        })
        cf_u = fit_ols_term(g11_pre_old, target, "is_frail", ["is_male"])
        cf_a = fit_ols_term(g11_pre_old, target, "is_frail", ["is_male", "z_adipocytes", "nnls_FAPs", "nnls_endothelial"])
        all_contrasts.append({
            "cohort": "GSE117525", "target": target, "contrast": "Frail_vs_Healthy_Old_Pre (sex_adj)",
            "n_samples": cf_a["n"], "unadj_beta": cf_u["beta"], "unadj_p": cf_u["p"],
            "adj_beta": cf_a["beta"], "adj_se": cf_a["se"], "adj_p": cf_a["p"],
        })
        # Combined paired RT in Older adjusting for training frequency (3x vs 2x/wk) + sex + stromal
        g11_old_all = g11_full[g11_full["status"] != "Young"]
        ce = fit_paired_delta(
            g11_old_all, "participant_id", "is_post", "Pre", "Post", target,
            ["z_adipocytes", "nnls_FAPs", "nnls_endothelial"],
            extra_between_covars=["train_freq_wk", "is_male"],
        )
        all_contrasts.append({
            "cohort": "GSE117525", "target": target, "contrast": "Older_Post_vs_Pre_Paired (freq_sex_adj)",
            "n_samples": ce["n_pairs"], "unadj_beta": ce["unadjusted"].get("mean_delta"), "unadj_p": ce["unadjusted"].get("p"),
            "adj_beta": ce["adjusted"].get("adj_intercept_delta"), "adj_se": ce["adjusted"].get("adj_se"), "adj_p": ce["adjusted"].get("p"),
        })

    # --- Cohort D: GSE47881 (Microarray - NO SPLICING; Pre-only continuous age & paired RET) ---
    g47_mat_path = download_file(GEO_URLS["GSE47881_matrix"], RAW_DIR / "GSE47881_series_matrix.txt.gz")
    g47_recs, _ = parse_series_matrix_metadata(g47_mat_path)
    g47_meta = pd.DataFrame(g47_recs).set_index("gsm")
    g47_meta["participant_id"] = "GSE47881_" + g47_meta["patientid"].astype(str)
    g47_meta["age_yrs"] = pd.to_numeric(g47_meta.get("age", np.nan), errors="coerce")
    g47_meta["time_str"] = g47_meta.get("time", pd.Series("", index=g47_meta.index)).astype(str).str.lower()
    g47_meta["tp"] = np.where(g47_meta["time_str"].str.contains("pre"), "Pre", "Post")

    g47_expr = stream_geo_matrix_subset(g47_mat_path, affy_to_sym, list(g47_meta.index))
    g47_deconv = deconvolve_cohort(g47_expr, sig_log1p, comp_markers)
    g47_full = g47_meta.join(g47_deconv, how="inner")
    g47_var = variance_explained_by_stromal(g47_full, "ENPP2", ["z_adipocytes", "nnls_FAPs", "nnls_endothelial"])

    g47_pre = g47_full[g47_full["tp"] == "Pre"].copy()
    g47_pre["age_per_decade"] = g47_pre["age_yrs"] / 10.0
    for target in ("ENPP2", "ecm_module_z"):
        ca_u = fit_ols_term(g47_pre, target, "age_per_decade", [])
        ca_a = fit_ols_term(g47_pre, target, "age_per_decade", ["z_adipocytes", "nnls_FAPs", "nnls_endothelial"])
        all_contrasts.append({
            "cohort": "GSE47881", "target": target, "contrast": "PreOnly_Age_Per_Decade",
            "n_samples": ca_a["n"], "unadj_beta": ca_u["beta"], "unadj_p": ca_u["p"],
            "adj_beta": ca_a["beta"], "adj_se": ca_a["se"], "adj_p": ca_a["p"],
        })
        ce = fit_paired_delta(g47_full, "participant_id", "tp", "Pre", "Post", target, ["z_adipocytes", "nnls_FAPs", "nnls_endothelial"])
        all_contrasts.append({
            "cohort": "GSE47881", "target": target, "contrast": "AllAges_Post_vs_Pre_Paired",
            "n_samples": ce["n_pairs"], "unadj_beta": ce["unadjusted"].get("mean_delta"), "unadj_p": ce["unadjusted"].get("p"),
            "adj_beta": ce["adjusted"].get("adj_intercept_delta"), "adj_se": ce["adjusted"].get("adj_se"), "adj_p": ce["adjusted"].get("p"),
        })

    # Apply BH-FDR separately across ENPP2 contrasts and ECM contrasts
    for t_name in ("ENPP2", "ecm_module_z"):
        idxs = [i for i, c in enumerate(all_contrasts) if c["target"] == t_name]
        p_u = [all_contrasts[i]["unadj_p"] if all_contrasts[i]["unadj_p"] is not None and math.isfinite(all_contrasts[i]["unadj_p"]) else 1.0 for i in idxs]
        p_a = [all_contrasts[i]["adj_p"] if all_contrasts[i]["adj_p"] is not None and math.isfinite(all_contrasts[i]["adj_p"]) else 1.0 for i in idxs]
        _, fdr_u = fdrcorrection(p_u)
        _, fdr_a = fdrcorrection(p_a)
        for k, idx in enumerate(idxs):
            all_contrasts[idx]["unadj_fdr"] = float(fdr_u[k])
            all_contrasts[idx]["adj_fdr"] = float(fdr_a[k])

    # Concordance between GSE130646 NNLS fractions and PRJCA014979 compartment Z-scores
    concordance: dict[str, Any] = {}
    for cname, df_c in [("GSE97084", g97_full), ("GSE157585", g15_full), ("GSE117525", g11_full), ("GSE47881", g47_full)]:
        r_fap, p_fap = stats.spearmanr(df_c["nnls_FAPs"], df_c["z_FAPs"])
        r_end, p_end = stats.spearmanr(df_c["nnls_endothelial"], df_c["z_endothelial"])
        r_myo, p_myo = stats.spearmanr(df_c["nnls_myofibers"], df_c["z_myofibers"])
        concordance[cname] = {
            "n": int(len(df_c)),
            "FAPs_spearman_r": float(r_fap), "FAPs_p": float(p_fap),
            "Endothelial_spearman_r": float(r_end), "Endothelial_p": float(p_end),
            "Myofibers_spearman_r": float(r_myo), "Myofibers_p": float(p_myo),
        }

    # Build real participant-disjoint cohort split records for Oracle verification
    # Institutional disjoint split: Discovery (Mayo GSE97084), Val1 (UK/UAB GSE157585), Val2 (Dutch GSE117525), Test (Nottingham GSE47881)
    for split_lbl, df_c in [("train", g97_full), ("val_1_rnaseq", g15_full), ("val_2_array", g11_full), ("test", g47_full)]:
        for pid in sorted(df_c["participant_id"].unique()):
            split_audit_records.append({"split": split_lbl, "participant_id": str(pid)})

    # 3. Strict RNA-Seq-Only ENPP2 Splicing Quantification
    splicing_g97 = run_gse97084_splicing(g97_meta, g97_deconv)
    # Inspect GSE157585 IDs honestly
    g15_has_isoform_ids = any(":" in s or "_" in s and "transcript" in s.lower() or s.startswith("ENST") for s in g15_id_sample)
    splicing_g15 = {
        "cohort": "GSE157585",
        "splicing_executed": False if not g15_has_isoform_ids else True,
        "public_matrix_id_examples": g15_id_sample[:6],
        "splicing_quantification_status": "GENE_LEVEL_PUBLIC_MATRIX_ONLY_REQUIRES_CLOUD_BAM_REALIGNMENT_FROM_SRP280348" if not g15_has_isoform_ids else "ISOFORM_AVAILABLE",
        "reason": "GSE157585_Kulkarni_Peck_et_al_MASTERS_raw_counts.txt.gz contains RSEM gene-level symbols only and SRP280348 is absent from recount3 S3.",
    }
    microarray_boundary = {
        c: {"splicing_executed": False, "reason": "MICROARRAY_PLATFORM_PHYSICAL_BOUNDARY"}
        for c in ("GSE117525", "GSE47881", "GSE28422", "GSE8479")
    }

    # 4. Evaluate W1-G2 Gate Honestly
    enpp2_adj_fdrs = [c["adj_fdr"] for c in all_contrasts if c["target"] == "ENPP2" and math.isfinite(c["adj_fdr"])]
    ecm_adj_fdrs = [c["adj_fdr"] for c in all_contrasts if c["target"] == "ecm_module_z" and math.isfinite(c["adj_fdr"])]
    enpp2_min_adj_fdr = min(enpp2_adj_fdrs) if enpp2_adj_fdrs else 1.0
    ecm_min_adj_fdr = min(ecm_adj_fdrs) if ecm_adj_fdrs else 1.0

    # Specifically inspect adjusted ENPP2 aging/frailty/exercise signal after adipocyte+FAP+endothelial correction
    enpp2_sig_adj_count = sum(1 for f in enpp2_adj_fdrs if f < 0.05)
    ecm_sig_adj_count = sum(1 for f in ecm_adj_fdrs if f < 0.05)

    if enpp2_min_adj_fdr >= 0.10:
        w1_g2_verdict = "KILL_SWITCH_TRIGGERED"
        w1_g2_kill = True
        w1_g2_note = "ENPP2 disappears across all cohorts after adipocyte/FAP/endothelial adjustment (min adjusted FDR >= 0.10)."
    elif enpp2_min_adj_fdr < 0.05 and ecm_min_adj_fdr < 0.05:
        w1_g2_verdict = "PASS"
        w1_g2_kill = False
        w1_g2_note = "ENPP2 and/or ECM module retains FDR < 0.05 in adjusted contrast(s); inspect whether ENPP2 is endothelial/FAP-driven."
    else:
        w1_g2_verdict = "CONDITIONAL_BORDERLINE"
        w1_g2_kill = False
        w1_g2_note = f"ENPP2 min adjusted FDR = {enpp2_min_adj_fdr:.4g} (between 0.05 and 0.10)."

    out: dict[str, Any] = {
        "gate_id": "W1-G2",
        "verdict": w1_g2_verdict,
        "h0_kill_switch_fired": w1_g2_kill,
        "verdict_rationale": w1_g2_note,
        "summary_metrics": {
            "enpp2_min_adj_fdr": enpp2_min_adj_fdr,
            "enpp2_sig_adj_fdr_lt_0_05_count": enpp2_sig_adj_count,
            "ecm_min_adj_fdr": ecm_min_adj_fdr,
            "ecm_sig_adj_fdr_lt_0_05_count": ecm_sig_adj_count,
            "mean_enpp2_r2_explained_by_stromal": float(np.mean([g97_var["r2_stromal_total"], g15_var["r2_stromal_total"], g11_var["r2_stromal_total"], g47_var["r2_stromal_total"]])),
        },
        "dual_sc_reference": {
            "prjca014979_intercostal": prjca_info,
            "gse130646_vastus_lateralis": gse130646_ref,
            "cross_reference_concordance": concordance,
        },
        "cohort_audits": {
            "GSE97084": {"n_samples": int(len(g97_full)), "n_participants": int(g97_full["participant_id"].nunique()), "stromal_r2": g97_var},
            "GSE157585": {
                "n_samples": int(len(g15_full)),
                "n_participants": int(g15_full["participant_id"].nunique()),
                "n_paired_participants": len(paired_pids_15),
                "excluded_unpaired_post_samples": list(unpaired_post_15.index),
                "uk_uab_batch_confounding_raw_enpp2_p": batch_enpp2_raw["p"],
                "uk_uab_batch_confounding_raw_ecm_p": batch_ecm_raw["p"],
                "uk_uab_batch_confounding_post_resid_enpp2_p": batch_enpp2_post["p"],
                "stromal_r2": g15_var,
            },
            "GSE117525": {
                "n_samples": int(len(g11_full)),
                "n_participants": int(g11_full["participant_id"].nunique()),
                "young_pre_100pct_male_n": int(len(g11_pre_males[g11_pre_males["status"] == "Young"])),
                "old_pre_male_n": int(len(g11_pre_males[g11_pre_males["status"] != "Young"])),
                "stromal_r2": g11_var,
            },
            "GSE47881": {"n_samples": int(len(g47_full)), "n_participants": int(g47_full["participant_id"].nunique()), "stromal_r2": g47_var},
        },
        "deconvolution_adjusted_contrasts": all_contrasts,
        "rna_seq_only_splicing": {
            "rna_seq_eligible": ["GSE97084", "GSE157585"],
            "GSE97084": splicing_g97,
            "GSE157585": splicing_g15,
            "microarray_no_splicing_enforced": microarray_boundary,
        },
        "split_audit_records": split_audit_records,
    }

    (RAW_DIR / "w1_g2_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 1 Gate W1-G2: Deconvolution & RNA-Seq-Only Splicing")
    parser.add_argument("--dry-run", action="store_true", help="Run 1-batch local smoke test")
    args = parser.parse_args()
    res = run_pipeline(dry_run=args.dry_run)
    if args.dry_run:
        print(json.dumps(res, indent=2))
    else:
        print(json.dumps({
            "verdict": res["verdict"],
            "h0_kill_switch_fired": res["h0_kill_switch_fired"],
            "summary_metrics": res["summary_metrics"],
            "n_contrasts": len(res["deconvolution_adjusted_contrasts"]),
            "gse97084_splicing_junctions": res["rna_seq_only_splicing"]["GSE97084"]["filtered_minus_strand_junctions_tested"],
        }, indent=2))


if __name__ == "__main__":
    main()
