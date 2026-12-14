#!/usr/bin/env python3
"""Wave 1B Filter 1B + Filter 3: Pre-Flight cis-QTL MR, Coloc, Non-PAV LOO, Height/BMI Pleiotropy,
GTEx v10 Muscle Selectivity, Open Targets Safety/SM Tractability & WT Human PDB Audit.

Two-pass persistent-session pipeline:
  Pass 1 (~49 candidates: multi-cohort, low-grip/frailty, multi-study high-SM-tractability + 4 prior probes):
    - PDBe best_structures (<= 2.8 A) + RCSB data GraphQL pdbx_mutation & holo ligand audit
    - GTEx v10 54-tissue selectivity + Muscle_Skeletal singleTissueEqtl
    - Open Targets v4 cis-QTL credibleSets + colocalisation (grip/lowgrip/frailty & height/BMI) + PAV check
  Pass 2 (WT-PDB & QTL finalists + all 4 prior probes ROCK2/TGFBR1/PTK2/PIEZO1):
    - Pure-Python EBI Tabix full cis-window (GCST90691861, GCST90692812, GCST90691864)
    - Two-sample cis-eQTL / cis-pQTL MR + mandatory non-PAV LOO + Wakefield ABF (coloc_scope tagged)
    - Deterministic therapeutic directionality locking & Top 3-5 shortlist ranking.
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
import struct
import time
import zlib
from typing import Any

import numpy as np
import requests
from requests.adapters import HTTPAdapter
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

ROOT_DIR = pathlib.Path(__file__).resolve().parents[2]
WORKSPACE_DIR = pathlib.Path(__file__).resolve().parent
IN_SCREEN_JSON = WORKSPACE_DIR / "raw_evidence" / "w1b" / "w1b_filter1_2_screen.json"
OUT_DIR = WORKSPACE_DIR / "raw_evidence" / "w1b"
CACHE_DIR = OUT_DIR / "cache_mr_pdb"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
PDB_CIF_DIR = WORKSPACE_DIR / "raw_evidence" / "pdb"
PDB_CIF_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON_PATH = OUT_DIR / "w1b_mr_coloc_struct.json"

OT_GRAPHQL_URL = "https://api.platform.opentargets.org/api/v4/graphql"
GTEX_API_V2 = "https://gtexportal.org/api/v2"
PDBE_BEST_URL = "https://www.ebi.ac.uk/pdbe/api/mappings/best_structures"
PDBE_MOLS_URL = "https://www.ebi.ac.uk/pdbe/api/pdb/entry/molecules"
CHEMBL_API_BASE = "https://www.ebi.ac.uk/chembl/api/data"
RCSB_GQL_URL = "https://data.rcsb.org/graphql"

STRICT_SM_LABELS: set[str] = {
    "High-Quality Pocket", "Med-Quality Pocket", "High-Quality Ligand", "Approved Drug",
}
BMI_REGEX = re.compile(
    r"\bbody mass index\b|\bbmi\b|\bwaist circumference\b|\bwaist[- ]to[- ]hip\b|\bbody fat\b|\bbody weight\b|\bweight\b(?!ed)",
    re.IGNORECASE,
)

SESSION = requests.Session()
_ADAPTER = HTTPAdapter(pool_connections=16, pool_maxsize=16)
SESSION.mount("https://", _ADAPTER)
SESSION.mount("http://", _ADAPTER)
SESSION.headers.update({"User-Agent": "MolecularSportsMedLab/2.5 (genomics-research)"})

PRIOR_PROBES: list[str] = ["ROCK2", "TGFBR1", "PTK2", "PIEZO1"]
PERMANENT_KILL_LIST: set[str] = {
    "ENPP2", "PDE3A", "PAM", "FTO", "ESR1", "HMGA2", "TTN", "LOXL1", "GPD2",
}

FUNCTIONAL_STUDY_IDS: dict[str, dict[str, Any]] = {
    "GCST90691861": {"label": "Hand grip strength right (UKB 47)", "n": 418827, "good_sign": 1},
    "GCST90692812": {"label": "Hand grip strength right (UKB 47 rep)", "n": 429163, "good_sign": 1},
    "GCST005830": {"label": "Hand grip strength (Tikkanen 2018)", "n": 334825, "good_sign": 1},
    "GCST90007526": {"label": "Low hand grip >=60y (EWGSOP)", "n": 256523, "good_sign": -1},
    "GCST90007529": {"label": "Low hand grip >=60y (FNIH)", "n": 256523, "good_sign": -1},
    "GCST90020053": {"label": "Frailty index (Atkins 2021)", "n": 175226, "good_sign": -1},
}

EBI_TABIX_STUDIES: dict[str, dict[str, Any]] = {
    "GCST90691861": {"label": "Hand grip right UKB 47 (Primary)", "n": 418827, "domain": "grip_strength"},
    "GCST90692812": {"label": "Hand grip right UKB 47 (Rep)", "n": 429163, "domain": "grip_strength"},
    "GCST90691864": {"label": "Standing height UKB 50 (Pleiotropy)", "n": 450000, "domain": "height_pleiotropy"},
}

SOLVENT_AND_BUFFER_IDS: set[str] = {
    "HOH", "SO4", "PO4", "GOL", "EDO", "PEG", "PGE", "CL", "NA", "K", "CA", "MG",
    "ZN", "MN", "FE", "CU", "CO", "NI", "BR", "IOD", "DMS", "ACT", "FMT", "CIT",
    "MES", "TRS", "EPE", "MPD", "BME", "DTT", "IMD", "ACE", "NH4", "NO3", "UNX",
    "NAG", "BMA", "MAN", "FUC", "SIA", "GAL", "GLC", "HEPES", "ATP", "ADP", "AMP",
    "GTP", "GDP", "NAD", "FAD", "HEM", "COA", "SAM", "SAH", "PLP", "PEB", "PLM",
}


def sanitize_floats(obj: Any) -> Any:
    """Recursively convert NaN/Inf floats to None for strict RFC-8259 JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: sanitize_floats(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_floats(v) for v in obj]
    return obj


def http_get_retry(
    url: str,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: tuple[int, int] = (10, 30),
    retries: int = 3,
) -> requests.Response:
    """Execute persistent-session HTTP GET with exponential backoff."""
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            resp = SESSION.get(url, params=params, headers=headers, timeout=timeout)
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
            return resp
        except Exception as exc:
            last_exc = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"HTTP GET failed for {url}: {last_exc}")


def ot_graphql(query: str, variables: dict[str, Any] | None = None, timeout: int = 35) -> dict[str, Any]:
    """Query Open Targets v4 GraphQL API via persistent session."""
    payload: dict[str, Any] = {"query": query}
    if variables is not None:
        payload["variables"] = variables
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            resp = SESSION.post(OT_GRAPHQL_URL, json=payload, timeout=(10, timeout))
            resp.raise_for_status()
            data = resp.json()
            if "errors" in data:
                raise RuntimeError(f"GraphQL errors: {data['errors']}")
            return data["data"]
        except Exception as exc:
            last_exc = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Open Targets GraphQL failed: {last_exc}")


def se_from_beta_p(beta: float, mantissa: float | None, exponent: int | None) -> tuple[float, float]:
    """Compute exact p-value and delta-method SE = |beta / z|."""
    if mantissa is None or exponent is None or mantissa <= 0.0:
        return 1.0, float("nan")
    ln_p = math.log(mantissa) + exponent * math.log(10.0)
    p_val = mantissa * (10.0 ** exponent) if exponent > -308 else 0.0
    if exponent > -300 and p_val > 0:
        z_abs = float(stats.norm.isf(p_val / 2.0))
    else:
        ln_half_p = ln_p - math.log(2.0)
        x = -2.0 * ln_half_p
        z2 = x - math.log(math.pi * x)
        for _ in range(3):
            z_cur = math.sqrt(max(z2, 1.0))
            log_tail = -0.5 * z_cur * z_cur - math.log(z_cur) - 0.5 * math.log(2.0 * math.pi)
            z2 += 2.0 * (log_tail - ln_half_p)
        z_abs = math.sqrt(max(z2, 1.0))
    se = abs(beta) / z_abs if z_abs > 0 else float("nan")
    return p_val, se


def log_sum_exp(arr: np.ndarray) -> float:
    """Numerically stable log-sum-exp."""
    m = float(np.max(arr))
    return m + math.log(float(np.sum(np.exp(arr - m))))


def wakefield_coloc_abf(
    b1: np.ndarray,
    v1: np.ndarray,
    b2: np.ndarray,
    v2: np.ndarray,
    w1: float = 0.04,
    w2: float = 0.04,
    p1: float = 1e-4,
    p2: float = 1e-4,
    p12: float = 1e-5,
) -> dict[str, Any]:
    """Compute Giambartolomei/Wakefield Bayesian colocalization posterior probabilities."""
    n = int(b1.size)
    if n < 2:
        return {"n_snps": n, "PP.H0": 1.0, "PP.H1": 0.0, "PP.H2": 0.0, "PP.H3": 0.0, "PP.H4": 0.0}
    v1 = np.maximum(v1, 1e-12)
    v2 = np.maximum(v2, 1e-12)
    r1 = w1 / (w1 + v1)
    r2 = w2 / (w2 + v2)
    z1 = b1 / np.sqrt(v1)
    z2 = b2 / np.sqrt(v2)
    l1 = 0.5 * (np.log(1.0 - r1) + r1 * (z1 ** 2))
    l2 = 0.5 * (np.log(1.0 - r2) + r2 * (z2 ** 2))
    lsum = l1 + l2

    lh0 = 0.0
    lh1 = math.log(p1) + log_sum_exp(l1)
    lh2 = math.log(p2) + log_sum_exp(l2)
    s12 = log_sum_exp(lsum)
    s1_s2 = log_sum_exp(l1) + log_sum_exp(l2)
    if s12 > s1_s2:
        diff_log = s1_s2 + math.log(max(1e-15, math.expm1(s12 - s1_s2)))
    else:
        diff_log = s12 + math.log(max(1e-15, math.expm1(s1_s2 - s12)))
    lh3 = math.log(p1) + math.log(p2) + (log_sum_exp(np.array([l1[i] + l2[j] for i in range(n) for j in range(n) if i != j])) if n <= 350 else diff_log)
    lh4 = math.log(p12) + s12
    all_h = np.array([lh0, lh1, lh2, lh3, lh4], dtype=np.float64)
    denom = log_sum_exp(all_h)
    pps = np.exp(all_h - denom)
    return {
        "n_snps": n,
        "PP.H0": float(pps[0]),
        "PP.H1": float(pps[1]),
        "PP.H2": float(pps[2]),
        "PP.H3": float(pps[3]),
        "PP.H4": float(pps[4]),
    }


def two_sample_mr_suite(bx: np.ndarray, sex: np.ndarray, by: np.ndarray, sey: np.ndarray, eaf: np.ndarray | None = None) -> dict[str, Any]:
    """Compute Wald ratio (k=1) or IVW-FE/RE, Weighted Median, Cochran Q & Steiger (k>=2)."""
    k = int(bx.size)
    if k == 0:
        return {"n_ivs": 0, "primary_p": 1.0, "primary_beta": None}
    if k == 1:
        b0, sx0, y0, sy0 = float(bx[0]), float(sex[0]), float(by[0]), float(sey[0])
        if abs(b0) < 1e-12 or sx0 <= 0 or sy0 <= 0:
            return {"n_ivs": 0, "primary_p": 1.0, "primary_beta": None}
        ratio = y0 / b0
        se = math.sqrt((sy0 ** 2) / (b0 ** 2) + ((y0 ** 2) * (sx0 ** 2)) / (b0 ** 4))
        z = ratio / se if se > 0 else 0.0
        p = float(2.0 * stats.norm.sf(abs(z)))
        steiger = None
        if eaf is not None and np.isfinite(eaf[0]) and 0.0 < float(eaf[0]) < 1.0:
            f0 = float(eaf[0])
            r2x = 2 * f0 * (1 - f0) * (b0 ** 2)
            r2y = 2 * f0 * (1 - f0) * (y0 ** 2)
            steiger = {"r2_exp": r2x, "r2_out": r2y, "correct_causal_direction": bool(r2x > r2y)}
        return {
            "n_ivs": 1,
            "method": "Wald",
            "mean_f_stat": float((b0 / sx0) ** 2),
            "primary_beta": float(ratio),
            "primary_se": float(se),
            "primary_p": p,
            "steiger": steiger,
        }

    sign = np.where(bx < 0, -1.0, 1.0)
    bx_pos = bx * sign
    by_aligned = by * sign
    w_ivw = 1.0 / np.maximum(1e-12, sey ** 2)
    b_ivw = float(np.sum(bx_pos * by_aligned * w_ivw) / np.sum((bx_pos ** 2) * w_ivw))
    se_fe = float(math.sqrt(1.0 / np.sum((bx_pos ** 2) * w_ivw)))
    q_stat = float(np.sum(w_ivw * ((by_aligned - b_ivw * bx_pos) ** 2)))
    q_df = k - 1
    q_p = float(stats.chi2.sf(q_stat, q_df)) if q_df > 0 else 1.0
    se_re = se_fe * math.sqrt(max(1.0, q_stat / max(1, q_df)))
    p_fe = float(2.0 * stats.norm.sf(abs(b_ivw / se_fe)))
    p_re = float(2.0 * stats.norm.sf(abs(b_ivw / se_re)))

    ratios = by_aligned / bx_pos
    se_ratios = sey / np.abs(bx_pos)
    w_med = 1.0 / np.maximum(1e-12, se_ratios ** 2)
    order = np.argsort(ratios)
    w_cum = (np.cumsum(w_med[order]) - 0.5 * w_med[order]) / np.sum(w_med[order])
    b_wmed = float(np.interp(0.5, w_cum, ratios[order]))

    steiger = None
    if eaf is not None and np.all(np.isfinite(eaf)):
        r2x_tot = float(np.sum(2.0 * eaf * (1.0 - eaf) * (bx ** 2)))
        r2y_tot = float(np.sum(2.0 * eaf * (1.0 - eaf) * (by ** 2)))
        steiger = {"r2_exp": r2x_tot, "r2_out": r2y_tot, "correct_causal_direction": bool(r2x_tot > r2y_tot)}

    return {
        "n_ivs": k,
        "method": "IVW_RE",
        "mean_f_stat": float(np.mean((bx / np.maximum(1e-12, sex)) ** 2)),
        "min_f_stat": float(np.min((bx / np.maximum(1e-12, sex)) ** 2)),
        "primary_beta": b_ivw,
        "primary_se": se_re,
        "primary_p": p_re,
        "ivw_fe": {"beta": b_ivw, "se": se_fe, "p": p_fe},
        "ivw_re": {"beta": b_ivw, "se": se_re, "p": p_re},
        "weighted_median_beta": b_wmed,
        "cochran_q": {"Q": q_stat, "df": q_df, "p": q_p},
        "steiger": steiger,
    }


def gwas_ftp_dir(gcst: str) -> str:
    """Canonical EBI GWAS Catalog HTTP FTP directory URL."""
    num = int(gcst.replace("GCST", ""))
    lo = ((num - 1) // 1000) * 1000 + 1
    hi = lo + 999
    pad = len(gcst) - 4
    return f"http://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/GCST{lo:0{pad}d}-GCST{hi:0{pad}d}/{gcst}/harmonised/"


def _tabix_reg2bins(beg: int, end: int) -> list[int]:
    end -= 1
    bins: list[int] = [0]
    for shift, base in [(26, 1), (23, 9), (20, 73), (17, 585), (14, 4681)]:
        for k in range(base + (beg >> shift), base + 1 + (end >> shift)):
            bins.append(k)
    return bins


def parse_tbi_for_region(tbi_bytes: bytes, chrom: str, start_1based: int, end_1based: int) -> list[tuple[int, int]]:
    """Parse gzipped Tabix .tbi file and return merged BGZF byte ranges."""
    raw = gzip.decompress(tbi_bytes)
    pos = 0
    if raw[:4] != b"TBI\x01":
        raise ValueError("Invalid TBI magic")
    pos += 4
    n_ref, _, _, _, _, _, _, l_nm = struct.unpack_from("<8i", raw, pos)
    pos += 32
    names = [n.decode("utf-8") for n in raw[pos : pos + l_nm].split(b"\x00") if n]
    pos += l_nm
    target_idx = next((i for i, nm in enumerate(names) if nm in (chrom, f"chr{chrom}")), None)
    if target_idx is None:
        return []

    cand_bins = set(_tabix_reg2bins(start_1based - 1, end_1based))
    chunks: list[tuple[int, int]] = []
    min_off = 0
    for ref_i in range(n_ref):
        (n_bin,) = struct.unpack_from("<i", raw, pos)
        pos += 4
        for _ in range(n_bin):
            bin_id, n_chunk = struct.unpack_from("<Ii", raw, pos)
            pos += 8
            if ref_i == target_idx and bin_id in cand_bins:
                for _ in range(n_chunk):
                    cnk_beg, cnk_end = struct.unpack_from("<QQ", raw, pos)
                    pos += 16
                    chunks.append((cnk_beg, cnk_end))
            else:
                pos += 16 * n_chunk
        (n_intv,) = struct.unpack_from("<i", raw, pos)
        pos += 4
        if ref_i == target_idx and n_intv > 0:
            intv_idx = min((start_1based - 1) >> 14, n_intv - 1)
            (min_off,) = struct.unpack_from("<Q", raw, pos + 8 * intv_idx)
        pos += 8 * n_intv

    min_coff = min_off >> 16
    spans = [(max(min_coff, cbeg >> 16), (cend >> 16) + 65536) for cbeg, cend in chunks if cend > min_off]
    if not spans:
        return []
    spans.sort()
    merged: list[tuple[int, int]] = [spans[0]]
    for s, e in spans[1:]:
        if s <= merged[-1][1] + 65536:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def decompress_bgzf_span(buf: bytes) -> str:
    """Decompress concatenated BGZF blocks."""
    out = bytearray()
    pos = 0
    n = len(buf)
    while pos + 18 <= n:
        if buf[pos : pos + 2] != b"\x1f\x8b":
            break
        xlen = struct.unpack_from("<H", buf, pos + 10)[0]
        bsize = None
        epos = pos + 12
        eend = epos + xlen
        while epos + 4 <= eend and eend <= n:
            si1, si2, slen = struct.unpack_from("<BBH", buf, epos)
            if si1 == 66 and si2 == 67 and slen == 2 and epos + 6 <= n:
                bsize = struct.unpack_from("<H", buf, epos + 4)[0] + 1
                break
            epos += 4 + slen
        if bsize is None or pos + bsize > n:
            break
        out.extend(zlib.decompress(buf[pos + 12 + xlen : pos + bsize - 8], -zlib.MAX_WBITS))
        pos += bsize
    return out.decode("utf-8", errors="replace")


def init_ebi_study_index(gcst: str) -> dict[str, Any]:
    """Download and cache only header + .tbi index once per GWAS study."""
    meta_cache = CACHE_DIR / f"ebi_meta_{gcst}.json"
    tbi_cache = CACHE_DIR / f"ebi_{gcst}.tbi"
    if meta_cache.exists() and tbi_cache.exists():
        return json.loads(meta_cache.read_text(encoding="utf-8"))

    base = gwas_ftp_dir(gcst)
    idx_resp = http_get_retry(base, timeout=(15, 35), retries=3)
    idx_resp.raise_for_status()
    hrefs = [h for h in re.findall(r'href="([^"]+)"', idx_resp.text) if not h.startswith("/") and not h.startswith("?")]
    tsv_f = next(h for h in hrefs if h.endswith(".h.tsv.gz") or h.endswith(".tsv.gz"))
    tbi_f = next(h for h in hrefs if h.endswith(".tbi"))
    tsv_url = base + tsv_f
    tbi_url = base + tbi_f

    hdr_resp = http_get_retry(tsv_url, headers={"Range": "bytes=0-65535"}, timeout=(15, 35), retries=3)
    header_line = decompress_bgzf_span(hdr_resp.content).splitlines()[0]
    cols = header_line.lstrip("#").split("\t")

    tbi_resp = http_get_retry(tbi_url, timeout=(15, 60), retries=3)
    tbi_cache.write_bytes(tbi_resp.content)

    meta = {"study_id": gcst, "tsv_url": tsv_url, "cols": cols}
    meta_cache.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def fetch_ebi_cis_window(gcst: str, symbol: str, chrom: str, start: int, end: int) -> dict[str, Any]:
    """Fetch ALL cis-window [start, end] variants via cached .tbi + single Range per span."""
    safe = f"{gcst}_{symbol}"
    cache = CACHE_DIR / f"ebi_win_{safe}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    meta = init_ebi_study_index(gcst)
    tbi_bytes = (CACHE_DIR / f"ebi_{gcst}.tbi").read_bytes()
    spans = parse_tbi_for_region(tbi_bytes, chrom, start, end)
    if not spans:
        out = {"study_id": gcst, "symbol": symbol, "n_variants": 0, "variants": []}
        cache.write_text(json.dumps(out), encoding="utf-8")
        return out

    cols = meta["cols"]
    col_idx = {c: i for i, c in enumerate(cols)}
    tsv_url = meta["tsv_url"]
    rows: list[dict[str, Any]] = []
    seen_pos_ea: set[tuple[int, str, str]] = set()

    for s_byte, e_byte in spans:
        req_end = min(e_byte, s_byte + 10_000_000)
        resp = http_get_retry(tsv_url, headers={"Range": f"bytes={s_byte}-{req_end}"}, timeout=(15, 45), retries=3)
        txt = decompress_bgzf_span(resp.content)
        for line in txt.splitlines():
            if not line or line.startswith("#") or line.startswith("hm_variant_id"):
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
                if key in seen_pos_ea:
                    continue
                seen_pos_ea.add(key)
                rsid = parts[col_idx.get("hm_rsid", col_idx.get("rsid", 2))] if ("hm_rsid" in col_idx or "rsid" in col_idx) else None
                beta_s = parts[col_idx.get("hm_beta", col_idx.get("beta", -1))] if ("hm_beta" in col_idx or "beta" in col_idx) else ""
                se_s = parts[col_idx["standard_error"]] if "standard_error" in col_idx else ""
                p_s = parts[col_idx["p_value"]] if "p_value" in col_idx else ""
                eaf_s = parts[col_idx.get("hm_effect_allele_frequency", col_idx.get("effect_allele_frequency", -1))] if ("hm_effect_allele_frequency" in col_idx or "effect_allele_frequency" in col_idx) else ""
                if beta_s in ("", "NA", "NaN", "nan") or se_s in ("", "NA", "NaN", "nan"):
                    continue
                try:
                    b_v = float(beta_s)
                    se_v = float(se_s)
                    p_v = float(p_s) if p_s not in ("", "NA", "NaN", "nan") else None
                    eaf_v = float(eaf_s) if eaf_s not in ("", "NA", "NaN", "nan") else None
                except ValueError:
                    continue
                rows.append({"chr": chrom, "pos": bp, "rsid": rsid, "ea": ea, "oa": oa, "beta": b_v, "se": se_v, "p": p_v, "eaf": eaf_v})

    out = {"study_id": gcst, "symbol": symbol, "n_variants": len(rows), "variants": rows}
    cache.write_text(json.dumps(out), encoding="utf-8")
    return out


def fetch_ot_target_qtls_and_colocs(symbol: str, ensembl_id: str, gwas_hits: list[dict[str, Any]]) -> dict[str, Any]:
    """Query Open Targets v4 cis-QTLs, colocalisation (grip/lowgrip/frailty, height/BMI with exact regex, disease), and PAV annotations."""
    cache = CACHE_DIR / f"ot_qtl_coloc_v2_{symbol}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    v1_cache = CACHE_DIR / f"ot_qtl_coloc_{symbol}.json"
    if v1_cache.exists():
        v1_data = json.loads(v1_cache.read_text(encoding="utf-8"))
        # Re-query only if v1 top_bmi_coloc matched 'weighted' or gene is in Round 1 top-5 needing disease coloc detail
        top_bmi_t = str((v1_data.get("top_bmi_coloc") or {}).get("trait") or "").lower()
        if "weighted" not in top_bmi_t and symbol not in {"ALDH1A2", "JUND", "ACBD4", "METAP1D", "CA3"}:
            if "top_disease_coloc" not in v1_data:
                v1_data["top_disease_coloc"] = None
                v1_data["max_disease_h4"] = 0.0
            cache.write_text(json.dumps(v1_data, indent=2), encoding="utf-8")
            return v1_data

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
        d = ot_graphql(cs_q, {"eid": ensembl_id, "idx": idx})
        cs = (d.get("target") or {}).get("credibleSets") or {}
        qtl_rows.extend(cs.get("rows") or [])
        if len(qtl_rows) >= int(cs.get("count") or 0) or not cs.get("rows"):
            break
        idx += 1

    sl_q = """
    query($id: String!) {
      credibleSet(studyLocusId: $id) {
        studyLocusId studyId studyType qtlGeneId
        beta standardError pValueMantissa pValueExponent
        variant { id chromosome position referenceAllele alternateAllele rsIds }
        study { id traitFromSource studyType projectId nSamples biosample { biosampleName } }
        locus(page: {index: 0, size: 200}) {
          rows {
            beta standardError posteriorProbability pValueMantissa pValueExponent
            variant { id chromosome position referenceAllele alternateAllele rsIds }
          }
        }
        colocalisation(page: {index: 0, size: 120}) {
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
      }
    }
    """

    gwas_sl_ids = [h["study_locus_id"] for h in gwas_hits if h.get("study_locus_id")]
    muscle_eqtls = [r for r in qtl_rows if r.get("studyType") == "eqtl" and "muscle" in str(((r.get("study") or {}).get("biosample") or {}).get("biosampleName") or "").lower()]
    pqtl_rows = [r for r in qtl_rows if r.get("studyType") == "pqtl"]
    fib_adip_eqtls = [r for r in qtl_rows if r.get("studyType") == "eqtl" and any(k in str(((r.get("study") or {}).get("biosample") or {}).get("biosampleName") or "").lower() for k in ("fibroblast", "adipose"))]
    sqtl_muscle = [r for r in qtl_rows if r.get("studyType") == "sqtl" and "muscle" in str(((r.get("study") or {}).get("biosample") or {}).get("biosampleName") or "").lower()]

    sl_to_inspect = list(dict.fromkeys(
        gwas_sl_ids[:6]
        + [r["studyLocusId"] for r in muscle_eqtls[:2]]
        + [r["studyLocusId"] for r in pqtl_rows[:2]]
        + [r["studyLocusId"] for r in fib_adip_eqtls[:1]]
    ))

    qtl_gwas_colocs: list[dict[str, Any]] = []
    height_pleiotropy_colocs: list[dict[str, Any]] = []
    bmi_pleiotropy_colocs: list[dict[str, Any]] = []
    disease_pleiotropy_colocs: list[dict[str, Any]] = []
    qtl_loci_details: dict[str, Any] = {}
    lead_var_ids: set[str] = set()

    for r in muscle_eqtls + pqtl_rows + fib_adip_eqtls[:4]:
        v_id = (r.get("variant") or {}).get("id")
        if v_id:
            lead_var_ids.add(v_id)

    # Batch all studyLocusId inspections using GraphQL aliases (4-8x faster than sequential POSTs)
    sl_fields = """
        studyLocusId studyId studyType qtlGeneId
        beta standardError pValueMantissa pValueExponent
        variant { id chromosome position referenceAllele alternateAllele rsIds }
        study { id traitFromSource studyType projectId nSamples biosample { biosampleName } }
        locus(page: {index: 0, size: 150}) {
          rows {
            beta standardError posteriorProbability pValueMantissa pValueExponent
            variant { id chromosome position referenceAllele alternateAllele rsIds }
          }
        }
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
        batch_q = "query { " + " ".join(alias_lines) + " }"
        try:
            bdata = ot_graphql(batch_q, timeout=45)
            for k in range(len(chunk)):
                cs_det = bdata.get(f"q{k}")
                if cs_det:
                    inspected_cs.append(cs_det)
        except Exception:
            continue

    for cs_det in inspected_cs:
        sl_id = str(cs_det.get("studyLocusId") or "")
        st = cs_det.get("study") or {}
        st_id = st.get("id")
        st_type = cs_det.get("studyType")
        if st_type in ("eqtl", "pqtl", "sqtl"):
            qtl_loci_details[sl_id] = {
                "studyLocusId": sl_id,
                "studyId": st_id,
                "studyType": st_type,
                "biosample": (st.get("biosample") or {}).get("biosampleName"),
                "lead_variant": cs_det.get("variant"),
                "beta": cs_det.get("beta"),
                "standardError": cs_det.get("standardError"),
                "pValueMantissa": cs_det.get("pValueMantissa"),
                "pValueExponent": cs_det.get("pValueExponent"),
                "locus_rows": (cs_det.get("locus") or {}).get("rows") or [],
            }

        for col in (cs_det.get("colocalisation") or {}).get("rows") or []:
            oth = col.get("otherStudyLocus") or {}
            ost = oth.get("study") or {}
            ost_id = ost.get("id")
            ost_type = oth.get("studyType")
            otrait = str(ost.get("traitFromSource") or "").lower()
            h4 = float(col.get("h4") or 0.0)
            h3 = float(col.get("h3") or 0.0)
            clpp = float(col.get("clpp") or 0.0) if col.get("clpp") is not None else None

            if st_id in FUNCTIONAL_STUDY_IDS and ost_type in ("eqtl", "pqtl", "sqtl") and (oth.get("qtlGeneId") == ensembl_id or not oth.get("qtlGeneId")):
                v1 = cs_det.get("variant") or {}
                v2 = oth.get("variant") or {}
                if v2.get("id"):
                    lead_var_ids.add(v2["id"])
                qtl_gwas_colocs.append({
                    "direction": "gwas_to_qtl",
                    "gwas_study_id": st_id,
                    "gwas_trait": FUNCTIONAL_STUDY_IDS[st_id]["label"],
                    "gwas_variant_id": v1.get("id"),
                    "gwas_beta": cs_det.get("beta"),
                    "qtl_study_locus_id": oth.get("studyLocusId"),
                    "qtl_type": ost_type,
                    "qtl_gene_id": oth.get("qtlGeneId"),
                    "qtl_biosample": (ost.get("biosample") or {}).get("biosampleName") or ost.get("projectId"),
                    "qtl_variant_id": v2.get("id"),
                    "qtl_rsid": (v2.get("rsIds") or [None])[0],
                    "qtl_beta": oth.get("beta"),
                    "h4": h4,
                    "h3": h3,
                    "clpp": clpp,
                    "n_coloc_vars": col.get("numberColocalisingVariants"),
                })
            elif st_type in ("eqtl", "pqtl", "sqtl") and ost_id in FUNCTIONAL_STUDY_IDS:
                v1 = cs_det.get("variant") or {}
                v2 = oth.get("variant") or {}
                if v1.get("id"):
                    lead_var_ids.add(v1["id"])
                qtl_gwas_colocs.append({
                    "direction": "qtl_to_gwas",
                    "gwas_study_id": ost_id,
                    "gwas_trait": FUNCTIONAL_STUDY_IDS[ost_id]["label"],
                    "gwas_variant_id": v2.get("id"),
                    "gwas_beta": oth.get("beta"),
                    "qtl_study_locus_id": sl_id,
                    "qtl_type": st_type,
                    "qtl_gene_id": cs_det.get("qtlGeneId"),
                    "qtl_biosample": (st.get("biosample") or {}).get("biosampleName") or st.get("projectId"),
                    "qtl_variant_id": v1.get("id"),
                    "qtl_rsid": (v1.get("rsIds") or [None])[0],
                    "qtl_beta": cs_det.get("beta"),
                    "h4": h4,
                    "h3": h3,
                    "clpp": clpp,
                    "n_coloc_vars": col.get("numberColocalisingVariants"),
                })

            if any(w in otrait for w in ("standing height", "sitting height", "body height", "height")):
                height_pleiotropy_colocs.append({"source_sl": sl_id, "other_study_id": ost_id, "trait": ost.get("traitFromSource"), "h4": h4, "h3": h3})
            if BMI_REGEX.search(otrait):
                bmi_pleiotropy_colocs.append({"source_sl": sl_id, "other_study_id": ost_id, "trait": ost.get("traitFromSource"), "h4": h4, "h3": h3})
            if (
                ost_type == "gwas"
                and ost_id not in FUNCTIONAL_STUDY_IDS
                and h4 >= 0.70
                and not any(w in otrait for w in ("height",))
                and not BMI_REGEX.search(otrait)
            ):
                disease_pleiotropy_colocs.append({"source_sl": sl_id, "other_study_id": ost_id, "trait": ost.get("traitFromSource"), "h4": h4, "h3": h3})

    variant_consequences: dict[str, Any] = {}
    lead_list = sorted(lead_var_ids)[:12]
    if lead_list:
        v_fields = "id rsIds mostSevereConsequence { id label }"
        v_aliases = [f'v{k}: variant(variantId: "{vid}") {{ {v_fields} }}' for k, vid in enumerate(lead_list)]
        try:
            v_bdata = ot_graphql("query { " + " ".join(v_aliases) + " }", timeout=40)
            for k, vid in enumerate(lead_list):
                vd = v_bdata.get(f"v{k}") or {}
                if not vd:
                    continue
                msc = (vd.get("mostSevereConsequence") or {}).get("label") or ""
                is_pav = any(w in msc.lower() for w in ("missense", "stop_", "frameshift", "inframe_"))
                variant_consequences[vid] = {
                    "rsid": (vd.get("rsIds") or [None])[0],
                    "most_severe_consequence": msc,
                    "is_pav_missense": is_pav,
                }
        except Exception as exc:
            print(f"[WARN] variant consequence batch query failed for {symbol}: {exc}", flush=True)

    out = {
        "n_ot_qtl_credible_sets": len(qtl_rows),
        "n_muscle_eqtl_cs": len(muscle_eqtls),
        "n_pqtl_cs": len(pqtl_rows),
        "n_fib_adip_eqtl_cs": len(fib_adip_eqtls),
        "n_muscle_sqtl_cs": len(sqtl_muscle),
        "qtl_loci_summary": [
            {
                "studyLocusId": r["studyLocusId"],
                "studyId": r["studyId"],
                "studyType": r["studyType"],
                "biosample": ((r.get("study") or {}).get("biosample") or {}).get("biosampleName") or (r.get("study") or {}).get("projectId"),
                "variant_id": (r.get("variant") or {}).get("id"),
                "rsid": ((r.get("variant") or {}).get("rsIds") or [None])[0],
                "chr": (r.get("variant") or {}).get("chromosome"),
                "pos": (r.get("variant") or {}).get("position"),
                "ref": (r.get("variant") or {}).get("referenceAllele"),
                "alt": (r.get("variant") or {}).get("alternateAllele"),
                "beta": r.get("beta"),
                "se": r.get("standardError"),
                "p_mantissa": r.get("pValueMantissa"),
                "p_exponent": r.get("pValueExponent"),
                "eaf": r.get("effectAlleleFrequencyFromSource"),
                "n_samples": r.get("sampleSize") or (r.get("study") or {}).get("nSamples"),
            }
            for r in (muscle_eqtls + pqtl_rows + fib_adip_eqtls[:6])
        ],
        "qtl_loci_details": qtl_loci_details,
        "qtl_gwas_colocs": sorted(qtl_gwas_colocs, key=lambda x: -x["h4"]),
        "max_height_h4": max((x["h4"] for x in height_pleiotropy_colocs), default=0.0),
        "top_height_coloc": max(height_pleiotropy_colocs, key=lambda x: x["h4"], default=None),
        "max_bmi_h4": max((x["h4"] for x in bmi_pleiotropy_colocs), default=0.0),
        "top_bmi_coloc": max(bmi_pleiotropy_colocs, key=lambda x: x["h4"], default=None),
        "max_disease_h4": max((x["h4"] for x in disease_pleiotropy_colocs), default=0.0),
        "top_disease_coloc": max(disease_pleiotropy_colocs, key=lambda x: x["h4"], default=None),
        "disease_pleiotropy_colocs": sorted(disease_pleiotropy_colocs, key=lambda x: -x["h4"])[:8],
        "variant_consequences": variant_consequences,
    }
    cache.write_text(json.dumps(sanitize_floats(out), indent=2), encoding="utf-8")
    return out


def fetch_gtex_v10_profile(symbol: str, ensembl_id: str) -> dict[str, Any]:
    """Fetch GTEx v10 gencodeId, 54-tissue median TPM selectivity ratios & Muscle_Skeletal eQTLs."""
    cache = CACHE_DIR / f"gtex_v10_{symbol}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    gencode_id = None
    for q_id in (symbol, ensembl_id):
        try:
            rg = http_get_retry(f"{GTEX_API_V2}/reference/gene", params={"geneId": q_id, "gencodeVersion": "v39"}, timeout=(10, 25), retries=2)
            if rg.status_code == 200:
                rows = (rg.json() or {}).get("data") or []
                for row in rows:
                    if str(row.get("gencodeId") or "").startswith(ensembl_id):
                        gencode_id = row["gencodeId"]
                        break
                if not gencode_id and rows:
                    gencode_id = rows[0].get("gencodeId")
            if gencode_id:
                break
        except Exception:
            continue

    med_by_tissue: dict[str, float] = {}
    eqtls: list[dict[str, Any]] = []
    if gencode_id:
        rm = http_get_retry(f"{GTEX_API_V2}/expression/medianGeneExpression", params={"gencodeId": gencode_id, "datasetId": "gtex_v10", "itemsPerPage": 100}, timeout=(10, 25), retries=3)
        if rm.status_code == 200:
            for row in (rm.json() or {}).get("data") or []:
                t_id = str(row.get("tissueSiteDetailId") or "")
                med = float(row.get("median") or 0.0)
                if t_id:
                    med_by_tissue[t_id] = med
        re_q = http_get_retry(f"{GTEX_API_V2}/association/singleTissueEqtl", params={"gencodeId": gencode_id, "tissueSiteDetailId": "Muscle_Skeletal", "datasetId": "gtex_v10", "itemsPerPage": 250}, timeout=(10, 25), retries=3)
        if re_q.status_code == 200:
            eqtls = (re_q.json() or {}).get("data") or []

    muscle_tpm = med_by_tissue.get("Muscle_Skeletal", 0.0)
    cns_vals = [v for k, v in med_by_tissue.items() if k.startswith("Brain_")]
    cardiac_vals = [v for k, v in med_by_tissue.items() if k.startswith("Heart_")]
    vascular_vals = [v for k, v in med_by_tissue.items() if k.startswith("Artery_")]
    max_cns = max(cns_vals, default=0.0)
    max_cardiac = max(cardiac_vals, default=0.0)
    max_vascular = max(vascular_vals, default=0.0)
    eps = 0.05

    out = {
        "gencode_id": gencode_id,
        "muscle_skeletal_tpm": muscle_tpm,
        "max_brain_cns_tpm": max_cns,
        "max_heart_cardiac_tpm": max_cardiac,
        "max_artery_vascular_tpm": max_vascular,
        "fibroblast_tpm": med_by_tissue.get("Cells_Cultured_fibroblasts", 0.0),
        "adipose_subcutaneous_tpm": med_by_tissue.get("Adipose_Subcutaneous", 0.0),
        "muscle_to_cns_ratio": muscle_tpm / max(eps, max_cns),
        "muscle_to_cardiac_ratio": muscle_tpm / max(eps, max_cardiac),
        "muscle_to_vascular_ratio": muscle_tpm / max(eps, max_vascular),
        "n_muscle_eqtls_sig": len(eqtls),
        "muscle_eqtls": eqtls,
    }
    cache.write_text(json.dumps(sanitize_floats(out), indent=2), encoding="utf-8")
    return out


def fetch_pdb_wt_audit(symbol: str, uniprot_id: str | None) -> dict[str, Any]:
    """Query PDBe best_structures + PDBe molecules mutation_flag + RCSB REST core API for human WT <= 2.8 A & ligand audit."""
    cache = CACHE_DIR / f"pdb_v2_{symbol}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    if not uniprot_id:
        out = {
            "uniprot_id": None, "n_pdb_le_2_8A": 0, "n_wt_human_le_2_8A": 0, "n_wt_human_holo_le_2_8A": 0,
            "primary_pdb_id": None, "primary_pdb_is_wt": False, "primary_pdb_resolution_A": None,
            "primary_pdb_has_ligand": False, "primary_pdb_ligands": [], "primary_pdb_mutations": [], "top_entries": [],
        }
        cache.write_text(json.dumps(out, indent=2), encoding="utf-8")
        return out

    pr = http_get_retry(f"{PDBE_BEST_URL}/{uniprot_id}", timeout=(15, 45), retries=3)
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
        er = http_get_retry(f"https://data.rcsb.org/rest/v1/core/entry/{pid}", timeout=(15, 35), retries=2)
        if er.status_code != 200:
            continue
        ent = er.json()
        res_list = (ent.get("rcsb_entry_info") or {}).get("resolution_combined") or []
        res_a = float(res_list[0]) if res_list else pinfo["resolution"]
        method = (ent.get("rcsb_entry_info") or {}).get("experimental_method") or pinfo.get("method")
        cids = ent.get("rcsb_entry_container_identifiers") or {}
        poly_ids = cids.get("polymer_entity_ids") or ["1"]
        nonpoly_ids = cids.get("non_polymer_entity_ids") or []

        matched_target = False
        is_human = False
        mutations: list[str] = []
        matched_chains: set[str] = set()
        for eid_str in poly_ids[:4]:
            per = http_get_retry(f"https://data.rcsb.org/rest/v1/core/polymer_entity/{pid}/{eid_str}", timeout=(15, 35), retries=2)
            if per.status_code != 200:
                continue
            pe = per.json()
            pcids = pe.get("rcsb_polymer_entity_container_identifiers") or {}
            u_ids = pcids.get("uniprot_ids") or []
            if uniprot_id not in u_ids:
                continue
            matched_target = True
            for ch in pcids.get("auth_asym_ids") or []:
                matched_chains.add(str(ch))
            if any("homo sapiens" in str(o.get("ncbi_scientific_name") or "").lower() or o.get("ncbi_taxonomy_id") == 9606 for o in (pe.get("rcsb_entity_source_organism") or [])):
                is_human = True
            mut_s = str((pe.get("entity_poly") or {}).get("pdbx_mutation") or "").strip()
            if mut_s not in ("", "?", "NONE", "None"):
                mutations.append(f"rcsb:{mut_s}")

        if not matched_target:
            continue

        # Cross-verify engineered mutations via PDBe /entry/molecules mutation_flag (D8-2)
        pdbe_mol_r = http_get_retry(f"{PDBE_MOLS_URL}/{pid.lower()}", timeout=(15, 35), retries=2)
        if pdbe_mol_r.status_code == 200:
            mols = (pdbe_mol_r.json() or {}).get(pid.lower()) or []
            for mol in mols:
                if "polypeptide" not in str(mol.get("molecule_type") or "").lower():
                    continue
                in_chains = set(mol.get("in_chains") or [])
                if matched_chains and in_chains and not (matched_chains & in_chains):
                    continue
                mflag = str(mol.get("mutation_flag") or "").strip()
                if mflag not in ("", "None", "NONE", "null"):
                    mutations.append(f"pdbe:{mflag}")

        druglike_ligands: list[dict[str, Any]] = []
        for np_id in nonpoly_ids[:8]:
            npr = http_get_retry(f"https://data.rcsb.org/rest/v1/core/nonpolymer_entity/{pid}/{np_id}", timeout=(15, 35), retries=2)
            if npr.status_code != 200:
                continue
            npj = npr.json()
            comp_id = str((npj.get("pdbx_entity_nonpoly") or {}).get("comp_id") or "").upper()
            comp_name = (npj.get("pdbx_entity_nonpoly") or {}).get("name") or (npj.get("rcsb_nonpolymer_entity") or {}).get("pdbx_description")
            if comp_id and comp_id not in SOLVENT_AND_BUFFER_IDS:
                druglike_ligands.append({"chem_id": comp_id, "name": comp_name})

        entries_audited.append({
            "pdb_id": pid,
            "resolution_A": res_a,
            "method": method,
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
    out = {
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
    }
    cache.write_text(json.dumps(sanitize_floats(out), indent=2), encoding="utf-8")
    return out


def fetch_chembl_direction_audit(symbol: str, uniprot_id: str | None) -> dict[str, Any]:
    """Query ChEMBL REST API for SINGLE PROTEIN exact (=) potency records split by INHIBITION vs ACTIVATION (D8-1)."""
    cache = CACHE_DIR / f"chembl_v2_{symbol}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    if not uniprot_id:
        out = {
            "target_chembl_id": None, "n_exact_activities": 0,
            "n_potent_inhibitors_exact": 0, "n_potent_activators_exact": 0,
        }
        cache.write_text(json.dumps(out, indent=2), encoding="utf-8")
        return out

    tr = http_get_retry(
        f"{CHEMBL_API_BASE}/target.json",
        params={"target_components__accession": uniprot_id, "target_type": "SINGLE PROTEIN", "limit": 5},
        timeout=(15, 35), retries=3,
    )
    if tr.status_code != 200:
        raise RuntimeError(f"ChEMBL target query failed ({tr.status_code}) for {uniprot_id}")
    targets = (tr.json() or {}).get("targets") or []
    tid = targets[0]["target_chembl_id"] if targets else None
    if not tid:
        out = {
            "target_chembl_id": None, "n_exact_activities": 0,
            "n_potent_inhibitors_exact": 0, "n_potent_activators_exact": 0,
        }
        cache.write_text(json.dumps(out, indent=2), encoding="utf-8")
        return out

    ar = http_get_retry(
        f"{CHEMBL_API_BASE}/activity.json",
        params={"target_chembl_id": tid, "standard_relation": "=", "limit": 1000},
        timeout=(15, 45), retries=3,
    )
    if ar.status_code != 200:
        raise RuntimeError(f"ChEMBL activity query failed ({ar.status_code}) for {tid}")
    aj = ar.json() or {}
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
    cache.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def harmonize_beta(beta: float, src_ea: str, src_oa: str, tgt_ea: str, tgt_oa: str, tgt_eaf: float | None) -> tuple[float | None, str]:
    """Harmonize SNP beta to target (GWAS) effect allele, dropping palindromes with EAF near 0.5."""
    s_e, s_o = src_ea.upper(), src_oa.upper()
    t_e, t_o = tgt_ea.upper(), tgt_oa.upper()
    if len(s_e) > 1 or len(s_o) > 1 or len(t_e) > 1 or len(t_o) > 1:
        if s_e == t_e and s_o == t_o:
            return beta, "direct"
        if s_e == t_o and s_o == t_e:
            return -beta, "flipped"
        return None, "indel_mismatch"
    palindromic = {t_e, t_o} in ({"A", "T"}, {"C", "G"})
    if palindromic and tgt_eaf is not None and 0.42 <= tgt_eaf <= 0.58:
        return None, "ambiguous_palindrome"
    if s_e == t_e and s_o == t_o:
        return beta, "direct"
    if s_e == t_o and s_o == t_e:
        return -beta, "flipped"
    return None, "allele_mismatch"


def run_ebi_tabix_mr_and_abf(
    symbol: str,
    g_loc: dict[str, Any] | None,
    ot_res: dict[str, Any],
    gtex_res: dict[str, Any],
) -> dict[str, Any]:
    """Run full cis-window EBI Tabix MR, non-PAV LOO, Height pleiotropy MR, and Wakefield ABF."""
    if not g_loc or not g_loc.get("chromosome"):
        return {"executed": False, "reason": "missing_genomic_location"}

    chrom = str(g_loc["chromosome"])
    c_start = max(1, int(g_loc["start"]) - 500_000)
    c_end = int(g_loc["end"]) + 500_000

    gwas_win: dict[str, dict[str, Any]] = {}
    for sid in EBI_TABIX_STUDIES:
        try:
            gwas_win[sid] = fetch_ebi_cis_window(sid, symbol, chrom, c_start, c_end)
        except Exception as exc:
            gwas_win[sid] = {"study_id": sid, "n_variants": 0, "variants": [], "error": str(exc)}

    gwas_idx: dict[str, dict[int, list[dict[str, Any]]]] = {}
    for sid, wdata in gwas_win.items():
        pos_map: dict[int, list[dict[str, Any]]] = {}
        for v in wdata.get("variants") or []:
            pos_map.setdefault(int(v["pos"]), []).append(v)
        gwas_idx[sid] = pos_map

    conseq_map = ot_res.get("variant_consequences") or {}

    def build_ot_ivs(study_type_filter: str, biosample_kw: str | None) -> list[dict[str, Any]]:
        ivs: list[dict[str, Any]] = []
        seen_pos: list[int] = []
        rows = [
            r for r in (ot_res.get("qtl_loci_summary") or [])
            if r.get("studyType") == study_type_filter
            and (biosample_kw is None or biosample_kw in str(r.get("biosample") or "").lower())
            and r.get("beta") is not None
        ]
        # Prefer colocalizing QTL credible sets first, then strongest p-value
        coloc_sl_ids = {c.get("qtl_study_locus_id") for c in (ot_res.get("qtl_gwas_colocs") or []) if c.get("h4", 0.0) >= 0.50}
        rows.sort(key=lambda r: (0 if r.get("studyLocusId") in coloc_sl_ids else 1, r.get("p_exponent") or 0, r.get("p_mantissa") or 1.0))
        ref_pos_map = gwas_idx.get("GCST90692812") or gwas_idx.get("GCST90691861") or {}
        for r in rows:
            sl_id = r.get("studyLocusId")
            cand_rows: list[dict[str, Any]] = [{
                "variant": {"id": r.get("variant_id"), "rsIds": [r.get("rsid")], "chromosome": r.get("chr"), "position": r.get("pos"), "referenceAllele": r.get("ref"), "alternateAllele": r.get("alt")},
                "beta": r.get("beta"), "standardError": r.get("se"), "pValueMantissa": r.get("p_mantissa"), "pValueExponent": r.get("p_exponent"),
            }]
            qdet = (ot_res.get("qtl_loci_details") or {}).get(sl_id)
            if qdet and qdet.get("locus_rows"):
                # Append non-palindromic proxy candidates from the same credible set sorted by |Z|/PIP
                l_sorted = sorted(
                    qdet["locus_rows"],
                    key=lambda lr: (-(lr.get("posteriorProbability") or 0.0), lr.get("pValueExponent") or 0, lr.get("pValueMantissa") or 1.0),
                )
                cand_rows.extend(l_sorted[:15])

            picked = None
            for cr in cand_rows:
                cv = cr.get("variant") or {}
                cpos = int(cv.get("position") or 0)
                c_ea = str(cv.get("alternateAllele") or "").upper()
                c_oa = str(cv.get("referenceAllele") or "").upper()
                if not (c_start <= cpos <= c_end) or str(cv.get("chromosome") or chrom) != chrom:
                    continue
                # Check allele-harmonizable presence in reference GWAS (avoids dropped palindromic A/T or C/G leads)
                matched_gw = False
                for gw in ref_pos_map.get(cpos, []):
                    hb, _ = harmonize_beta(float(cr["beta"]), c_ea, c_oa, gw["ea"], gw["oa"], gw.get("eaf"))
                    if hb is not None:
                        matched_gw = True
                        break
                if matched_gw:
                    picked = (cr, cv, cpos, c_ea, c_oa)
                    break

            if picked is None:
                continue
            cr, cv, pos, ea, oa = picked
            if any(abs(pos - p0) < 100_000 for p0 in seen_pos):
                continue
            beta = float(cr["beta"])
            pval, se = se_from_beta_p(beta, cr.get("pValueMantissa"), cr.get("pValueExponent"))
            if cr.get("standardError") and float(cr["standardError"]) > 0:
                se = float(cr["standardError"])
            if not math.isfinite(se) or se <= 0:
                continue
            vid = str(cv.get("id") or "")
            vc = conseq_map.get(vid) or {}
            seen_pos.append(pos)
            ivs.append({
                "variant_id": vid, "rsid": (cv.get("rsIds") or [None])[0], "pos": pos, "ea": ea, "oa": oa,
                "beta": beta, "se": se, "p": pval, "eaf": r.get("eaf"),
                "study_id": r.get("studyId"), "biosample": r.get("biosample"),
                "is_pav_missense": bool(vc.get("is_pav_missense", False)),
                "consequence": vc.get("most_severe_consequence", ""),
            })
        return ivs

    def build_gtex_ivs() -> list[dict[str, Any]]:
        eqtls = [e for e in (gtex_res.get("muscle_eqtls") or []) if e.get("nes") is not None and e.get("pValue") is not None]
        eqtls.sort(key=lambda e: float(e["pValue"]))
        ivs: list[dict[str, Any]] = []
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
            ivs.append({
                "variant_id": ot_vid, "rsid": e.get("snpId"), "pos": pos, "ea": parts[3], "oa": parts[2],
                "beta": nes, "se": se, "p": pv, "eaf": e.get("maf"),
                "study_id": "GTEx_v10_Muscle_Skeletal", "biosample": "Muscle_Skeletal",
                "is_pav_missense": bool(vc.get("is_pav_missense", False)),
                "consequence": vc.get("most_severe_consequence", ""),
            })
        return ivs

    iv_sets = {
        "ot_muscle_eqtl": build_ot_ivs("eqtl", "muscle"),
        "ot_fibroblast_eqtl": build_ot_ivs("eqtl", "fibroblast"),
        "ot_ukb_ppp_pqtl": build_ot_ivs("pqtl", None),
        "gtex_v10_muscle_eqtl": build_gtex_ivs(),
    }

    mr_results: dict[str, Any] = {}
    for exp_name, ivs in iv_sets.items():
        if not ivs:
            mr_results[exp_name] = {"n_ivs_raw": 0}
            continue
        exp_out: dict[str, Any] = {
            "n_ivs_raw": len(ivs),
            "n_pav_missense_ivs": sum(1 for iv in ivs if iv["is_pav_missense"]),
            "ivs": ivs,
            "outcomes": {},
        }
        for out_sid in EBI_TABIX_STUDIES:
            pos_map = gwas_idx[out_sid]
            for subset_lbl, subset_ivs in [("all_ivs", ivs), ("non_pav_loo", [iv for iv in ivs if not iv["is_pav_missense"]])]:
                if subset_lbl == "non_pav_loo" and exp_out["n_pav_missense_ivs"] == 0:
                    continue
                bx_l, sx_l, by_l, sy_l, eaf_l = [], [], [], [], []
                for iv in subset_ivs:
                    for gw in pos_map.get(iv["pos"], []):
                        hb, _ = harmonize_beta(iv["beta"], iv["ea"], iv["oa"], gw["ea"], gw["oa"], gw.get("eaf"))
                        if hb is None:
                            continue
                        bx_l.append(hb)
                        sx_l.append(iv["se"])
                        by_l.append(gw["beta"])
                        sy_l.append(gw["se"])
                        eaf_l.append(gw["eaf"] if gw.get("eaf") is not None else float("nan"))
                        break
                res_mr = two_sample_mr_suite(
                    np.array(bx_l, dtype=np.float64),
                    np.array(sx_l, dtype=np.float64),
                    np.array(by_l, dtype=np.float64),
                    np.array(sy_l, dtype=np.float64),
                    np.array(eaf_l, dtype=np.float64) if eaf_l else None,
                )
                exp_out["outcomes"].setdefault(out_sid, {})[subset_lbl] = res_mr
        mr_results[exp_name] = exp_out

    abf_colocs: list[dict[str, Any]] = []
    gtex_eqtls = gtex_res.get("muscle_eqtls") or []
    gtex_by_pos: dict[int, dict[str, Any]] = {}
    for e in gtex_eqtls:
        vid = str(e.get("variantId") or "").split("_")
        if len(vid) >= 4 and e.get("nes") is not None and e.get("pValue") is not None:
            p_i = int(e.get("pos") or vid[1])
            gtex_by_pos[p_i] = {
                "pos": p_i, "ea": vid[3].upper(), "oa": vid[2].upper(),
                "beta": float(e["nes"]), "p": float(e["pValue"]),
            }

    for out_sid in EBI_TABIX_STUDIES:
        pos_map = gwas_idx[out_sid]
        if len(gtex_by_pos) >= 5:
            b1_l, v1_l, b2_l, v2_l = [], [], [], []
            for p_i, qe in gtex_by_pos.items():
                z_abs = float(stats.norm.isf(max(1e-300, qe["p"]) / 2.0))
                q_se = abs(qe["beta"]) / z_abs if z_abs > 0 else float("nan")
                if not math.isfinite(q_se) or q_se <= 0:
                    continue
                for gw in pos_map.get(p_i, []):
                    hb, _ = harmonize_beta(qe["beta"], qe["ea"], qe["oa"], gw["ea"], gw["oa"], gw.get("eaf"))
                    if hb is not None and gw["se"] > 0:
                        b1_l.append(hb)
                        v1_l.append(q_se ** 2)
                        b2_l.append(gw["beta"])
                        v2_l.append(gw["se"] ** 2)
                        break
            if len(b1_l) >= 5:
                abf = wakefield_coloc_abf(np.array(b1_l), np.array(v1_l), np.array(b2_l), np.array(v2_l))
                abf_colocs.append({
                    "qtl_source": "GTEx_v10_Muscle_Skeletal_sig_eQTLs",
                    "outcome_study": out_sid,
                    "coloc_scope": "gtex_sig_eqtl_cis_intersect_abf",
                    **abf,
                })

        for sl_id, qdet in (ot_res.get("qtl_loci_details") or {}).items():
            lrows = qdet.get("locus_rows") or []
            if len(lrows) < 5:
                continue
            b1_l, v1_l, b2_l, v2_l = [], [], [], []
            for lr in lrows:
                lv = lr.get("variant") or {}
                lpos = lv.get("position")
                lb = lr.get("beta")
                lse = lr.get("standardError")
                if lpos is None or lb is None:
                    continue
                if not lse or lse <= 0:
                    _, lse = se_from_beta_p(float(lb), lr.get("pValueMantissa"), lr.get("pValueExponent"))
                if not math.isfinite(lse) or lse <= 0:
                    continue
                for gw in pos_map.get(int(lpos), []):
                    hb, _ = harmonize_beta(float(lb), str(lv["alternateAllele"]), str(lv["referenceAllele"]), gw["ea"], gw["oa"], gw.get("eaf"))
                    if hb is not None and gw["se"] > 0:
                        b1_l.append(hb)
                        v1_l.append(float(lse) ** 2)
                        b2_l.append(gw["beta"])
                        v2_l.append(gw["se"] ** 2)
                        break
            if len(b1_l) >= 5:
                abf = wakefield_coloc_abf(np.array(b1_l), np.array(v1_l), np.array(b2_l), np.array(v2_l))
                abf_colocs.append({
                    "qtl_source": f"{qdet['studyType']}::{qdet['biosample'] or qdet['studyId']} ({sl_id})",
                    "outcome_study": out_sid,
                    "coloc_scope": "credible_set_subset_abf",
                    **abf,
                })

    return {
        "executed": True,
        "cis_window": f"chr{chrom}:{c_start}-{c_end}",
        "ebi_cis_variant_counts": {sid: gwas_win[sid].get("n_variants", 0) for sid in EBI_TABIX_STUDIES},
        "two_sample_mr": mr_results,
        "wakefield_abf_colocs": sorted(abf_colocs, key=lambda x: -x["PP.H4"]),
    }


def download_cif_to_workspace(pdb_id: str) -> dict[str, Any]:
    """Download primary WT human .cif into workspace/02_omics_structure/raw_evidence/pdb/ (D8-2)."""
    import hashlib
    dest = PDB_CIF_DIR / f"{pdb_id.upper()}.cif"
    if not dest.exists() or dest.stat().st_size == 0:
        resp = http_get_retry(f"https://files.rcsb.org/download/{pdb_id.upper()}.cif", timeout=(15, 45), retries=3)
        resp.raise_for_status()
        dest.write_bytes(resp.content)
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    return {
        "pdb_id": pdb_id.upper(),
        "local_cif_path": str(dest.relative_to(ROOT_DIR)).replace("\\", "/"),
        "size_bytes": int(dest.stat().st_size),
        "sha256": digest,
    }


def determine_direction_and_score(
    symbol: str,
    f1_cand: dict[str, Any],
    f2_deconv: dict[str, Any],
    ot_res: dict[str, Any],
    gtex_res: dict[str, Any],
    pdb_res: dict[str, Any],
    tabix_res: dict[str, Any],
    chembl_res: dict[str, Any],
) -> dict[str, Any]:
    """Synthesize D8-1..D8-4 strict triple-gate evaluation with zero silent conflict suppression."""
    grip_signals: list[dict[str, Any]] = []
    height_mr_min_p = 1.0
    any_pav_collapsed = False
    max_mr_k_ivs = 0

    if tabix_res.get("executed"):
        for exp_name, exp_data in (tabix_res.get("two_sample_mr") or {}).items():
            outs = exp_data.get("outcomes") or {}
            n_pav = int(exp_data.get("n_pav_missense_ivs") or 0)
            for g_sid in ("GCST90691861", "GCST90692812"):
                all_m = (outs.get(g_sid) or {}).get("all_ivs") or {}
                non_pav_m = (outs.get(g_sid) or {}).get("non_pav_loo")
                eff_m = non_pav_m if (n_pav > 0 and non_pav_m is not None) else all_m
                if n_pav > 0 and all_m.get("primary_p", 1.0) < 0.05 and (non_pav_m is None or non_pav_m.get("primary_p", 1.0) >= 0.05):
                    any_pav_collapsed = True
                if eff_m.get("n_ivs", 0) >= 1 and eff_m.get("primary_p", 1.0) < 0.05 and eff_m.get("primary_beta") is not None:
                    max_mr_k_ivs = max(max_mr_k_ivs, int(eff_m["n_ivs"]))
                    grip_signals.append({
                        "source": exp_name, "outcome": g_sid, "n_ivs": eff_m["n_ivs"],
                        "non_pav_guarded": n_pav == 0 or (non_pav_m is not None and non_pav_m.get("primary_p", 1.0) < 0.05),
                        "beta": float(eff_m["primary_beta"]), "se": float(eff_m["primary_se"]), "p": float(eff_m["primary_p"]),
                        "implied_direction": "INHIBITION" if float(eff_m["primary_beta"]) < 0 else "ACTIVATION",
                    })
            hm = (outs.get("GCST90691864") or {}).get("non_pav_loo") or (outs.get("GCST90691864") or {}).get("all_ivs") or {}
            if hm.get("n_ivs", 0) >= 1:
                height_mr_min_p = min(height_mr_min_p, float(hm.get("primary_p", 1.0)))

    coloc_dir_signals: list[dict[str, Any]] = []
    for c in ot_res.get("qtl_gwas_colocs") or []:
        if (
            c["h4"] >= 0.50
            and c.get("gwas_variant_id")
            and c.get("gwas_variant_id") == c.get("qtl_variant_id")
            and c.get("qtl_beta") is not None
            and c.get("gwas_beta") is not None
        ):
            qb = float(c["qtl_beta"])
            gb = float(c["gwas_beta"])
            good_sign = FUNCTIONAL_STUDY_IDS[c["gwas_study_id"]]["good_sign"]
            mr_sign = (gb / qb) * good_sign
            coloc_dir_signals.append({
                "study_id": c["gwas_study_id"], "qtl_type": c["qtl_type"],
                "biosample": c["qtl_biosample"], "h4": c["h4"],
                "implied_direction": "INHIBITION" if mr_sign < 0 else "ACTIVATION",
            })

    # D8-4: Strict conflict circuit-breaker (NO silent muscle_votes override when eQTL vs pQTL conflict!)
    all_dir_votes = [x["implied_direction"] for x in grip_signals] + [x["implied_direction"] for x in coloc_dir_signals]
    n_inh = sum(1 for d in all_dir_votes if d == "INHIBITION")
    n_act = sum(1 for d in all_dir_votes if d == "ACTIVATION")
    eqtl_dirs = {x["implied_direction"] for x in grip_signals if "eqtl" in x["source"]}
    pqtl_dirs = {x["implied_direction"] for x in grip_signals if "pqtl" in x["source"]}
    if n_inh > 0 and n_act > 0:
        req_dir = "AMBIGUOUS_CONFLICT"
    elif n_inh > 0:
        req_dir = "INHIBITION"
    elif n_act > 0:
        req_dir = "ACTIVATION"
    else:
        req_dir = "NO_SIGNIFICANT_QTL_MR"

    best_ot_h4 = max((c["h4"] for c in (ot_res.get("qtl_gwas_colocs") or [])), default=0.0)
    best_ot_muscle_pqtl_h4 = max(
        (c["h4"] for c in (ot_res.get("qtl_gwas_colocs") or []) if c["qtl_type"] == "pqtl" or "muscle" in str(c["qtl_biosample"] or "").lower() or "fibroblast" in str(c["qtl_biosample"] or "").lower()),
        default=0.0,
    )
    # D8-3: Explicitly separate full-window GTEx cis-intersect ABF from credible_set_subset_abf
    best_full_abf_grip_h4 = max(
        (
            a["PP.H4"] for a in (tabix_res.get("wakefield_abf_colocs") or [])
            if a["outcome_study"] in ("GCST90691861", "GCST90692812")
            and a.get("coloc_scope") == "gtex_sig_eqtl_cis_intersect_abf"
        ),
        default=0.0,
    )
    best_subset_abf_grip_h4 = max(
        (
            a["PP.H4"] for a in (tabix_res.get("wakefield_abf_colocs") or [])
            if a["outcome_study"] in ("GCST90691861", "GCST90692812")
            and a.get("coloc_scope") == "credible_set_subset_abf"
        ),
        default=0.0,
    )
    best_full_window_coloc_h4 = max(best_ot_h4, best_full_abf_grip_h4)

    best_full_abf_height_h4 = max(
        (
            a["PP.H4"] for a in (tabix_res.get("wakefield_abf_colocs") or [])
            if a["outcome_study"] == "GCST90691864"
            and a.get("coloc_scope") == "gtex_sig_eqtl_cis_intersect_abf"
        ),
        default=0.0,
    )
    best_any_abf_height_h4 = max(
        (a["PP.H4"] for a in (tabix_res.get("wakefield_abf_colocs") or []) if a["outcome_study"] == "GCST90691864"),
        default=0.0,
    )
    min_grip_mr_p = min((x["p"] for x in grip_signals), default=1.0)
    max_height_h4 = max(ot_res.get("max_height_h4", 0.0), best_any_abf_height_h4)
    max_bmi_h4 = ot_res.get("max_bmi_h4", 0.0)
    max_disease_h4 = ot_res.get("max_disease_h4", 0.0)

    age_dir = f2_deconv.get("aging_frailty_consensus", "NONE_SIG")
    ex_dir = f2_deconv.get("exercise_consensus", "NONE_SIG")
    transcript_concordant = (
        (req_dir == "INHIBITION" and (age_dir == "UP_IN_AGING_FRAILTY" or ex_dir == "DOWN_WITH_RT"))
        or (req_dir == "ACTIVATION" and (age_dir == "DOWN_IN_AGING_FRAILTY" or ex_dir == "UP_WITH_RT"))
    )

    sm_labels = set(f1_cand.get("sm_tractability_labels") or [])
    has_strict_sm = bool(sm_labels & STRICT_SM_LABELS)
    safety_events = f1_cand.get("safety_liabilities") or []

    veto_reasons: list[str] = []
    if symbol in PERMANENT_KILL_LIST:
        veto_reasons.append("PERMANENT_KILL_LIST")
    if f1_cand["n_gwas_studies"] == 0:
        veto_reasons.append("NO_GWS_FUNCTIONAL_GWAS")
    if not f2_deconv.get("passes_w1b_g2_deconv"):
        veto_reasons.append("FAILED_DECONVOLUTION_FDR05")
    if not has_strict_sm:
        veto_reasons.append(f"STRICT_SM_TRACTABILITY_FAILED ({sorted(sm_labels)})")
    if pdb_res.get("n_wt_human_le_2_8A", 0) == 0:
        veto_reasons.append("NO_WT_HUMAN_PDB_LE_2_8A")
    if req_dir not in ("INHIBITION", "ACTIVATION"):
        veto_reasons.append(f"DIRECTIONALITY_{req_dir}")
    else:
        if req_dir == "INHIBITION" and chembl_res.get("n_potent_inhibitors_exact", 0) == 0:
            veto_reasons.append(f"CHEMBL_NO_DIRECTION_MATCHED_INHIBITOR (tid={chembl_res.get('target_chembl_id')}, exact={chembl_res.get('n_exact_activities', 0)})")
        elif req_dir == "ACTIVATION" and chembl_res.get("n_potent_activators_exact", 0) == 0:
            veto_reasons.append(f"CHEMBL_NO_DIRECTION_MATCHED_ACTIVATOR (tid={chembl_res.get('target_chembl_id')}, exact={chembl_res.get('n_exact_activities', 0)})")
    if best_full_window_coloc_h4 < 0.70:
        veto_reasons.append(f"FAILED_FULL_WINDOW_COLOC_H4_LT_070 (full_H4={best_full_window_coloc_h4:.3f}, subset_only={best_subset_abf_grip_h4:.3f})")
    if max_height_h4 >= 0.70:
        veto_reasons.append(f"HEIGHT_PLEIOTROPY_H4_GE_070 (H4_height={max_height_h4:.3f})")
    if max_bmi_h4 >= 0.70:
        veto_reasons.append(f"BMI_PLEIOTROPY_H4_GE_070 (H4_bmi={max_bmi_h4:.3f})")
    if len(safety_events) >= 2:
        veto_reasons.append(f"SAFETY_LIABILITIES_GE2 ({len(safety_events)})")
    for se in safety_events:
        ev = str(se.get("event") or "").lower()
        if any(w in ev for w in ("seizure", "convulsion", "cardiac", "arrhythmia", "respiratory", "fatal", "malignant", "paralysis", "anorexia")):
            veto_reasons.append(f"SEVERE_SAFETY_FLAG:{se.get('event')}")

    score = 0.0
    if not veto_reasons:
        score += 3.5 if best_full_window_coloc_h4 >= 0.80 else 2.5
        score += 3.0 if max_mr_k_ivs >= 2 else 1.5
        score += 2.5 if f1_cand.get("has_lowgrip_or_frailty_gws") else 0.0
        score += min(2.0, 0.7 * f1_cand.get("n_gwas_studies", 0))
        score += min(2.5, 0.8 * f2_deconv.get("n_sig_cohorts_fdr05", 0))
        score += 2.0 if req_dir == "INHIBITION" else 0.3
        score += 1.5 if transcript_concordant else 0.0
        score += 1.5 if pdb_res.get("primary_pdb_has_ligand") else 0.5
        score += 1.0 if "High-Quality Pocket" in sm_labels or "Approved Drug" in sm_labels else 0.0
        score += 0.5 if len(safety_events) == 0 else -1.0
        if gtex_res.get("muscle_skeletal_tpm", 0.0) < 1.0:
            score -= 2.0

    return {
        "required_pharmacological_direction": req_dir,
        "has_strict_sm_tractability": has_strict_sm,
        "eqtl_pqtl_conflict_detected": bool(eqtl_dirs and pqtl_dirs and eqtl_dirs != pqtl_dirs),
        "max_mr_k_ivs": max_mr_k_ivs,
        "single_iv_wald_only": max_mr_k_ivs <= 1,
        "best_coloc_pp_h4": best_full_window_coloc_h4,
        "best_full_window_coloc_h4": best_full_window_coloc_h4,
        "best_ot_qtl_func_h4": best_ot_h4,
        "best_ot_muscle_fib_pqtl_h4": best_ot_muscle_pqtl_h4,
        "best_full_window_abf_grip_h4": best_full_abf_grip_h4,
        "best_subset_abf_grip_h4": best_subset_abf_grip_h4,
        "best_wakefield_abf_grip_h4": best_full_abf_grip_h4,
        "min_grip_mr_p": min_grip_mr_p,
        "grip_mr_signals_count": len(grip_signals),
        "grip_mr_signals": grip_signals,
        "coloc_dir_signals": coloc_dir_signals,
        "any_pav_collapsed": any_pav_collapsed,
        "max_height_h4": max_height_h4,
        "best_full_abf_height_h4": best_full_abf_height_h4,
        "max_bmi_h4": max_bmi_h4,
        "max_disease_h4": max_disease_h4,
        "transcriptomic_direction_concordant": transcript_concordant,
        "n_safety_liabilities": len(safety_events),
        "veto_reasons": veto_reasons,
        "passes_all_gates": len(veto_reasons) == 0,
        "priority_score": round(score, 4),
    }


def run_pipeline(dry_run: bool = False) -> dict[str, Any]:
    """Execute Two-Pass Round 2 Filter 1B + Filter 3 pipeline across ALL 39 strict-SM Filter 1+2 survivors + Round 1 shortlist + prior probes."""
    if dry_run:
        t_x = torch.tensor([0.12, -0.05], dtype=torch.float64, device=DEVICE)
        t_y = torch.tensor([-0.03, 0.015], dtype=torch.float64, device=DEVICE)
        mr_s = two_sample_mr_suite(t_x.numpy(), np.array([0.02, 0.015]), t_y.numpy(), np.array([0.006, 0.005]))
        col_s = wakefield_coloc_abf(np.array([0.12, 0.01]), np.array([0.02 ** 2, 0.03 ** 2]), np.array([-0.03, 0.002]), np.array([0.006 ** 2, 0.02 ** 2]))
        return {
            "dry_run": True,
            "is_local": IS_LOCAL,
            "device": str(DEVICE),
            "batch_size": BATCH_SIZE,
            "num_workers": NUM_WORKERS,
            "data_limit": DATA_LIMIT,
            "mr_smoke_beta": mr_s["primary_beta"],
            "abf_smoke_pp_h4": col_s["PP.H4"],
            "bmi_regex_excludes_weighted_gwa": not bool(BMI_REGEX.search("height (weighted gwa)")),
        }

    screen = json.loads(IN_SCREEN_JSON.read_text(encoding="utf-8"))
    f1_cands = screen["filter1a_gwas"]["candidates_by_symbol"]
    f2_deconvs = screen["filter2_deconvolution"]["deconv_by_symbol"]
    survivors = screen["filter1_2_survivors"]

    # Round 2 Scope: ALL 39 strict-SM Filter 1+2 survivors + Round 1 shortlist (JUND, ACBD4) + 4 prior probes
    strict_sm_survivors = [s["symbol"] for s in survivors if set(s["sm_labels"]) & STRICT_SM_LABELS]
    round1_shortlist = ["ALDH1A2", "JUND", "ACBD4", "METAP1D", "CA3"]
    pass1_symbols = sorted({*strict_sm_survivors, *round1_shortlist, *PRIOR_PROBES})

    # Pass 1: Persistent-session dual-checked PDB + GTEx v10 + OT QTL/coloc + live ChEMBL exact (=) direction check
    pass1_cache: dict[str, tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]] = {}
    pass2_candidates: list[str] = []
    for idx_g, sym in enumerate(pass1_symbols, 1):
        cinfo = f1_cands[sym]
        eid = cinfo["ensembl_id"]
        uid = cinfo.get("uniprot_id")
        pdb_res = fetch_pdb_wt_audit(sym, uid)
        gtex_res = fetch_gtex_v10_profile(sym, eid)
        ot_res = fetch_ot_target_qtls_and_colocs(sym, eid, cinfo.get("gwas_hits") or [])
        chembl_res = fetch_chembl_direction_audit(sym, uid)
        pass1_cache[sym] = (ot_res, gtex_res, pdb_res, chembl_res)

        has_qtl = (ot_res["n_muscle_eqtl_cs"] + ot_res["n_pqtl_cs"] + gtex_res["n_muscle_eqtls_sig"] + len(ot_res["qtl_gwas_colocs"])) > 0
        run_tabix = (
            sym in PRIOR_PROBES
            or sym in round1_shortlist
            or (pdb_res["n_wt_human_le_2_8A"] >= 1 and has_qtl)
        )
        if run_tabix:
            pass2_candidates.append(sym)
        print(
            f"[Pass1 {idx_g:2d}/{len(pass1_symbols)}] {sym:10s} | WT_PDB={pdb_res['n_wt_human_le_2_8A']:2d} ({str(pdb_res['primary_pdb_id']):4s}) | ChEMBL(inh={chembl_res['n_potent_inhibitors_exact']},act={chembl_res['n_potent_activators_exact']}) | mQTL={gtex_res['n_muscle_eqtls_sig']:3d} OTcoloc={len(ot_res['qtl_gwas_colocs']):2d} | Tabix={'YES' if run_tabix else 'skip'}",
            flush=True,
        )

    # Pass 2: EBI Tabix full cis-window MR + non-PAV LOO + Wakefield ABF + Height pleiotropy
    for sid in EBI_TABIX_STUDIES:
        init_ebi_study_index(sid)

    audits: dict[str, Any] = {}
    for sym in pass1_symbols:
        cinfo = f1_cands[sym]
        dinfo = f2_deconvs[sym]
        eid = cinfo["ensembl_id"]
        uid = cinfo.get("uniprot_id")
        ot_res, gtex_res, pdb_res, chembl_res = pass1_cache[sym]

        if sym in pass2_candidates:
            print(f"[Pass2 {pass2_candidates.index(sym)+1:2d}/{len(pass2_candidates)}] EBI Tabix MR/ABF for {sym} ...", flush=True)
            tabix_res = run_ebi_tabix_mr_and_abf(sym, cinfo.get("genomic_location"), ot_res, gtex_res)
        else:
            tabix_res = {"executed": False, "reason": "no_wt_human_pdb_or_no_qtl"}

        verdict = determine_direction_and_score(sym, cinfo, dinfo, ot_res, gtex_res, pdb_res, tabix_res, chembl_res)
        local_cif_info = None
        if verdict["passes_all_gates"] and pdb_res.get("primary_pdb_id"):
            try:
                local_cif_info = download_cif_to_workspace(pdb_res["primary_pdb_id"])
            except Exception as exc:
                local_cif_info = {"error": str(exc)}

        audits[sym] = {
            "symbol": sym,
            "ensembl_id": eid,
            "uniprot_id": uid,
            "candidate_track": cinfo["candidate_track"],
            "in_strict_sm_39": sym in strict_sm_survivors,
            "gwas_studies": cinfo["gwas_studies"],
            "n_gwas_studies": cinfo["n_gwas_studies"],
            "has_lowgrip_or_frailty_gws": cinfo["has_lowgrip_or_frailty_gws"],
            "max_l2g": cinfo["max_l2g"],
            "sm_tractability_labels": cinfo["sm_tractability_labels"],
            "safety_liabilities": cinfo["safety_liabilities"],
            "chembl_audit": chembl_res,
            "deconv_summary": {
                "min_adj_fdr": dinfo["min_adj_fdr"],
                "n_sig_cohorts_fdr05": dinfo["n_sig_cohorts_fdr05"],
                "sig_cohorts_fdr05": dinfo["sig_cohorts_fdr05"],
                "best_adj_contrast": dinfo["best_adj_contrast"],
                "aging_frailty_consensus": dinfo["aging_frailty_consensus"],
                "exercise_consensus": dinfo["exercise_consensus"],
                "gse130646_primary_cell_type": dinfo["gse130646_sc_localization"]["gse130646_primary_cell_type"],
            },
            "ot_qtl_coloc": {
                "n_ot_qtl_credible_sets": ot_res["n_ot_qtl_credible_sets"],
                "n_muscle_eqtl_cs": ot_res["n_muscle_eqtl_cs"],
                "n_pqtl_cs": ot_res["n_pqtl_cs"],
                "qtl_gwas_colocs": ot_res["qtl_gwas_colocs"],
                "variant_consequences": ot_res["variant_consequences"],
                "top_height_coloc": ot_res["top_height_coloc"],
                "top_bmi_coloc": ot_res["top_bmi_coloc"],
                "top_disease_coloc": ot_res.get("top_disease_coloc"),
                "disease_pleiotropy_colocs": ot_res.get("disease_pleiotropy_colocs", []),
            },
            "gtex_v10": {k: v for k, v in gtex_res.items() if k != "muscle_eqtls"},
            "pdb_wt_audit": pdb_res,
            "local_cif_artifact": local_cif_info,
            "tabix_mr_coloc": {k: v for k, v in tabix_res.items()},
            "synthesis": verdict,
        }

    clean_passing = [a for a in audits.values() if a["synthesis"]["passes_all_gates"]]
    clean_passing.sort(key=lambda a: (-a["synthesis"]["priority_score"], -a["synthesis"]["best_full_window_coloc_h4"], a["deconv_summary"]["min_adj_fdr"]))

    shortlist_symbols = [a["symbol"] for a in clean_passing[:5]]
    out = sanitize_floats({
        "schema_version": "2.5.3",
        "round": 2,
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "strict_sm_39_symbols": strict_sm_survivors,
        "deep_audited_count": len(pass1_symbols),
        "deep_audited_symbols": pass1_symbols,
        "tabix_audited_symbols": pass2_candidates,
        "clean_passing_count": len(clean_passing),
        "ranked_clean_passing_symbols": [a["symbol"] for a in clean_passing],
        "shortlist_symbols": shortlist_symbols,
        "audits": audits,
    })
    OUT_JSON_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 1B Round 2 Filter 1B + Filter 3 MR, Coloc, ChEMBL & PDB Screen")
    parser.add_argument("--dry-run", action="store_true", help="Run 1-batch local smoke test")
    args = parser.parse_args()
    res = run_pipeline(dry_run=args.dry_run)
    if args.dry_run:
        print(json.dumps(res, indent=2))
        return
    summary_rows = []
    for sym in res["ranked_clean_passing_symbols"]:
        a = res["audits"][sym]
        s = a["synthesis"]
        summary_rows.append({
            "symbol": sym,
            "score": s["priority_score"],
            "dir": s["required_pharmacological_direction"],
            "full_h4": s["best_full_window_coloc_h4"],
            "subset_h4": s["best_subset_abf_grip_h4"],
            "min_mr_p": s["min_grip_mr_p"],
            "k_ivs": s["max_mr_k_ivs"],
            "max_ht_h4": s["max_height_h4"],
            "max_bmi_h4": s["max_bmi_h4"],
            "chembl_inh": a["chembl_audit"]["n_potent_inhibitors_exact"],
            "chembl_act": a["chembl_audit"]["n_potent_activators_exact"],
            "pdb": a["pdb_wt_audit"]["primary_pdb_id"],
            "wt": a["pdb_wt_audit"]["primary_pdb_is_wt"],
        })
    print(json.dumps({
        "strict_sm_39_count": len(res["strict_sm_39_symbols"]),
        "deep_audited": res["deep_audited_count"],
        "tabix_audited": len(res["tabix_audited_symbols"]),
        "clean_passing": res["clean_passing_count"],
        "ranked_clean_passing": summary_rows,
        "round1_shortlist_re_audit": {
            sym: {
                "dir": res["audits"][sym]["synthesis"]["required_pharmacological_direction"],
                "full_h4": res["audits"][sym]["synthesis"]["best_full_window_coloc_h4"],
                "ht_h4": res["audits"][sym]["synthesis"]["max_height_h4"],
                "bmi_h4": res["audits"][sym]["synthesis"]["max_bmi_h4"],
                "wt_pdb": res["audits"][sym]["pdb_wt_audit"]["n_wt_human_le_2_8A"],
                "chembl": res["audits"][sym]["chembl_audit"],
                "vetoes": res["audits"][sym]["synthesis"]["veto_reasons"],
            }
            for sym in ("ALDH1A2", "JUND", "ACBD4", "METAP1D", "CA3")
        },
        "prior_probes": {
            p: {
                "gwas": res["audits"][p]["n_gwas_studies"],
                "min_fdr": res["audits"][p]["deconv_summary"]["min_adj_fdr"],
                "pdb": res["audits"][p]["pdb_wt_audit"]["primary_pdb_id"],
                "vetoes": res["audits"][p]["synthesis"]["veto_reasons"],
            }
            for p in PRIOR_PROBES
        },
    }, indent=2))


if __name__ == "__main__":
    main()
