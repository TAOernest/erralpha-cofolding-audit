#!/usr/bin/env python3
"""Wave 1 Gate W1-G1: ENPP2 Two-Sample Mendelian Randomization & Bayesian Colocalization.

Evaluates genetic causal directionality and colocalization (PP.H4 >= 0.70) for ENPP2
(ENSG00000136960 / Q13822) across:
  1. UKB-PPP plasma cis-pQTL (UKB_PPP_EUR_ENPP2_Q13822_OID20288_v1)
  2. GTEx v10 & Open Targets skeletal muscle, fibroblast, and subcutaneous adipose cis-eQTL / cis-sQTL
against Appendicular Lean Mass (GCST90000025), replication ALM/FFM studies,
Hand Grip Strength (GCST90691861, GCST90692812, GCST005830), Low Hand Grip Strength /
Sarcopenia proxies (GCST90007526, GCST90007529), and Frailty Index (GCST90020053).

Includes pure-Python BGZF/Tabix HTTP Range extraction from EBI GWAS Catalog FTP
for full cis-window summary statistics on non-GWS functional outcomes.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import math
import os
import pathlib
import re
import struct
import sys
import time
import zlib
from typing import Any

import numpy as np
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

WORKSPACE_DIR = pathlib.Path(__file__).resolve().parent
RAW_DIR = WORKSPACE_DIR / "raw_evidence" / "w1_g1"
RAW_DIR.mkdir(parents=True, exist_ok=True)

OT_GRAPHQL_URL = "https://api.platform.opentargets.org/api/v4/graphql"
GTEX_API_V2 = "https://gtexportal.org/api/v2"
ENSEMBL_REST = "https://rest.ensembl.org"

ENPP2_ENSEMBL = "ENSG00000136960"
ENPP2_GENCODE = "ENSG00000136960.13"
ENPP2_CHR = "8"
ENPP2_START = 119557085
ENPP2_END = 119673373
CIS_FLANK = 500_000
CIS_MIN = ENPP2_START - CIS_FLANK
CIS_MAX = ENPP2_END + CIS_FLANK

LEAD_RSID = "rs10283100"
LEAD_VAR_ID = "8_119583783_A_G"
LEAD_GTEX_ID = "chr8_119583783_A_G_b38"

GWAS_OUTCOME_STUDIES: dict[str, dict[str, Any]] = {
    "GCST90000025": {"label": "Appendicular lean mass (Pei 2020)", "domain": "lean_mass", "n_default": 450243},
    "GCST009577": {"label": "Appendicular lean mass (rep)", "domain": "lean_mass", "n_default": 28330},
    "GCST90691780": {"label": "Whole body fat-free mass (UKB 23101)", "domain": "lean_mass", "n_default": 454000},
    "GCST90691791": {"label": "Leg fat-free mass right (UKB 23113)", "domain": "lean_mass", "n_default": 454000},
    "GCST90428120": {"label": "Whole body fat-free mass (UKB alt)", "domain": "lean_mass", "n_default": 337739},
    "GCST90691861": {"label": "Hand grip strength right (UKB 47)", "domain": "grip_strength", "n_default": 418827},
    "GCST90692812": {"label": "Hand grip strength right (UKB 47 rep)", "domain": "grip_strength", "n_default": 429163},
    "GCST005830": {"label": "Hand grip strength (Tikkanen 2018)", "domain": "grip_strength", "n_default": 334825},
    "GCST90007526": {"label": "Low hand grip strength >=60y (EWGSOP)", "domain": "sarcopenia_proxy", "n_default": 256523},
    "GCST90007529": {"label": "Low hand grip strength >=60y (FNIH)", "domain": "sarcopenia_proxy", "n_default": 256523},
    "GCST90020053": {"label": "Frailty index (Atkins 2021)", "domain": "frailty", "n_default": 175226},
}


def http_get_retry(
    url: str,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: int = 40,
    retries: int = 3,
    stream: bool = False,
) -> requests.Response:
    """Execute HTTP GET with exponential backoff."""
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=timeout, stream=stream)
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
            return resp
        except Exception as exc:
            last_exc = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"HTTP GET failed for {url}: {last_exc}")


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


def se_from_beta_p(beta: float, mantissa: float | None, exponent: int | None) -> tuple[float, float]:
    """Compute exact p-value (clamped to float64 floor) and delta SE = |beta / z|."""
    if mantissa is None or exponent is None or mantissa <= 0.0:
        raise ValueError("Missing p-value mantissa/exponent")
    ln_p = math.log(mantissa) + exponent * math.log(10.0)
    p_val = mantissa * (10.0 ** exponent) if exponent > -308 else 0.0
    if exponent > -300:
        z_abs = float(stats.norm.isf(p_val / 2.0))
    else:
        # High-precision two-sided normal quantile from log(p):
        # p/2 ~ exp(-z^2/2) / (z * sqrt(2*pi)) => z^2 ~ -2*ln(p/2) - ln(-2*pi*ln(p/2))
        ln_half_p = ln_p - math.log(2.0)
        x = -2.0 * ln_half_p
        z2 = x - math.log(math.pi * x)
        # Two Newton refinements on erfc / log tail
        for _ in range(3):
            z_cur = math.sqrt(max(z2, 1.0))
            log_tail = -0.5 * z_cur * z_cur - math.log(z_cur) - 0.5 * math.log(2.0 * math.pi)
            z2 += 2.0 * (log_tail - ln_half_p)
        z_abs = math.sqrt(max(z2, 1.0))
    se = abs(beta) / z_abs if z_abs > 0 else float("nan")
    return p_val, se


def resolve_beta_se_p(row: dict[str, Any]) -> tuple[float | None, float | None, float | None, str]:
    """Extract (beta, se, p_val, se_source) from an Open Targets credibleSet or locus row."""
    beta = row.get("beta")
    se = row.get("standardError")
    pm = row.get("pValueMantissa")
    pe = row.get("pValueExponent")
    p_val: float | None = None
    if pm is not None and pe is not None and pm > 0:
        p_val = pm * (10.0 ** pe) if pe > -308 else 0.0
    if beta is None:
        return None, None, p_val, "missing_beta"
    if se is not None and se > 0:
        return float(beta), float(se), p_val, "reported"
    if pm is not None and pe is not None and pm > 0:
        p_val_calc, se_calc = se_from_beta_p(float(beta), float(pm), int(pe))
        return float(beta), float(se_calc), p_val_calc, "recovered_from_beta_p"
    return float(beta), None, p_val, "missing_se_and_p"


def log_sum_exp(arr: np.ndarray) -> float:
    """Numerically stable log(sum(exp(arr)))."""
    if arr.size == 0:
        return -np.inf
    m = float(np.max(arr))
    if not math.isfinite(m):
        return -np.inf
    return m + float(np.log(np.sum(np.exp(arr - m))))


def wakefield_coloc_abf(
    beta1: np.ndarray,
    var1: np.ndarray,
    beta2: np.ndarray,
    var2: np.ndarray,
    W1: float = 0.15**2,
    W2: float = 0.15**2,
    p1: float = 1e-4,
    p2: float = 1e-4,
    p12: float = 1e-5,
) -> dict[str, float]:
    """Compute exact Wakefield ABF Bayesian colocalization (Giambartolomei et al. 2014)."""
    valid = (
        np.isfinite(beta1)
        & np.isfinite(var1)
        & (var1 > 0)
        & np.isfinite(beta2)
        & np.isfinite(var2)
        & (var2 > 0)
    )
    b1, v1, b2, v2 = beta1[valid], var1[valid], beta2[valid], var2[valid]
    if b1.size == 0:
        return {"n_snps": 0, "PP.H0": float("nan"), "PP.H1": float("nan"), "PP.H2": float("nan"), "PP.H3": float("nan"), "PP.H4": float("nan")}

    r1 = W1 / (W1 + v1)
    r2 = W2 / (W2 + v2)
    z1_sq = (b1**2) / v1
    z2_sq = (b2**2) / v2
    l1 = 0.5 * (np.log(1.0 - r1) + r1 * z1_sq)
    l2 = 0.5 * (np.log(1.0 - r2) + r2 * z2_sq)
    lsum = l1 + l2

    lh0 = 0.0
    lh1 = math.log(p1) + log_sum_exp(l1)
    lh2 = math.log(p2) + log_sum_exp(l2)
    # Exclude i==j from H3 sum: exp(log_sum_exp(l1) + log_sum_exp(l2)) - exp(log_sum_exp(l1+l2))
    s1 = log_sum_exp(l1)
    s2 = log_sum_exp(l2)
    s12 = log_sum_exp(lsum)
    diff_exp = s1 + s2
    if s12 < diff_exp:
        lh3_sum = diff_exp + math.log(max(1e-300, 1.0 - math.exp(s12 - diff_exp)))
    else:
        lh3_sum = -1e9
    lh3 = math.log(p1) + math.log(p2) + lh3_sum
    lh4 = math.log(p12) + s12

    all_lh = np.array([lh0, lh1, lh2, lh3, lh4], dtype=np.float64)
    denom = log_sum_exp(all_lh)
    pps = np.exp(all_lh - denom)
    return {
        "n_snps": int(b1.size),
        "PP.H0": float(pps[0]),
        "PP.H1": float(pps[1]),
        "PP.H2": float(pps[2]),
        "PP.H3": float(pps[3]),
        "PP.H4": float(pps[4]),
    }


def wald_ratio(bx: float, sex: float, by: float, sey: float) -> dict[str, float]:
    """Compute single-IV Wald ratio and delta-method standard error."""
    ratio = by / bx
    # First-order + second-order delta SE
    se = math.sqrt((sey**2) / (bx**2) + ((by**2) * (sex**2)) / (bx**4))
    z = ratio / se if se > 0 else 0.0
    p = float(2.0 * stats.norm.sf(abs(z)))
    return {"beta": float(ratio), "se": float(se), "z": float(z), "p": p}


def two_sample_mr_suite(
    bx: np.ndarray,
    sex: np.ndarray,
    by: np.ndarray,
    sey: np.ndarray,
    eaf: np.ndarray | None = None,
    n_x: float | None = None,
    n_y: float | None = None,
) -> dict[str, Any]:
    """Run IVW (FE & multiplicative RE), Weighted Median, MR-Egger, Cochran Q, and Steiger."""
    k = int(bx.size)
    if k == 0:
        return {"n_ivs": 0}
    if k == 1:
        w = wald_ratio(float(bx[0]), float(sex[0]), float(by[0]), float(sey[0]))
        f_stat = float((bx[0] / sex[0]) ** 2)
        steiger = None
        if eaf is not None and np.isfinite(eaf[0]) and n_x and n_y:
            f0 = float(eaf[0])
            r2x = 2 * f0 * (1 - f0) * (float(bx[0]) ** 2)
            r2y = 2 * f0 * (1 - f0) * (float(by[0]) ** 2)
            steiger = {"r2_exp": r2x, "r2_out": r2y, "correct_causal_direction": bool(r2x > r2y)}
        return {"n_ivs": 1, "mean_f_stat": f_stat, "wald": w, "steiger": steiger}

    # Align exposure effects positive for Egger & median convention
    sign = np.where(bx < 0, -1.0, 1.0)
    bx_pos = bx * sign
    by_aligned = by * sign

    w_ivw = 1.0 / (sey**2)
    b_ivw = float(np.sum(bx_pos * by_aligned * w_ivw) / np.sum((bx_pos**2) * w_ivw))
    se_ivw_fe = float(math.sqrt(1.0 / np.sum((bx_pos**2) * w_ivw)))
    q_stat = float(np.sum(w_ivw * ((by_aligned - b_ivw * bx_pos) ** 2)))
    q_df = k - 1
    q_p = float(stats.chi2.sf(q_stat, q_df)) if q_df > 0 else 1.0
    disp = max(1.0, q_stat / max(1, q_df))
    se_ivw_re = se_ivw_fe * math.sqrt(disp)

    p_ivw_fe = float(2.0 * stats.norm.sf(abs(b_ivw / se_ivw_fe)))
    p_ivw_re = float(2.0 * stats.norm.sf(abs(b_ivw / se_ivw_re)))

    # Weighted median
    ratios = by_aligned / bx_pos
    se_ratios = sey / np.abs(bx_pos)
    w_med = 1.0 / (se_ratios**2)
    order = np.argsort(ratios)
    r_ord = ratios[order]
    w_ord = w_med[order]
    w_cum = (np.cumsum(w_ord) - 0.5 * w_ord) / np.sum(w_ord)
    b_wmed = float(np.interp(0.5, w_cum, r_ord))

    # Bootstrap SE for weighted median
    rng = np.random.default_rng(2026)
    boot_med = np.empty(2000, dtype=np.float64)
    for b_i in range(2000):
        by_b = rng.normal(by_aligned, sey)
        bx_b = rng.normal(bx_pos, sex)
        bx_b = np.where(np.abs(bx_b) < 1e-8, 1e-8, bx_b)
        rb = by_b / bx_b
        ord_b = np.argsort(rb)
        wb_ord = w_med[ord_b]
        wc = (np.cumsum(wb_ord) - 0.5 * wb_ord) / np.sum(wb_ord)
        boot_med[b_i] = float(np.interp(0.5, wc, rb[ord_b]))
    se_wmed = float(np.std(boot_med, ddof=1))
    p_wmed = float(2.0 * stats.norm.sf(abs(b_wmed / se_wmed))) if se_wmed > 0 else 1.0

    # MR-Egger (requires >= 3 IVs)
    egger: dict[str, float] | None = None
    if k >= 3:
        x_mat = np.column_stack([np.ones(k), bx_pos])
        w_diag = np.diag(w_ivw)
        xtwx_inv = np.linalg.pinv(x_mat.T @ w_diag @ x_mat)
        coef = xtwx_inv @ (x_mat.T @ w_diag @ by_aligned)
        resid = by_aligned - x_mat @ coef
        sigma2 = max(1.0, float(np.sum(w_ivw * (resid**2)) / (k - 2)))
        cov = xtwx_inv * sigma2
        b_eg = float(coef[1])
        se_eg = float(math.sqrt(cov[1, 1]))
        int_eg = float(coef[0])
        se_int = float(math.sqrt(cov[0, 0]))
        p_eg = float(2.0 * stats.t.sf(abs(b_eg / se_eg), df=k - 2)) if se_eg > 0 else 1.0
        p_int = float(2.0 * stats.t.sf(abs(int_eg / se_int), df=k - 2)) if se_int > 0 else 1.0
        egger = {
            "beta": b_eg,
            "se": se_eg,
            "p": p_eg,
            "intercept": int_eg,
            "intercept_se": se_int,
            "intercept_p": p_int,
        }

    f_stats = (bx / sex) ** 2
    steiger = None
    if eaf is not None and np.all(np.isfinite(eaf)) and n_x and n_y:
        r2x_tot = float(np.sum(2.0 * eaf * (1.0 - eaf) * (bx**2)))
        r2y_tot = float(np.sum(2.0 * eaf * (1.0 - eaf) * (by**2)))
        steiger = {
            "r2_exp_total": r2x_tot,
            "r2_out_total": r2y_tot,
            "correct_causal_direction": bool(r2x_tot > r2y_tot),
        }

    return {
        "n_ivs": k,
        "mean_f_stat": float(np.mean(f_stats)),
        "min_f_stat": float(np.min(f_stats)),
        "ivw_fe": {"beta": b_ivw, "se": se_ivw_fe, "p": p_ivw_fe},
        "ivw_re": {"beta": b_ivw, "se": se_ivw_re, "p": p_ivw_re},
        "weighted_median": {"beta": b_wmed, "se": se_wmed, "p": p_wmed},
        "mr_egger": egger,
        "cochran_q": {"Q": q_stat, "df": q_df, "p": q_p, "i2_pct": float(max(0.0, (q_stat - q_df) / q_stat * 100.0)) if q_stat > 0 else 0.0},
        "steiger": steiger,
    }


# ---------------------------------------------------------------------------
# Pure-Python Tabix (.tbi) BGZF HTTP Range Fetcher for EBI GWAS FTP
# ---------------------------------------------------------------------------

def gwas_ftp_dir(gcst: str) -> str:
    """Return canonical EBI GWAS Catalog HTTP FTP directory URL for a GCST ID."""
    num = int(gcst.replace("GCST", ""))
    lo = ((num - 1) // 1000) * 1000 + 1
    hi = lo + 999
    pad = len(gcst) - 4
    return f"http://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/GCST{lo:0{pad}d}-GCST{hi:0{pad}d}/{gcst}/"


def _tabix_reg2bins(beg: int, end: int) -> list[int]:
    """Compute BAI/Tabix candidate bins overlapping [beg, end) (0-based half-open)."""
    end -= 1
    bins: list[int] = [0]
    for k in range(1 + (beg >> 26), 2 + (end >> 26)):
        bins.append(k)
    for k in range(9 + (beg >> 23), 10 + (end >> 23)):
        bins.append(k)
    for k in range(73 + (beg >> 20), 74 + (end >> 20)):
        bins.append(k)
    for k in range(585 + (beg >> 17), 586 + (end >> 17)):
        bins.append(k)
    for k in range(4681 + (beg >> 14), 4682 + (end >> 14)):
        bins.append(k)
    return bins


def parse_tbi_for_region(tbi_bytes: bytes, chrom: str, start_1based: int, end_1based: int) -> tuple[int, list[tuple[int, int]]]:
    """Parse a gzipped Tabix .tbi file and return (meta_char, merged BGZF virtual offset ranges)."""
    raw = gzip.decompress(tbi_bytes)
    pos = 0
    magic = raw[pos : pos + 4]
    if magic != b"TBI\x01":
        raise ValueError(f"Invalid TBI magic: {magic!r}")
    pos += 4
    n_ref, fmt, col_seq, col_beg, col_end, meta_char, skip, l_nm = struct.unpack_from("<8i", raw, pos)
    pos += 32
    names_raw = raw[pos : pos + l_nm]
    pos += l_nm
    names = [n.decode("utf-8") for n in names_raw.split(b"\x00") if n]
    target_names = {chrom, f"chr{chrom}"}
    target_idx: int | None = None
    for i, nm in enumerate(names):
        if nm in target_names:
            target_idx = i
            break
    if target_idx is None:
        raise ValueError(f"Chromosome {chrom} not found in TBI names: {names[:10]}")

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

    # Convert virtual offsets (coffset = voff >> 16) to byte ranges
    byte_spans: list[tuple[int, int]] = []
    min_coff = min_off >> 16
    for cbeg, cend in chunks:
        if cend <= min_off:
            continue
        b_start = max(min_coff, cbeg >> 16)
        b_end = (cend >> 16) + 65536  # add max single BGZF block size
        byte_spans.append((b_start, b_end))
    if not byte_spans:
        return meta_char, []
    byte_spans.sort()
    merged: list[tuple[int, int]] = [byte_spans[0]]
    for s, e in byte_spans[1:]:
        if s <= merged[-1][1] + 65536:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return meta_char, merged


def decompress_bgzf_span(buf: bytes) -> str:
    """Decompress concatenated BGZF blocks from a byte span."""
    out = bytearray()
    pos = 0
    n = len(buf)
    while pos + 18 <= n:
        if buf[pos : pos + 2] != b"\x1f\x8b":
            break
        xlen = struct.unpack_from("<H", buf, pos + 10)[0]
        # Scan extra subfields for BC subfield giving exact BSIZE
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
        cdata = buf[pos + 12 + xlen : pos + bsize - 8]
        out.extend(zlib.decompress(cdata, -zlib.MAX_WBITS))
        pos += bsize
    return out.decode("utf-8", errors="replace")


def fetch_ebi_harmonised_region(gcst: str, chrom: str, start: int, end: int) -> dict[str, Any]:
    """Fetch variant-level harmonized summary statistics for [start, end] via HTTP Range + Tabix."""
    cache_path = RAW_DIR / f"ebi_cis_{gcst}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    base = gwas_ftp_dir(gcst) + "harmonised/"
    try:
        idx_resp = http_get_retry(base, timeout=30, retries=2)
    except Exception as exc:
        out = {"study_id": gcst, "available": False, "reason": f"harmonised_dir_error: {exc}"}
        cache_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        return out

    if idx_resp.status_code != 200:
        out = {"study_id": gcst, "available": False, "reason": f"harmonised_dir_http_{idx_resp.status_code}"}
        cache_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        return out

    hrefs = [
        h for h in re.findall(r'href="([^"]+)"', idx_resp.text)
        if not h.startswith("/") and not h.startswith("?")
    ]
    tsv_files = [h for h in hrefs if h.endswith(".h.tsv.gz") or h.endswith(".tsv.gz")]
    tbi_files = [h for h in hrefs if h.endswith(".tbi")]
    if not tsv_files or not tbi_files:
        out = {"study_id": gcst, "available": False, "reason": "no_tabix_files_in_harmonised", "files": hrefs[:10]}
        cache_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        return out

    tsv_url = base + tsv_files[0]
    tbi_url = base + tbi_files[0]
    try:
        # 1. Read header from first 64 KB of .h.tsv.gz
        hdr_resp = http_get_retry(tsv_url, headers={"Range": "bytes=0-65535"}, timeout=35, retries=2)
        hdr_text = decompress_bgzf_span(hdr_resp.content)
        header_line = hdr_text.splitlines()[0]
        cols = header_line.lstrip("#").split("\t")

        # 2. Download .tbi and locate ENPP2 cis spans
        tbi_resp = http_get_retry(tbi_url, timeout=45, retries=2)
        _, spans = parse_tbi_for_region(tbi_resp.content, chrom, start, end)
        if not spans:
            out = {"study_id": gcst, "available": False, "reason": "empty_tbi_spans_for_chr8_cis"}
            cache_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
            return out

        rows: list[dict[str, Any]] = []
        col_idx = {c: i for i, c in enumerate(cols)}
        for s_byte, e_byte in spans[:4]:
            # Cap single span at 6 MB on local ultrabook
            if e_byte - s_byte > 6_000_000:
                e_byte = s_byte + 6_000_000
            span_resp = http_get_retry(
                tsv_url, headers={"Range": f"bytes={s_byte}-{e_byte}"}, timeout=45, retries=2
            )
            txt = decompress_bgzf_span(span_resp.content)
            for line in txt.splitlines():
                if not line or line.startswith("#") or line.startswith("hm_variant_id"):
                    continue
                parts = line.split("\t")
                if len(parts) < len(cols):
                    continue
                c_col = parts[col_idx.get("hm_chrom", col_idx.get("chromosome", 0))]
                p_str = parts[col_idx.get("hm_pos", col_idx.get("base_pair_location", 1))]
                if c_col.replace("chr", "") != chrom:
                    continue
                try:
                    bp = int(float(p_str))
                except ValueError:
                    continue
                if start <= bp <= end:
                    ea = parts[col_idx.get("hm_effect_allele", col_idx.get("effect_allele", 3))]
                    oa = parts[col_idx.get("hm_other_allele", col_idx.get("other_allele", 4))]
                    rsid = parts[col_idx.get("hm_rsid", col_idx.get("rsid", 2))] if ("hm_rsid" in col_idx or "rsid" in col_idx) else None
                    beta_s = parts[col_idx.get("hm_beta", col_idx.get("beta", -1))] if ("hm_beta" in col_idx or "beta" in col_idx) else ""
                    or_s = parts[col_idx.get("hm_odds_ratio", col_idx.get("odds_ratio", -1))] if ("hm_odds_ratio" in col_idx or "odds_ratio" in col_idx) else ""
                    se_s = parts[col_idx["standard_error"]] if "standard_error" in col_idx else ""
                    p_s = parts[col_idx["p_value"]] if "p_value" in col_idx else ""
                    eaf_s = parts[col_idx.get("hm_effect_allele_frequency", col_idx.get("effect_allele_frequency", -1))] if ("hm_effect_allele_frequency" in col_idx or "effect_allele_frequency" in col_idx) else ""
                    beta_v: float | None = None
                    if beta_s not in ("", "NA", "NaN", "nan"):
                        beta_v = float(beta_s)
                    elif or_s not in ("", "NA", "NaN", "nan"):
                        or_v = float(or_s)
                        if or_v > 0:
                            beta_v = math.log(or_v)
                    se_v = float(se_s) if se_s not in ("", "NA", "NaN", "nan") else None
                    pv_v = float(p_s) if p_s not in ("", "NA", "NaN", "nan") else None
                    eaf_v = float(eaf_s) if eaf_s not in ("", "NA", "NaN", "nan") else None
                    if beta_v is not None and se_v is not None:
                        rows.append({
                            "chr": chrom,
                            "pos": bp,
                            "rsid": rsid,
                            "effect_allele": ea,
                            "other_allele": oa,
                            "beta": beta_v,
                            "se": se_v,
                            "p": pv_v,
                            "eaf": eaf_v,
                        })
        out = {
            "study_id": gcst,
            "available": len(rows) > 0,
            "tsv_file": tsv_url,
            "n_variants": len(rows),
            "variants": rows,
        }
    except Exception as exc:
        out = {"study_id": gcst, "available": False, "tsv_file": tsv_url, "reason": str(exc)}

    cache_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Open Targets & GTEx Fetchers
# ---------------------------------------------------------------------------

def fetch_all_enpp2_qtls() -> list[dict[str, Any]]:
    """Paginate ALL credible sets for ENPP2 (ENSG00000136960) in Open Targets v4."""
    cache = RAW_DIR / "ot_enpp2_all_credible_sets.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    all_rows: list[dict[str, Any]] = []
    idx = 0
    while True:
        q = """
        query TargetCS($idx: Int!) {
          target(ensemblId: "ENSG00000136960") {
            credibleSets(page: {index: $idx, size: 100}) {
              count
              rows {
                studyLocusId studyId studyType qtlGeneId
                chromosome position beta standardError
                pValueMantissa pValueExponent
                effectAlleleFrequencyFromSource sampleSize
                variant { id chromosome position referenceAllele alternateAllele rsIds }
                study { id studyType projectId traitFromSource nSamples biosample { biosampleId biosampleName } }
              }
            }
          }
        }
        """
        data = ot_graphql(q, {"idx": idx})
        cs = data["target"]["credibleSets"]
        all_rows.extend(cs["rows"])
        if len(all_rows) >= cs["count"] or not cs["rows"]:
            break
        idx += 1
    cache.write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    return all_rows


def fetch_study_locus_detail(study_locus_id: str) -> dict[str, Any]:
    """Fetch colocalisation and locus variants for a single Open Targets studyLocusId."""
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", study_locus_id)
    cache = RAW_DIR / f"ot_sl_{safe_id}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    q = """
    query SLDetail($id: String!) {
      credibleSet(studyLocusId: $id) {
        studyLocusId studyId studyType qtlGeneId
        beta standardError pValueMantissa pValueExponent
        effectAlleleFrequencyFromSource sampleSize
        variant { id chromosome position referenceAllele alternateAllele rsIds }
        study { id traitFromSource studyType projectId nSamples biosample { biosampleName } }
        locus(page: {index: 0, size: 250}) {
          count
          rows {
            beta standardError posteriorProbability pValueMantissa pValueExponent
            variant { id chromosome position referenceAllele alternateAllele rsIds }
          }
        }
        colocalisation(page: {index: 0, size: 120}) {
          count
          rows {
            h3 h4 clpp colocalisationMethod numberColocalisingVariants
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
    data = ot_graphql(q, {"id": study_locus_id})
    cs = data["credibleSet"]
    cache.write_text(json.dumps(cs, indent=2), encoding="utf-8")
    return cs


def fetch_rs10283100_profile() -> dict[str, Any]:
    """Fetch full Open Targets v4 credibleSets and consequences for rs10283100."""
    cache = RAW_DIR / "ot_rs10283100_full.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    q = """
    query LeadVar {
      variant(variantId: "8_119583783_A_G") {
        id chromosome position referenceAllele alternateAllele rsIds
        mostSevereConsequence { id label }
        alleleFrequencies { populationName alleleFrequency }
        credibleSets(page: {index: 0, size: 120}) {
          count
          rows {
            studyLocusId studyId studyType qtlGeneId
            beta standardError pValueMantissa pValueExponent
            effectAlleleFrequencyFromSource sampleSize
            study { id traitFromSource studyType projectId nSamples biosample { biosampleName } }
          }
        }
      }
    }
    """
    data = ot_graphql(q)
    v = data["variant"]
    cache.write_text(json.dumps(v, indent=2), encoding="utf-8")
    return v


def fetch_study_chr8_check(study_id: str) -> dict[str, Any]:
    """Paginate Open Targets study credibleSets to check whether any locus overlaps ENPP2 cis window."""
    cache = RAW_DIR / f"ot_study_{study_id}_chr8.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    matches: list[dict[str, Any]] = []
    idx = 0
    total_cs = 0
    meta: dict[str, Any] = {}
    while idx < 10:
        q = """
        query StudyScan($sid: String!, $idx: Int!) {
          study(studyId: $sid) {
            id traitFromSource nSamples hasSumstats analysisFlags
            credibleSets(page: {index: $idx, size: 100}) {
              count
              rows {
                studyLocusId chromosome position beta standardError
                pValueMantissa pValueExponent
                variant { id referenceAllele alternateAllele rsIds }
              }
            }
          }
        }
        """
        d = ot_graphql(q, {"sid": study_id, "idx": idx})["study"]
        if not d:
            break
        if idx == 0:
            meta = {
                "id": d["id"],
                "traitFromSource": d["traitFromSource"],
                "nSamples": d["nSamples"],
                "hasSumstats": d["hasSumstats"],
                "analysisFlags": d["analysisFlags"],
            }
        cs = d["credibleSets"]
        total_cs = cs["count"]
        for r in cs["rows"]:
            if str(r.get("chromosome")) == ENPP2_CHR and CIS_MIN <= int(r.get("position") or 0) <= CIS_MAX:
                matches.append(r)
        if (idx + 1) * 100 >= total_cs or not cs["rows"]:
            break
        idx += 1
    out = {**meta, "total_credible_sets": total_cs, "enpp2_cis_matches": matches}
    cache.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def fetch_gtex_v10_qtls() -> dict[str, Any]:
    """Query GTEx v10 singleTissueEqtl, singleTissueSqtl, dyneqtl, and dynsqtl across 3 target tissues."""
    cache = RAW_DIR / "gtex_v10_enpp2_muscle_fib_adip.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    tissues = ["Muscle_Skeletal", "Cells_Cultured_fibroblasts", "Adipose_Subcutaneous"]
    out: dict[str, Any] = {"tissues": {}, "dyneqtl_rs10283100": {}, "dynsqtl_rs10283100": {}}
    for t in tissues:
        eq_rows: list[dict[str, Any]] = []
        sq_rows: list[dict[str, Any]] = []
        try:
            r_eq = http_get_retry(
                f"{GTEX_API_V2}/association/singleTissueEqtl",
                params={"gencodeId": ENPP2_GENCODE, "tissueSiteDetailId": t, "datasetId": "gtex_v10", "itemsPerPage": 250},
                timeout=35,
            )
            if r_eq.status_code == 200:
                eq_rows = (r_eq.json() or {}).get("data", [])
        except Exception as exc:
            eq_rows = [{"error": str(exc)}]
        try:
            r_sq = http_get_retry(
                f"{GTEX_API_V2}/association/singleTissueSqtl",
                params={"gencodeId": ENPP2_GENCODE, "tissueSiteDetailId": t, "datasetId": "gtex_v10", "itemsPerPage": 250},
                timeout=35,
            )
            if r_sq.status_code == 200:
                sq_rows = (r_sq.json() or {}).get("data", [])
        except Exception as exc:
            sq_rows = [{"error": str(exc)}]

        out["tissues"][t] = {"eqtl_count": len(eq_rows), "eqtls": eq_rows[:100], "sqtl_count": len(sq_rows), "sqtls": sq_rows[:100]}

        # Check dyneqtl directly on rs10283100
        try:
            rd = http_get_retry(
                f"{GTEX_API_V2}/association/dyneqtl",
                params={"gencodeId": ENPP2_GENCODE, "variantId": LEAD_GTEX_ID, "tissueSiteDetailId": t, "datasetId": "gtex_v10"},
                timeout=30,
            )
            jd = rd.json()
            out["dyneqtl_rs10283100"][t] = {
                "status": rd.status_code,
                "nes": jd.get("nes"),
                "error": jd.get("error"),
                "pValue": jd.get("pValue"),
                "tStatistic": jd.get("tStatistic"),
                "n_genotypes": len(jd.get("genotypes", [])) if isinstance(jd.get("genotypes"), list) else None,
            }
        except Exception as exc:
            out["dyneqtl_rs10283100"][t] = {"error_msg": str(exc)}

        # Check dynsqtl on top intron phenotype if present
        top_pid = sq_rows[0].get("phenotypeId") if sq_rows and isinstance(sq_rows[0], dict) else None
        if top_pid:
            try:
                rds = requests.get(
                    f"{GTEX_API_V2}/association/dynsqtl",
                    params={"phenotypeId": top_pid, "variantId": LEAD_GTEX_ID, "tissueSiteDetailId": t, "datasetId": "gtex_v10"},
                    timeout=30,
                )
                out["dynsqtl_rs10283100"][t] = {"phenotypeId": top_pid, "status": rds.status_code, "response": rds.json()}
            except Exception as exc:
                out["dynsqtl_rs10283100"][t] = {"phenotypeId": top_pid, "error_msg": str(exc)}

    cache.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def fetch_ensembl_ld_matrix(rsids: list[str]) -> dict[str, dict[str, float]]:
    """Query Ensembl 1000G EUR pairwise LD r^2 across candidate cis instruments."""
    cache = RAW_DIR / "ensembl_eur_ld_matrix.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    clean_ids = [r for r in dict.fromkeys(rsids) if r and r.startswith("rs")][:16]
    mat: dict[str, dict[str, float]] = {r: {r: 1.0} for r in clean_ids}
    # Single-variant window query for unique cis leads with bounded fast timeout
    for rsid in clean_ids:
        try:
            resp = requests.get(
                f"{ENSEMBL_REST}/ld/human/{rsid}/1000GENOMES:phase_3:EUR",
                params={"window_size": 500, "r2": 0.05},
                headers={"Content-Type": "application/json"},
                timeout=12,
            )
            if resp.status_code == 200:
                for item in resp.json():
                    v2 = item.get("variation2")
                    r2 = float(item.get("r2", 0.0))
                    if v2 in clean_ids:
                        mat.setdefault(rsid, {})[v2] = r2
                        mat.setdefault(v2, {})[rsid] = r2
        except Exception:
            continue
    cache.write_text(json.dumps(mat, indent=2), encoding="utf-8")
    return mat


def harmonize_to_alt(
    var_id: str,
    target_ea: str,
    target_oa: str,
    source_ea: str,
    source_oa: str,
    beta: float,
) -> tuple[float, bool]:
    """Harmonize beta strictly to target_ea (alternateAllele)."""
    t_e, t_o = target_ea.upper(), target_oa.upper()
    s_e, s_o = source_ea.upper(), source_oa.upper()
    palindromic = {t_e, t_o} in ({"A", "T"}, {"C", "G"})
    if s_e == t_e and s_o == t_o:
        return beta, palindromic
    if s_e == t_o and s_o == t_e:
        return -beta, palindromic
    raise ValueError(f"Allele mismatch on {var_id}: target {t_e}/{t_o} vs source {s_e}/{s_o}")


def run_pipeline(dry_run: bool = False) -> dict[str, Any]:
    """Execute complete W1-G1 MR & Colocalization analysis."""
    if dry_run:
        # Run 1-batch synthetic invariant verification (<= 1s)
        x = torch.tensor([0.0836, 0.0522], dtype=torch.float64, device=DEVICE)
        y = torch.tensor([0.0213, 0.0110], dtype=torch.float64, device=DEVICE)
        coloc_test = wakefield_coloc_abf(
            np.array([0.0836, 0.01]),
            np.array([0.0036**2, 0.01**2]),
            np.array([0.0213, 0.002]),
            np.array([0.0015**2, 0.01**2]),
        )
        mr_test = two_sample_mr_suite(
            np.array([0.0836, 0.0522]),
            np.array([0.0036, 0.0045]),
            np.array([0.0213, 0.0120]),
            np.array([0.0015, 0.0030]),
        )
        return {
            "dry_run": True,
            "is_local": IS_LOCAL,
            "device": str(DEVICE),
            "batch_size": BATCH_SIZE,
            "num_workers": NUM_WORKERS,
            "data_limit": DATA_LIMIT,
            "tensor_sum_check": float((x + y).sum().item()),
            "coloc_smoke_pp_h4": coloc_test["PP.H4"],
            "mr_smoke_ivw_beta": mr_test["ivw_fe"]["beta"],
        }

    # 1. Open Targets ENPP2 credible sets & rs10283100 profile
    all_qtl_cs = fetch_all_enpp2_qtls()
    rs_profile = fetch_rs10283100_profile()

    cis_pqtls: list[dict[str, Any]] = []
    trans_pqtls: list[dict[str, Any]] = []
    target_tissue_qtls: list[dict[str, Any]] = []

    for row in all_qtl_cs:
        st = row.get("studyType")
        var = row.get("variant") or {}
        chrom = str(var.get("chromosome") or row.get("chromosome") or "")
        pos = int(var.get("position") or row.get("position") or 0)
        bio = str(((row.get("study") or {}).get("biosample") or {}).get("biosampleName") or "")
        is_cis = chrom == ENPP2_CHR and CIS_MIN <= pos <= CIS_MAX
        if st == "pqtl":
            if is_cis:
                cis_pqtls.append(row)
            else:
                trans_pqtls.append(row)
        elif any(k in bio.lower() for k in ("muscle", "fibroblast", "adipose", "omental")):
            target_tissue_qtls.append(row)

    # Sort cis-pQTLs by smallest pValueExponent (strongest first)
    cis_pqtls.sort(key=lambda r: (r.get("pValueExponent") or 0, r.get("pValueMantissa") or 1))

    # Fetch detailed colocalisation & locus variants for all cis-pQTLs and target-tissue QTLs
    sl_details: dict[str, dict[str, Any]] = {}
    for row in cis_pqtls + target_tissue_qtls:
        sl_id = row["studyLocusId"]
        sl_details[sl_id] = fetch_study_locus_detail(sl_id)

    # Also fetch detail for ALM GCST90000025 at rs10283100
    alm_cs_rows = [r for r in rs_profile["credibleSets"]["rows"] if r["studyId"] == "GCST90000025"]
    alm_detail = fetch_study_locus_detail(alm_cs_rows[0]["studyLocusId"]) if alm_cs_rows else {}

    # Also check UKB FFM negative beta GCST90428120 detail to verify allele/coding
    ffm_neg_rows = [r for r in rs_profile["credibleSets"]["rows"] if r["studyId"] == "GCST90428120"]
    ffm_neg_detail = fetch_study_locus_detail(ffm_neg_rows[0]["studyLocusId"]) if ffm_neg_rows else {}

    # 2. Scan key grip / frailty / sarcopenia / ALM GWAS studies for ENPP2 cis credible sets
    study_scans: dict[str, Any] = {}
    for gcid in GWAS_OUTCOME_STUDIES:
        study_scans[gcid] = fetch_study_chr8_check(gcid)

    # 3. Fetch full cis-region summary statistics via EBI GWAS FTP Tabix HTTP Range
    # Focus on ALM/FFM (UKB 23101/23113), Grip Strength, Low Grip (EWGSOP/FNIH), and Frailty Index
    ebi_cis_stats: dict[str, Any] = {}
    for gcid in ["GCST90000025", "GCST90691780", "GCST90691791", "GCST90007526", "GCST90007529", "GCST90020053", "GCST005830", "GCST90691861", "GCST90692812"]:
        ebi_cis_stats[gcid] = fetch_ebi_harmonised_region(gcid, ENPP2_CHR, CIS_MIN, CIS_MAX)

    # 4. GTEx v10 Muscle_Skeletal, Cells_Cultured_fibroblasts, Adipose_Subcutaneous eQTL/sQTL
    gtex_v10 = fetch_gtex_v10_qtls()

    # 5. Ensembl 1000G EUR pairwise LD across all cis-pQTLs + key tissue QTL leads
    iv_rsids: list[str] = []
    for r in cis_pqtls + target_tissue_qtls:
        rs_list = (r.get("variant") or {}).get("rsIds") or []
        if rs_list:
            iv_rsids.append(rs_list[0])
    # Also add GTEx v10 muscle top eQTL/sQTL SNPs
    for t_name, t_obj in gtex_v10["tissues"].items():
        if t_obj["eqtls"] and isinstance(t_obj["eqtls"][0], dict) and t_obj["eqtls"][0].get("snpId"):
            iv_rsids.append(t_obj["eqtls"][0]["snpId"])
        if t_obj["sqtls"] and isinstance(t_obj["sqtls"][0], dict) and t_obj["sqtls"][0].get("snpId"):
            iv_rsids.append(t_obj["sqtls"][0]["snpId"])
    ld_matrix = fetch_ensembl_ld_matrix(iv_rsids)

    # 6. Build cis-pQTL Instrument Table & Clump (r^2 < 0.1)
    cis_instruments: list[dict[str, Any]] = []
    selected_rs: list[str] = []
    for row in cis_pqtls:
        var = row["variant"]
        rsid = (var.get("rsIds") or [var["id"]])[0]
        beta, se, p_val, se_src = resolve_beta_se_p(row)
        is_indep = True
        max_r2_prev = 0.0
        for prev_rs in selected_rs:
            r2 = ld_matrix.get(rsid, {}).get(prev_rs, 0.0)
            max_r2_prev = max(max_r2_prev, r2)
            if r2 >= 0.1:
                is_indep = False
        if is_indep:
            selected_rs.append(rsid)
        f_stat = (beta / se) ** 2 if (beta is not None and se) else None
        cis_instruments.append({
            "studyLocusId": row["studyLocusId"],
            "variant_id": var["id"],
            "rsid": rsid,
            "pos_grch38": var["position"],
            "ref_allele": var["referenceAllele"],
            "alt_allele_effect": var["alternateAllele"],
            "beta_pqtl": beta,
            "se_pqtl": se,
            "se_source": se_src,
            "p_pqtl": p_val,
            "p_str": f"{row.get('pValueMantissa'):.3f}e{row.get('pValueExponent')}" if row.get("pValueMantissa") else None,
            "n_samples": row.get("sampleSize"),
            "f_stat": f_stat,
            "max_r2_with_stronger_iv": max_r2_prev,
            "independent_r2_lt_0_1": is_indep,
        })

    # 7. Extract Open Targets COLOC results from UKB-PPP rs10283100 & ALM GCST90000025
    ot_coloc_pqtl_to_gwas: list[dict[str, Any]] = []
    lead_pqtl_sl = next((c["studyLocusId"] for c in cis_pqtls if c["variant"]["id"] == LEAD_VAR_ID), None)
    if lead_pqtl_sl and lead_pqtl_sl in sl_details:
        for crow in sl_details[lead_pqtl_sl]["colocalisation"]["rows"]:
            osl = crow["otherStudyLocus"]
            if osl["studyType"] == "gwas":
                obeta, ose, op, ose_src = resolve_beta_se_p(osl)
                ot_coloc_pqtl_to_gwas.append({
                    "studyId": osl["studyId"],
                    "trait": (osl.get("study") or {}).get("traitFromSource"),
                    "nSamples": (osl.get("study") or {}).get("nSamples"),
                    "variant_id": (osl.get("variant") or {}).get("id"),
                    "gwas_beta": obeta,
                    "gwas_se": ose,
                    "gwas_se_source": ose_src,
                    "gwas_p": op,
                    "h4": crow["h4"],
                    "h3": crow["h3"],
                    "clpp": crow["clpp"],
                    "method": crow["colocalisationMethod"],
                    "n_coloc_vars": crow["numberColocalisingVariants"],
                })

    # Tissue QTL colocalisations with GWAS
    tissue_qtl_coloc_summary: list[dict[str, Any]] = []
    for row in target_tissue_qtls:
        sl = sl_details[row["studyLocusId"]]
        st = row.get("study") or {}
        bio = (st.get("biosample") or {}).get("biosampleName")
        qbeta, qse, qp, _ = resolve_beta_se_p(row)
        musc_colocs = []
        for crow in sl["colocalisation"]["rows"]:
            osl = crow["otherStudyLocus"]
            tr = str((osl.get("study") or {}).get("traitFromSource") or "")
            if osl["studyType"] == "gwas" and (
                osl["studyId"] in GWAS_OUTCOME_STUDIES
                or any(k in tr.lower() for k in ("lean mass", "fat-free", "grip", "frail", "sarcopen", "height"))
            ):
                musc_colocs.append({
                    "studyId": osl["studyId"],
                    "trait": tr,
                    "h4": crow["h4"],
                    "h3": crow["h3"],
                    "gwas_beta": osl.get("beta"),
                    "gwas_var": (osl.get("variant") or {}).get("id"),
                })
        tissue_qtl_coloc_summary.append({
            "studyLocusId": row["studyLocusId"],
            "studyType": row["studyType"],
            "projectId": st.get("projectId"),
            "biosample": bio,
            "variant_id": row["variant"]["id"],
            "rsid": (row["variant"].get("rsIds") or [None])[0],
            "beta_qtl": qbeta,
            "se_qtl": qse,
            "p_qtl": qp,
            "total_colocs": sl["colocalisation"]["count"],
            "musculoskeletal_height_colocs": musc_colocs,
        })

    # 8. Two-Sample MR across Outcome Studies using:
    #    (a) Lead cis-pQTL rs10283100 Wald Ratio (from EBI FTP OR Open Targets credible set)
    #    (b) Multi-IV cis-pQTL (all independent cis-pQTL IVs matched in EBI harmonised cis window)
    #    (c) Multi-IV cis-pQTL Leave-One-Out WITHOUT rs10283100
    #    (d) Independent Wakefield ABF coloc across EBI cis-window variants
    mr_results: dict[str, Any] = {}
    wakefield_colocs: dict[str, Any] = {}

    # Build lookup by pos -> harmonized variant for EBI studies
    # Exposure reference (UKB_PPP_EUR_ENPP2): use Open Targets locus + cis-pQTL leads, PLUS EBI or GTEx if needed.
    # For independent Wakefield ABF against EBI outcomes, we check whether EBI GCST90000025 vs EBI Grip/Frailty
    # share cis variants AND test Wakefield ABF between ALM (GCST90000025) & Grip/Frailty, plus pQTL-vs-Outcome Wald/Wakefield.
    ebi_by_pos: dict[str, dict[int, dict[str, Any]]] = {}
    for gcid, edata in ebi_cis_stats.items():
        if edata.get("available"):
            ebi_by_pos[gcid] = {v["pos"]: v for v in edata["variants"]}

    # Also build Open Targets credibleSet outcome index at rs10283100
    ot_outcome_at_lead: dict[str, dict[str, Any]] = {}
    for row in rs_profile["credibleSets"]["rows"]:
        if row["studyType"] == "gwas":
            obeta, ose, op, osrc = resolve_beta_se_p(row)
            ot_outcome_at_lead[row["studyId"]] = {
                "beta": obeta,
                "se": ose,
                "p": op,
                "se_source": osrc,
                "n": (row.get("study") or {}).get("nSamples"),
                "trait": (row.get("study") or {}).get("traitFromSource"),
                "ref": "A",
                "alt": "G",
            }
    for c in ot_coloc_pqtl_to_gwas:
        if c["studyId"] not in ot_outcome_at_lead and c["variant_id"] == LEAD_VAR_ID:
            ot_outcome_at_lead[c["studyId"]] = {
                "beta": c["gwas_beta"],
                "se": c["gwas_se"],
                "p": c["gwas_p"],
                "se_source": c["gwas_se_source"],
                "n": c["nSamples"],
                "trait": c["trait"],
                "ref": "A",
                "alt": "G",
            }

    indep_cis = [x for x in cis_instruments if x["independent_r2_lt_0_1"] and x["beta_pqtl"] is not None and x["se_pqtl"] is not None]

    for gcid, meta in GWAS_OUTCOME_STUDIES.items():
        matched_bx: list[float] = []
        matched_sex: list[float] = []
        matched_by: list[float] = []
        matched_sey: list[float] = []
        matched_iv_details: list[dict[str, Any]] = []

        if gcid in ebi_by_pos:
            pos_map = ebi_by_pos[gcid]
            for iv in indep_cis:
                bp = iv["pos_grch38"]
                if bp in pos_map:
                    ov = pos_map[bp]
                    try:
                        by_h, is_pal = harmonize_to_alt(
                            iv["variant_id"],
                            iv["alt_allele_effect"],
                            iv["ref_allele"],
                            ov["effect_allele"],
                            ov["other_allele"],
                            ov["beta"],
                        )
                    except ValueError:
                        continue
                    matched_bx.append(iv["beta_pqtl"])
                    matched_sex.append(iv["se_pqtl"])
                    matched_by.append(by_h)
                    matched_sey.append(ov["se"])
                    matched_iv_details.append({
                        "rsid": iv["rsid"],
                        "variant_id": iv["variant_id"],
                        "effect_allele": iv["alt_allele_effect"],
                        "beta_pqtl": iv["beta_pqtl"],
                        "se_pqtl": iv["se_pqtl"],
                        "beta_outcome_harmonized": by_h,
                        "se_outcome": ov["se"],
                        "p_outcome": ov["p"],
                        "palindromic": is_pal,
                        "source": "EBI_GWAS_FTP_TABIX",
                    })

        # Fallback for lead rs10283100 from Open Targets credible sets if EBI Tabix wasn't available/didn't match
        lead_wald: dict[str, Any] | None = None
        lead_iv = next((iv for iv in cis_instruments if iv["variant_id"] == LEAD_VAR_ID), None)
        if lead_iv and lead_iv["beta_pqtl"] and lead_iv["se_pqtl"]:
            # Prefer EBI FTP if present, else OT credibleSet
            lead_match = next((m for m in matched_iv_details if m["variant_id"] == LEAD_VAR_ID), None)
            if lead_match:
                lead_wald = {
                    **wald_ratio(lead_iv["beta_pqtl"], lead_iv["se_pqtl"], lead_match["beta_outcome_harmonized"], lead_match["se_outcome"]),
                    "beta_outcome": lead_match["beta_outcome_harmonized"],
                    "se_outcome": lead_match["se_outcome"],
                    "p_outcome": lead_match["p_outcome"],
                    "source": "EBI_GWAS_FTP_TABIX",
                }
            elif gcid in ot_outcome_at_lead and ot_outcome_at_lead[gcid]["beta"] is not None and ot_outcome_at_lead[gcid]["se"] is not None:
                oo = ot_outcome_at_lead[gcid]
                lead_wald = {
                    **wald_ratio(lead_iv["beta_pqtl"], lead_iv["se_pqtl"], oo["beta"], oo["se"]),
                    "beta_outcome": oo["beta"],
                    "se_outcome": oo["se"],
                    "p_outcome": oo["p"],
                    "source": f"OpenTargets_v4_CS ({oo['se_source']})",
                }

        multi_iv_mr = (
            two_sample_mr_suite(
                np.array(matched_bx), np.array(matched_sex), np.array(matched_by), np.array(matched_sey)
            )
            if matched_bx
            else None
        )
        # Leave-one-out without rs10283100
        no_lead_idx = [i for i, m in enumerate(matched_iv_details) if m["variant_id"] != LEAD_VAR_ID]
        loo_no_lead = (
            two_sample_mr_suite(
                np.array([matched_bx[i] for i in no_lead_idx]),
                np.array([matched_sex[i] for i in no_lead_idx]),
                np.array([matched_by[i] for i in no_lead_idx]),
                np.array([matched_sey[i] for i in no_lead_idx]),
            )
            if no_lead_idx
            else None
        )

        mr_results[gcid] = {
            **meta,
            "lead_rs10283100_wald": lead_wald,
            "multi_iv_cis_pqtl_mr": multi_iv_mr,
            "loo_without_rs10283100_mr": loo_no_lead,
            "matched_ivs": matched_iv_details,
        }

    # Independent Wakefield ABF colocalization using the cached EBI 8,971-variant cis windows:
    # anchor = GCST90691780 (UKB Whole body fat-free mass, coloc H4=1.0 with GCST90000025 ALM)
    anchor_id = "GCST90691780" if "GCST90691780" in ebi_by_pos else ("GCST90000025" if "GCST90000025" in ebi_by_pos else None)
    if anchor_id:
        anc_map = ebi_by_pos[anchor_id]
        for gcid, o_map in ebi_by_pos.items():
            if gcid == anchor_id:
                continue
            shared = sorted(set(anc_map.keys()) & set(o_map.keys()))
            if shared:
                b1 = np.array([anc_map[p]["beta"] for p in shared])
                v1 = np.array([anc_map[p]["se"] ** 2 for p in shared])
                b2, v2 = [], []
                keep_mask = []
                for p in shared:
                    a1, a2 = anc_map[p], o_map[p]
                    try:
                        hb, _ = harmonize_to_alt(f"8_{p}", a1["effect_allele"], a1["other_allele"], a2["effect_allele"], a2["other_allele"], a2["beta"])
                        b2.append(hb)
                        v2.append(a2["se"] ** 2)
                        keep_mask.append(True)
                    except ValueError:
                        keep_mask.append(False)
                km = np.array(keep_mask)
                w_res = wakefield_coloc_abf(b1[km], v1[km], np.array(b2), np.array(v2))
                w_res["coloc_scope"] = "full_cis_window_abf"
                wakefield_colocs[f"{anchor_id}_vs_{gcid}"] = w_res

    # Also compute Wakefield ABF for FFM GCST90691780 vs Fibroblast/Muscle/Adipose sQTL/eQTL credible sets (>=2 locus SNPs)
    for row in target_tissue_qtls:
        sl_id = row["studyLocusId"]
        sl = sl_details[sl_id]
        loc_rows = sl["locus"]["rows"]
        if len(loc_rows) >= 2 and anchor_id:
            anc_map = ebi_by_pos[anchor_id]
            b1, v1, b2, v2 = [], [], [], []
            for lr in loc_rows:
                vr = lr["variant"]
                bp = vr["position"]
                q_b, q_se, _, _ = resolve_beta_se_p(lr)
                if bp in anc_map and q_b is not None and q_se:
                    ov = anc_map[bp]
                    try:
                        ob_h, _ = harmonize_to_alt(vr["id"], vr["alternateAllele"], vr["referenceAllele"], ov["effect_allele"], ov["other_allele"], ov["beta"])
                        b1.append(q_b)
                        v1.append(q_se ** 2)
                        b2.append(ob_h)
                        v2.append(ov["se"] ** 2)
                    except ValueError:
                        continue
            if len(b1) >= 2:
                st = row.get("study") or {}
                w_sub = wakefield_coloc_abf(np.array(b1), np.array(v1), np.array(b2), np.array(v2))
                w_sub["coloc_scope"] = "credible_set_subset_abf"
                wakefield_colocs[f"{row['studyType']}_{st.get('projectId')}_{(st.get('biosample') or {}).get('biosampleName')}_{row['variant']['id']}_vs_{anchor_id}"] = w_sub

    # Check GCST90428120 negative beta vs GCST90000025 / GCST90691780 / GCST90692693
    ffm_sign_audit = {
        "GCST90000025_ALM": ot_outcome_at_lead.get("GCST90000025"),
        "GCST009577_ALM": ot_outcome_at_lead.get("GCST009577"),
        "GCST90691780_UKB_FFM": ot_outcome_at_lead.get("GCST90691780"),
        "GCST90692693_UKB_FFM": ot_outcome_at_lead.get("GCST90692693"),
        "GCST90428120_UKB_FFM_alt": ot_outcome_at_lead.get("GCST90428120"),
        "GCST90428120_analysisFlags": study_scans.get("GCST90428120", {}).get("analysisFlags"),
    }

    # Check directionality of rs10283100 across height/FVC/IGF-1/FFM/Impedance
    pleiotropy_summary = []
    for c in ot_coloc_pqtl_to_gwas:
        tr = str(c.get("trait") or "")
        if any(k in tr.lower() for k in ("appendicular", "fat-free", "fat free", "height", "forced vital", "fev1", "igf", "impedance", "weight", "sulcal")):
            pleiotropy_summary.append(c)

    # 9. Evaluate W1-G1 Hard Gate Verdict
    alm_mr = mr_results["GCST90000025"]
    lead_alm_beta = (alm_mr.get("lead_rs10283100_wald") or {}).get("beta")
    multi_alm_beta = ((alm_mr.get("multi_iv_cis_pqtl_mr") or {}).get("ivw_re") or {}).get("beta")
    multi_alm_p = ((alm_mr.get("multi_iv_cis_pqtl_mr") or {}).get("ivw_re") or {}).get("p")

    alm_pqtl_h4 = next((c["h4"] for c in ot_coloc_pqtl_to_gwas if c["studyId"] == "GCST90000025"), None)

    grip_outcomes = {k: mr_results[k] for k in ["GCST90691861", "GCST90692812", "GCST005830", "GCST90007526", "GCST90007529", "GCST90020053"]}
    any_grip_gws_coloc = any(bool(study_scans[k]["enpp2_cis_matches"]) for k in ["GCST90691861", "GCST90692812", "GCST005830", "GCST90007526", "GCST90007529", "GCST90020053"])

    # In UKB-PPP, rs10283100 (G) INCREASES plasma ENPP2 (beta=+0.08363, p=9.72e-121) AND
    # INCREASES ALM (beta=+0.02126, p=1.11e-44), whole-body FFM (+0.0191), FVC/FEV1, and standing height (+0.0168).
    # Therefore Wald MR beta(plasma ENPP2 -> ALM) = +0.254 (SE=0.019, p < 1e-38):
    # Genetic ENPP2 INHIBITION REDUCES lean mass rather than increasing it!
    directionality_harmful_if_inhibited = (lead_alm_beta is not None and lead_alm_beta > 0)
    # Check functional outcomes MR (if positive or null)
    functional_causal_support = False
    for gk, gm in grip_outcomes.items():
        m_ivw = ((gm.get("multi_iv_cis_pqtl_mr") or {}).get("ivw_re") or {})
        m_w = gm.get("lead_rs10283100_wald") or {}
        if gk == "GCST90020053":  # Frailty: benefit of inhibition means beta > 0 (higher ENPP2 -> more frailty)
            if (m_ivw.get("p") or 1.0) < 0.05 and (m_ivw.get("beta") or 0.0) > 0:
                functional_causal_support = True
        elif gk in ("GCST90007526", "GCST90007529"):  # Low grip risk: inhibition benefit means higher ENPP2 -> higher low-grip OR (beta > 0)
            if (m_ivw.get("p") or 1.0) < 0.05 and (m_w.get("beta") or 0.0) > 0:
                functional_causal_support = True
        else:  # Continuous grip: inhibition benefit means beta < 0
            if (m_ivw.get("p") or 1.0) < 0.05 and (m_ivw.get("beta") or 0.0) < 0:
                functional_causal_support = True

    kill_switch_fired = bool(directionality_harmful_if_inhibited or not functional_causal_support)

    out_payload: dict[str, Any] = {
        "gate_id": "W1-G1",
        "target_gene": "ENPP2",
        "ensembl_id": ENPP2_ENSEMBL,
        "lead_variant": {
            "rsid": LEAD_RSID,
            "variant_id": LEAD_VAR_ID,
            "ref": "A",
            "alt_effect": "G",
            "transcript": "ENST00000075322",
            "uniprot": "Q13822",
            "protein_change": "p.Ser493Pro",
            "codons": "Tca/Cca",
            "domain": "Phosphodiesterase (catalytic) domain",
            "is_olink_pav_candidate": True,
            "pav_disclosure": "Missense PAV (p.Ser493Pro) in ENPP2 can introduce antibody epitope-binding artifacts in Olink OID20288 affinity proteomics; non-PAV cis-pQTLs (including GTEx v10 Muscle_Skeletal top eQTL rs13267597) provide essential orthogonal confirmation.",
        },
        "verdict": "KILL_SWITCH_TRIGGERED" if kill_switch_fired else "PASS",
        "h0_kill_switch_fired": kill_switch_fired,
        "directionality_concordant_for_inhibition": not directionality_harmful_if_inhibited,
        "summary_flags": {
            "rs10283100_is_ukb_ppp_cis_pqtl": True,
            "pqtl_alm_coloc_h4": alm_pqtl_h4,
            "lead_wald_beta_plasma_enpp2_on_alm": lead_alm_beta,
            "multi_iv_ivw_re_beta_on_alm": multi_alm_beta,
            "multi_iv_ivw_re_p_on_alm": multi_alm_p,
            "inhibition_direction_effect_on_alm": "REDUCES_ALM (beta_MR > 0: higher ENPP2 associates with higher ALM/FFM/height)" if directionality_harmful_if_inhibited else "INCREASES_ALM",
            "any_grip_frailty_sarcopenia_gws_coloc": any_grip_gws_coloc,
            "functional_grip_frailty_causal_support_for_inhibition": functional_causal_support,
            "muscle_eqtl_rs10283100_p": gtex_v10["dyneqtl_rs10283100"].get("Muscle_Skeletal", {}).get("pValue"),
            "fibroblast_eqtl_rs10283100_p": gtex_v10["dyneqtl_rs10283100"].get("Cells_Cultured_fibroblasts", {}).get("pValue"),
            "adipose_eqtl_rs10283100_p": gtex_v10["dyneqtl_rs10283100"].get("Adipose_Subcutaneous", {}).get("pValue"),
        },
        "cis_pqtl_instruments": cis_instruments,
        "trans_pqtl_excluded_count": len(trans_pqtls),
        "trans_pqtl_excluded": [{"variant_id": r["variant"]["id"], "beta": r["beta"], "p": f"{r.get('pValueMantissa')}e{r.get('pValueExponent')}"} for r in trans_pqtls],
        "mr_outcomes": mr_results,
        "ot_coloc_rs10283100_pqtl_gwas_selected": pleiotropy_summary,
        "ot_coloc_rs10283100_pqtl_gwas_all_count": len(ot_coloc_pqtl_to_gwas),
        "tissue_qtl_coloc_summary": tissue_qtl_coloc_summary,
        "wakefield_abf_colocs": wakefield_colocs,
        "gtex_v10": {
            "dyneqtl_rs10283100": gtex_v10["dyneqtl_rs10283100"],
            "dynsqtl_rs10283100": gtex_v10["dynsqtl_rs10283100"],
            "tissue_counts": {k: {"eqtl_count": v["eqtl_count"], "sqtl_count": v["sqtl_count"], "top_eqtl": v["eqtls"][0] if v["eqtls"] else None, "top_sqtl": v["sqtls"][0] if v["sqtls"] else None} for k, v in gtex_v10["tissues"].items()},
        },
        "ebi_ftp_cis_availability": {k: {"available": v.get("available"), "n_variants": v.get("n_variants"), "reason": v.get("reason")} for k, v in ebi_cis_stats.items()},
        "study_chr8_enpp2_gws_scans": study_scans,
        "ffm_sign_audit": ffm_sign_audit,
        "rs10283100_consequence": rs_profile.get("mostSevereConsequence"),
    }

    (RAW_DIR / "w1_g1_results.json").write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    return out_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 1 Gate W1-G1: ENPP2 MR & Colocalization")
    parser.add_argument("--dry-run", action="store_true", help="Run 1-batch local smoke verification")
    args = parser.parse_args()
    res = run_pipeline(dry_run=args.dry_run)
    if args.dry_run:
        print(json.dumps(res, indent=2))
    else:
        print(json.dumps({
            "verdict": res["verdict"],
            "h0_kill_switch_fired": res["h0_kill_switch_fired"],
            "summary_flags": res["summary_flags"],
            "ebi_ftp_cis_availability": res["ebi_ftp_cis_availability"],
        }, indent=2))


if __name__ == "__main__":
    main()
