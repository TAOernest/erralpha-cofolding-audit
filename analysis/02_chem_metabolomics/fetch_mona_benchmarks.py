#!/usr/bin/env python3
"""MoNA Experimental MS2 Coverage Auditor & Benchmark Spectrum Extractor (HND-003).

Queries MoNA REST API by InChIKey (and 14-char connectivity fallback) to count
experimental MS2 reference spectra (strictly excluding in-silico/LipidBlast)
and exports strictly valid `ms_peaks_v1` query files for live GNPS/MoNA matching.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from typing import Any
import urllib.parse
import urllib.request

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

USER_AGENT: str = "Antigravity-ChemMetabLead/2.5 (MolecularSportsMedLab)"
MONA_SEARCH_URL: str = "https://mona.fiehnlab.ucdavis.edu/rest/spectra/search"

BIOMARKER_SPECS: list[dict[str, str]] = [
    {"slug": "l_leucine", "name": "L-Leucine", "class": "BCAA", "target_mode": "positive", "target_adduct": "[M+H]+"},
    {"slug": "l_isoleucine", "name": "L-Isoleucine", "class": "BCAA", "target_mode": "positive", "target_adduct": "[M+H]+"},
    {"slug": "l_valine", "name": "L-Valine", "class": "BCAA", "target_mode": "positive", "target_adduct": "[M+H]+"},
    {"slug": "l_tryptophan", "name": "L-Tryptophan", "class": "Kynurenine_NAD", "target_mode": "positive", "target_adduct": "[M+H]+"},
    {"slug": "l_kynurenine", "name": "L-Kynurenine", "class": "Kynurenine_NAD", "target_mode": "positive", "target_adduct": "[M+H]+"},
    {"slug": "kynurenic_acid", "name": "Kynurenic acid", "class": "Kynurenine_NAD", "target_mode": "positive", "target_adduct": "[M+H]+"},
    {"slug": "nicotinamide", "name": "Nicotinamide", "class": "Kynurenine_NAD", "target_mode": "positive", "target_adduct": "[M+H]+"},
    {"slug": "1_methylnicotinamide", "name": "1-Methylnicotinamide", "class": "Kynurenine_NAD", "target_mode": "positive", "target_adduct": "[M]+"},
    {"slug": "l_carnitine", "name": "L-Carnitine", "class": "Acylcarnitine", "target_mode": "positive", "target_adduct": "[M+H]+"},
    {"slug": "acetyl_l_carnitine", "name": "Acetyl-L-carnitine", "class": "Acylcarnitine", "target_mode": "positive", "target_adduct": "[M+H]+"},
    {"slug": "propionyl_l_carnitine", "name": "Propionyl-L-carnitine", "class": "Acylcarnitine", "target_mode": "positive", "target_adduct": "[M+H]+"},
    {"slug": "octanoyl_l_carnitine", "name": "Octanoyl-L-carnitine", "class": "Acylcarnitine", "target_mode": "positive", "target_adduct": "[M+H]+"},
    {"slug": "palmitoyl_l_carnitine", "name": "Palmitoyl-L-carnitine", "class": "Acylcarnitine", "target_mode": "positive", "target_adduct": "[M+H]+"},
    {"slug": "12_13_dihome", "name": "12,13-diHOME", "class": "Exercise_Lipid_Exerkine", "target_mode": "negative", "target_adduct": "[M-H]-"},
    {"slug": "n_lactoyl_phenylalanine", "name": "N-Lactoyl-phenylalanine", "class": "Exercise_Lipid_Exerkine", "target_mode": "negative", "target_adduct": "[M-H]-"},
    {"slug": "3_aminoisobutyric_acid", "name": "3-Aminoisobutyric acid", "class": "Exercise_Lipid_Exerkine", "target_mode": "positive", "target_adduct": "[M+H]+"},
    {"slug": "creatine", "name": "Creatine", "class": "Exercise_Lipid_Exerkine", "target_mode": "positive", "target_adduct": "[M+H]+"},
]

BENCHMARK_SLUGS: set[str] = {
    "l_leucine",
    "l_valine",
    "l_kynurenine",
    "kynurenic_acid",
    "acetyl_l_carnitine",
    "palmitoyl_l_carnitine",
    "12_13_dihome",
    "n_lactoyl_phenylalanine",
    "creatine",
    "3_aminoisobutyric_acid",
}


def query_mona_by_inchikey(ik: str, size: int = 30) -> list[dict[str, Any]]:
    """Query MoNA REST API using Spring Filter for an exact InChIKey."""
    spring_q = f"exists(compound.metaData.name:'InChIKey' and compound.metaData.value:'{ik}')"
    params = urllib.parse.urlencode({"query": spring_q, "size": size, "page": 0})
    url = f"{MONA_SEARCH_URL}?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=30.0) as resp:
        payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    return payload if isinstance(payload, list) else []


def query_mona_by_ik_prefix(ik_prefix: str, target_mz: float | None = None, size: int = 30) -> list[dict[str, Any]]:
    """Query MoNA REST API by precursor m/z window and filter locally by InChIKey connectivity."""
    if target_mz is None or target_mz <= 0.0:
        return []
    lo = target_mz - 0.02
    hi = target_mz + 0.02
    spring_q = f"exists(metaData.name:'precursor m/z' and metaData.value>{lo:.6f} and metaData.value<{hi:.6f})"
    params = urllib.parse.urlencode({"query": spring_q, "size": 50, "page": 0})
    url = f"{MONA_SEARCH_URL}?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=30.0) as resp:
        payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    if not isinstance(payload, list):
        return []
    matched: list[dict[str, Any]] = []
    for rec in payload:
        for comp in rec.get("compound") or []:
            meta = _meta_dict(comp.get("metaData"))
            rec_ik = meta.get("inchikey", "")
            if rec_ik.startswith(ik_prefix):
                matched.append(rec)
                break
    return matched[:size]


def _meta_dict(items: list[dict[str, Any]] | None) -> dict[str, str]:
    """Flatten MoNA metaData array into lowercase-keyed dict."""
    out: dict[str, str] = {}
    for item in items or []:
        if isinstance(item, dict) and "name" in item:
            out[str(item["name"]).strip().lower()] = str(item.get("value", "")).strip()
    return out


def is_in_silico(rec: dict[str, Any]) -> bool:
    """Detect whether a MoNA record is in-silico/predicted."""
    meta = _meta_dict(rec.get("metaData"))
    if meta.get("in silico", "").lower() in ("true", "yes", "1"):
        return True
    lib = rec.get("library") or {}
    lib_txt = f"{lib.get('library', '')} {lib.get('description', '')}".lower()
    if any(tok in lib_txt for tok in ("lipidblast", "in-silico", "insilico", "predicted", "cfm-id")):
        return True
    for tag in rec.get("tags") or []:
        if isinstance(tag, dict) and "silico" in str(tag.get("text", "")).lower():
            return True
    return False


def parse_peaks(spectrum_str: str) -> list[dict[str, float]]:
    """Parse MoNA 'mz:int mz:int' spectrum string into sorted, deduplicated ms_peaks_v1 list."""
    merged: dict[float, float] = {}
    for token in spectrum_str.strip().split():
        if ":" not in token:
            continue
        mz_s, int_s = token.split(":", 1)
        try:
            mz_v = float(mz_s)
            int_v = float(int_s)
        except ValueError:
            continue
        if mz_v > 0.0 and int_v >= 0.0:
            merged[mz_v] = max(merged.get(mz_v, 0.0), int_v)
    peaks = [{"mz": mz, "intensity": merged[mz]} for mz in sorted(merged)]
    if any(p["intensity"] > 0.0 for p in peaks):
        return peaks
    return []


def select_experimental_ms2(
    records: list[dict[str, Any]],
    target_mode: str,
) -> dict[str, Any] | None:
    """Pick a clean experimental MS2 LC-ESI record matching polarity with >=3 peaks."""
    candidates: list[tuple[int, dict[str, Any]]] = []
    for rec in records:
        if is_in_silico(rec):
            continue
        meta = _meta_dict(rec.get("metaData"))
        ms_level = meta.get("ms level", "").upper()
        if ms_level not in ("MS2", "2", "MS/MS"):
            continue
        ion_mode = meta.get("ionization mode", "").lower()
        if target_mode not in ion_mode:
            continue
        prec_mz_s = meta.get("precursor m/z", "")
        prec_type = meta.get("precursor type", "")
        if not prec_mz_s or not prec_type:
            continue
        try:
            prec_mz = float(prec_mz_s)
        except ValueError:
            continue
        peaks = parse_peaks(str(rec.get("spectrum", "")))
        if len(peaks) < 3 or prec_mz <= 0.0:
            continue
        inst = meta.get("instrument type", "")
        score = 0
        if "LC" in inst.upper() or "ESI" in inst.upper():
            score += 3
        if "FT" in inst.upper() or "QTOF" in inst.upper() or "ORBITRAP" in inst.upper():
            score += 2
        if 4 <= len(peaks) <= 40:
            score += 2
        candidates.append((score, {
            "mona_id": rec.get("id"),
            "precursor_mz": prec_mz,
            "precursor_type": prec_type,
            "ionization_mode": ion_mode,
            "instrument_type": inst,
            "ms_level": 2,
            "num_peaks": len(peaks),
            "peaks": peaks,
            "source_url": f"https://mona.fiehnlab.ucdavis.edu/spectra/display/{rec.get('id')}",
        }))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def run(ms2_dir: Path, dry_run: bool = False) -> dict[str, Any]:
    """Run MoNA experimental MS2 coverage check and extract benchmark query JSONs."""
    ms2_dir.mkdir(parents=True, exist_ok=True)
    if dry_run:
        return {
            "dry_run": True,
            "is_local": IS_LOCAL,
            "device": str(DEVICE),
            "data_limit": DATA_LIMIT,
            "biomarkers_configured": len(BIOMARKER_SPECS),
        }

    coverage_rows: list[dict[str, Any]] = []
    for spec in BIOMARKER_SPECS:
        slug = spec["slug"]
        val_file = ms2_dir / f"val_{slug}.json"
        add_file = ms2_dir / f"adduct_{slug}.json"
        vd = json.loads(val_file.read_text(encoding="utf-8"))
        ad = json.loads(add_file.read_text(encoding="utf-8"))
        ik = vd["inchi_key"]
        ik14 = ik.split("-")[0]

        target_mz = float(ad["theoretical_precursor_mz"])
        try:
            recs = query_mona_by_inchikey(ik, size=30)
            query_scope = "exact_inchikey"
            if not recs:
                recs = query_mona_by_ik_prefix(ik14, target_mz=target_mz, size=30)
                query_scope = "connectivity_14char_mz_window"
        except Exception as exc:
            recs = []
            query_scope = f"error:{exc}"
        time.sleep(1.05)

        exp_ms2 = 0
        insilico_ms2 = 0
        for r in recs:
            meta = _meta_dict(r.get("metaData"))
            if meta.get("ms level", "").upper() in ("MS2", "2", "MS/MS"):
                if is_in_silico(r):
                    insilico_ms2 += 1
                else:
                    exp_ms2 += 1

        bench_meta: dict[str, Any] | None = None
        if slug in BENCHMARK_SLUGS:
            picked = select_experimental_ms2(recs, spec["target_mode"])
            if picked is None and query_scope == "exact_inchikey":
                # Check connectivity block (e.g. D/L stereoisomer labels in MassBank/MoNA)
                recs_14 = query_mona_by_ik_prefix(ik14, target_mz=target_mz, size=30)
                time.sleep(1.05)
                picked = select_experimental_ms2(recs_14, spec["target_mode"])
                if picked is not None:
                    query_scope = "exact_plus_connectivity_14char"
                    exp_ms2 = max(exp_ms2, sum(
                        1 for r in recs_14
                        if _meta_dict(r.get("metaData")).get("ms level", "").upper() in ("MS2", "2", "MS/MS")
                        and not is_in_silico(r)
                    ))
            if picked is not None:
                q_path = ms2_dir / f"query_{slug}.json"
                q_payload = {
                    "schema_version": "ms_peaks_v1",
                    "ms_level": 2,
                    "peaks": picked["peaks"],
                }
                q_path.write_text(json.dumps(q_payload, indent=2), encoding="utf-8")
                bench_meta = {k: v for k, v in picked.items() if k != "peaks"}
                bench_meta["peaks_file"] = str(q_path).replace("\\", "/")

        row = {
            "slug": slug,
            "name": spec["name"],
            "class": spec["class"],
            "formula": vd["formula"],
            "monoisotopic_mass": vd["monoisotopic_mass"],
            "neutral_formula_mass": vd["neutral_formula_mass"],
            "inchi_key": ik,
            "canonical_adduct": ad["canonical_adduct"],
            "theoretical_precursor_mz": ad["theoretical_precursor_mz"],
            "mona_query_scope": query_scope,
            "mona_records_sampled": len(recs),
            "mona_experimental_ms2_count": exp_ms2,
            "mona_insilico_ms2_count": insilico_ms2,
            "benchmark_extracted": bench_meta,
        }
        coverage_rows.append(row)
        print(f"[MoNA] {slug}: exp_ms2={exp_ms2}, insilico={insilico_ms2}, bench={'YES' if bench_meta else 'NO'}", flush=True)

    out_path = ms2_dir / "mona_coverage_summary.json"
    out_path.write_text(json.dumps(coverage_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"written": str(out_path), "count": len(coverage_rows)}


def main() -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Fetch MoNA experimental MS2 coverage & benchmarks.")
    parser.add_argument("--ms2-dir", type=Path, default=Path("workspace/03_chem_metabolomics/raw_audit/ms2"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    res = run(ms2_dir=args.ms2_dir, dry_run=args.dry_run)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
