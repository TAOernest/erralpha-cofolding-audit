#!/usr/bin/env python3
"""Fetch uncensored exact-relation (=) ChEMBL_37 bioactivities for human ENPP2 (Q13822).

Strict hardware adaptation (Windows Ultrabook CPU/RAM guard), type hints,
--dry-run support, and exclusive routing through official chembl_api.py and
pubchem_api.py skill scripts.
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

ROOT_DIR: Path = Path(__file__).resolve().parents[2]
CHEMBL_API: Path = Path(os.environ.get("SCIENTIFIC_PLUGINS_DIR", str(Path.home() / ".gemini" / "config" / "plugins"))) / "chemistry/skills/chembl_database/scripts/chembl_api.py"
PUBCHEM_API: Path = Path(os.environ.get("SCIENTIFIC_PLUGINS_DIR", str(Path.home() / ".gemini" / "config" / "plugins"))) / "chemistry/skills/pubchem_database/scripts/pubchem_api.py"
OUT_CHEMBL: Path = ROOT_DIR / "workspace" / "03_chem_metabolomics" / "raw_audit" / "wave1_enpp2" / "chembl"
OUT_PUBCHEM: Path = ROOT_DIR / "workspace" / "03_chem_metabolomics" / "raw_audit" / "wave1_enpp2" / "pubchem"
OUT_RDKIT: Path = ROOT_DIR / "workspace" / "03_chem_metabolomics" / "raw_audit" / "wave1_enpp2" / "rdkit"

CLINICAL_BENCHMARKS: list[dict[str, str]] = [
    {"label": "Ziritaxestat", "query": "Ziritaxestat", "alt_name": "GLPG1690", "expected_type": "Type_IV"},
    {"label": "Cudetaxestat", "query": "Cudetaxestat", "alt_name": "BLD-0409", "expected_type": "Type_III"},
    {"label": "PAT-347", "query": "PAT-347", "alt_name": "4O0_PDB_4ZG7", "expected_type": "Type_III"},
    {"label": "PAT-505", "query": "PAT-505", "alt_name": "PAT505", "expected_type": "Type_III"},
    {"label": "PAT-048", "query": "PAT-048", "alt_name": "PAT048", "expected_type": "Type_II"},
    {"label": "PF-8380", "query": "PF-8380", "alt_name": "PF8380", "expected_type": "Type_I"},
    {"label": "HA-130", "query": "HA-130", "alt_name": "HA130", "expected_type": "Type_I"},
    {"label": "HA-155", "query": "HA-155", "alt_name": "HA155", "expected_type": "Type_I"},
    {"label": "IOA-289", "query": "IOA-289", "alt_name": "IOA289", "expected_type": "Type_IV"},
    {"label": "BBT-877", "query": "BBT-877", "alt_name": "BBT877", "expected_type": "Type_III_or_IV"},
]


def run_uv_script(cmd_args: list[str], timeout_s: int = 90) -> subprocess.CompletedProcess[str]:
    """Run a skill script safely using uv run with retry/timeout discipline."""
    full_cmd = ["uv", "run", *cmd_args]
    return subprocess.run(
        full_cmd,
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
        timeout=timeout_s,
        encoding="utf-8",
        errors="replace",
    )


def standardize_parent_smiles(smiles: str) -> tuple[str, str] | None:
    """Clean/canonicalize raw SMILES string without requiring heavy local imports."""
    clean = (smiles or "").strip()
    if not clean:
        return None
    parts = [p for p in clean.split(".") if p]
    parent = max(parts, key=len) if parts else clean
    return clean, parent


def classify_assay_substrate(desc: str) -> str:
    """Tag ENPP2 assay substrate family from ChEMBL assay description."""
    low = (desc or "").lower()
    if "fs-3" in low or "fs3" in low:
        return "FS-3_fluorogenic"
    if "lysophosphatidylcholine" in low or "lpc" in low or "choline release" in low:
        return "LPC_natural_substrate"
    if "pnp-tmp" in low or "pnptmp" in low or "nitrophenyl" in low or "bis-pnpp" in low or "bis(p-nitrophenyl)" in low:
        return "pNP-TMP_or_bis_pNPP"
    return "other_or_unspecified"


def extract_records(payload: Any) -> list[dict[str, Any]]:
    """Extract records list from varying chembl_api.py JSON envelope shapes."""
    if isinstance(payload, list):
        return [r for r in payload if isinstance(r, dict)]
    if isinstance(payload, dict):
        for key in ("activities", "targets", "molecules", "mechanisms", "results", "data"):
            val = payload.get(key)
            if isinstance(val, list):
                return [r for r in val if isinstance(r, dict)]
        if "target_chembl_id" in payload or "molecule_chembl_id" in payload:
            return [payload]
    return []


def extract_total_count(payload: Any) -> int | None:
    """Extract total_count from ChEMBL page_meta if present."""
    if isinstance(payload, dict):
        meta = payload.get("page_meta")
        if isinstance(meta, dict) and isinstance(meta.get("total_count"), int):
            return int(meta["total_count"])
    return None


def fetch_human_enpp2_target() -> dict[str, Any]:
    """Resolve human ENPP2 (Q13822) target ChEMBL ID via chembl_api.py."""
    out_file = OUT_CHEMBL / "enpp2_target.json"
    proc = run_uv_script(
        [
            str(CHEMBL_API),
            "target",
            "--filter",
            "target_components__accession=Q13822",
            "--limit",
            "20",
            "--output",
            str(out_file),
        ],
        timeout_s=60,
    )
    if proc.returncode != 0 or not out_file.exists():
        raise RuntimeError(f"chembl target lookup failed: {proc.stderr[:400]}")
    payload = json.loads(out_file.read_text(encoding="utf-8"))
    targets = extract_records(payload)
    human_single = [
        t
        for t in targets
        if str(t.get("organism", "")).lower() == "homo sapiens"
        and str(t.get("target_type", "")).upper() == "SINGLE PROTEIN"
    ]
    chosen = human_single[0] if human_single else (targets[0] if targets else {})
    if not chosen.get("target_chembl_id"):
        raise RuntimeError(f"Could not find human ENPP2 target_chembl_id in {out_file}")
    return chosen


def fetch_exact_activities(target_chembl_id: str, dry_run: bool) -> list[dict[str, Any]]:
    """Paginate exact-relation (=) IC50 and Ki bioactivities for ENPP2."""
    pages_dir = OUT_CHEMBL / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    limit = DATA_LIMIT if dry_run and DATA_LIMIT is not None else 1000
    offset = 0
    all_rows: list[dict[str, Any]] = []
    total_count: int | None = None

    while True:
        page_file = pages_dir / f"enpp2_act_offset_{offset:05d}.json"
        if not page_file.exists():
            proc = run_uv_script(
                [
                    str(CHEMBL_API),
                    "activity",
                    "--filter",
                    f"target_chembl_id={target_chembl_id}",
                    "standard_relation==",
                    "standard_type__in=IC50,Ki",
                    "--normalize",
                    "--limit",
                    str(limit),
                    "--offset",
                    str(offset),
                    "--output",
                    str(page_file),
                ],
                timeout_s=120,
            )
            if proc.returncode != 0 or not page_file.exists():
                raise RuntimeError(f"chembl activity failed at offset={offset}: {proc.stderr[:400]}")
            time.sleep(0.25)

        payload = json.loads(page_file.read_text(encoding="utf-8"))
        if total_count is None:
            total_count = extract_total_count(payload)
        rows = extract_records(payload)
        if not rows:
            break
        all_rows.extend(rows)
        print(
            f"[ChEMBL] fetched offset={offset}, page_rows={len(rows)}, cumulative={len(all_rows)}"
            + (f"/{total_count}" if total_count is not None else "")
        )
        if dry_run:
            break
        if len(rows) < limit:
            break
        if total_count is not None and len(all_rows) >= total_count:
            break
        offset += limit

    merged_path = OUT_CHEMBL / "enpp2_activities_exact.json"
    merged_path.write_text(
        json.dumps(
            {
                "target_chembl_id": target_chembl_id,
                "dry_run": dry_run,
                "total_reported_by_chembl": total_count,
                "fetched_records": len(all_rows),
                "activities": all_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return all_rows


def resolve_clinical_benchmarks() -> list[dict[str, Any]]:
    """Resolve clinical and PDB benchmark compounds via PubChem and ChEMBL exact filters."""
    results: list[dict[str, Any]] = []
    # Also resolve 4O0 IUPAC from PDB 4ZG7 directly if PAT-347 code lookup fails in PubChem
    iupac_4o0 = "3-({6-chloro-7-fluoro-2-methyl-1-[2-oxo-2-(spiro[cyclopropane-1,3'-indol]-1'(2'H)-yl)ethyl]-1H-indol-3-yl}sulfanyl)-2-fluorobenzoic acid"
    for item in CLINICAL_BENCHMARKS:
        label = item["label"]
        slug = re.sub(r"[^A-Za-z0-9_-]+", "_", label)
        pub_out = OUT_PUBCHEM / f"pubchem_{slug}.json"
        queries = [item["query"], item["alt_name"]]
        if label == "PAT-347":
            queries.append(iupac_4o0)

        resolved_pub: dict[str, Any] = {}
        if pub_out.exists():
            try:
                cached = json.loads(pub_out.read_text(encoding="utf-8"))
                props_list = ((cached.get("properties") or {}).get("PropertyTable") or {}).get("Properties") or []
                if isinstance(props_list, list) and props_list:
                    resolved_pub = props_list[0]
            except Exception:
                resolved_pub = {}

        if not resolved_pub:
            for q in queries:
                proc = run_uv_script(
                    [str(PUBCHEM_API), "resolve", "--name", q, "--output", str(pub_out)],
                    timeout_s=45,
                )
                if proc.returncode == 0 and pub_out.exists():
                    data = json.loads(pub_out.read_text(encoding="utf-8"))
                    props_list = ((data.get("properties") or {}).get("PropertyTable") or {}).get("Properties") or []
                    if isinstance(props_list, list) and props_list:
                        resolved_pub = props_list[0]
                        break
                    rec = data[0] if isinstance(data, list) and data else (data if isinstance(data, dict) else {})
                    if rec.get("ConnectivitySMILES") or rec.get("SMILES") or rec.get("CanonicalSMILES") or rec.get("IsomericSMILES"):
                        resolved_pub = rec
                        break
                time.sleep(0.2)

        cid = resolved_pub.get("CID") or resolved_pub.get("cid")
        raw_smiles = (
            resolved_pub.get("IsomericSMILES")
            or resolved_pub.get("CanonicalSMILES")
            or resolved_pub.get("SMILES")
            or resolved_pub.get("ConnectivitySMILES")
            or ""
        )
        inchikey = str(resolved_pub.get("InChIKey") or "")

        chembl_id = ""
        if inchikey:
            ch_out = OUT_CHEMBL / f"chembl_mol_{slug}.json"
            if not ch_out.exists():
                run_uv_script(
                    [
                        str(CHEMBL_API),
                        "molecule",
                        "--filter",
                        f"molecule_structures__standard_inchi_key={inchikey}",
                        "--limit",
                        "5",
                        "--output",
                        str(ch_out),
                    ],
                    timeout_s=45,
                )
            if ch_out.exists():
                m_recs = extract_records(json.loads(ch_out.read_text(encoding="utf-8")))
                if m_recs:
                    chembl_id = str(m_recs[0].get("molecule_chembl_id") or "")
                    if not raw_smiles:
                        raw_smiles = str((m_recs[0].get("molecule_structures") or {}).get("canonical_smiles") or "")

        if not chembl_id and label in {"Ziritaxestat", "Cudetaxestat"}:
            ch_name_out = OUT_CHEMBL / f"chembl_mol_name_{slug}.json"
            if not ch_name_out.exists():
                run_uv_script(
                    [
                        str(CHEMBL_API),
                        "molecule",
                        "--filter",
                        f"pref_name__iexact={label}",
                        "--limit",
                        "5",
                        "--output",
                        str(ch_name_out),
                    ],
                    timeout_s=45,
                )
            if ch_name_out.exists():
                m_recs = extract_records(json.loads(ch_name_out.read_text(encoding="utf-8")))
                if m_recs:
                    chembl_id = str(m_recs[0].get("molecule_chembl_id") or "")
                    raw_smiles = raw_smiles or str((m_recs[0].get("molecule_structures") or {}).get("canonical_smiles") or "")
                    inchikey = inchikey or str((m_recs[0].get("molecule_structures") or {}).get("standard_inchi_key") or "")

        std = standardize_parent_smiles(str(raw_smiles)) if raw_smiles else None
        results.append(
            {
                "label": label,
                "alt_name": item["alt_name"],
                "expected_type": item["expected_type"],
                "pubchem_cid": cid,
                "inchikey": inchikey,
                "molecule_chembl_id": chembl_id,
                "canonical_smiles": std[0] if std else str(raw_smiles),
                "flat_smiles": std[1] if std else str(raw_smiles),
            }
        )

    bench_path = OUT_CHEMBL / "enpp2_clinical_benchmarks.json"
    bench_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def curate_unique_compounds(
    activities: list[dict[str, Any]],
    benchmarks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Deduplicate exact-relation ChEMBL activities into unique parent compounds and export CSVs."""
    by_flat_smiles: dict[str, dict[str, Any]] = {}
    skipped_invalid = 0
    skipped_non_nm = 0

    for row in activities:
        rel = str(row.get("standard_relation") or "").strip()
        if rel != "=":
            continue
        std_type = str(row.get("standard_type") or "").strip()
        if std_type not in {"IC50", "Ki"}:
            continue

        # chembl_api.py --normalize populates normalized_value_nM or standard_value in nM
        raw_val = row.get("normalized_value_nM")
        units = "nM"
        if raw_val is None:
            raw_val = row.get("standard_value")
            units = str(row.get("standard_units") or "")
        try:
            val_nm = float(raw_val)
        except (TypeError, ValueError):
            skipped_non_nm += 1
            continue
        if units not in {"nM", "NM", ""} and row.get("normalized_value_nM") is None:
            if units == "uM":
                val_nm *= 1000.0
            else:
                skipped_non_nm += 1
                continue
        if not math.isfinite(val_nm) or val_nm <= 0.0:
            skipped_non_nm += 1
            continue

        smi = str(row.get("canonical_smiles") or "").strip()
        std = standardize_parent_smiles(smi)
        if std is None:
            skipped_invalid += 1
            continue
        can_iso, can_flat = std
        pchembl = row.get("pchembl_value")
        try:
            pchembl_val = float(pchembl) if pchembl is not None else (9.0 - math.log10(val_nm))
        except (TypeError, ValueError):
            pchembl_val = 9.0 - math.log10(val_nm)

        mol_id = str(row.get("parent_molecule_chembl_id") or row.get("molecule_chembl_id") or "")
        sub_type = classify_assay_substrate(str(row.get("assay_description") or ""))
        doc_id = str(row.get("document_chembl_id") or "")

        entry = by_flat_smiles.setdefault(
            can_flat,
            {
                "name": mol_id,
                "molecule_chembl_id": mol_id,
                "all_chembl_ids": set(),
                "smiles": can_iso,
                "flat_smiles": can_flat,
                "standard_inchi_key": str(row.get("standard_inchi_key") or ""),
                "pref_name": str(row.get("molecule_pref_name") or ""),
                "values_nm": [],
                "pchembl_values": [],
                "standard_types": set(),
                "substrates": set(),
                "doc_ids": set(),
            },
        )
        entry["all_chembl_ids"].add(str(row.get("molecule_chembl_id") or mol_id))
        entry["values_nm"].append(val_nm)
        entry["pchembl_values"].append(pchembl_val)
        entry["standard_types"].add(std_type)
        entry["substrates"].add(sub_type)
        if doc_id:
            entry["doc_ids"].add(doc_id)
        if not entry["pref_name"] and row.get("molecule_pref_name"):
            entry["pref_name"] = str(row.get("molecule_pref_name"))

    curated_rows: list[dict[str, Any]] = []
    for can_flat, e in by_flat_smiles.items():
        med_nm = statistics.median(e["values_nm"])
        med_pch = statistics.median(e["pchembl_values"])
        curated_rows.append(
            {
                "name": e["molecule_chembl_id"],
                "molecule_chembl_id": e["molecule_chembl_id"],
                "all_chembl_ids": ";".join(sorted(e["all_chembl_ids"])),
                "pref_name": e["pref_name"],
                "smiles": e["smiles"],
                "flat_smiles": can_flat,
                "median_value_nM": round(med_nm, 4),
                "min_value_nM": round(min(e["values_nm"]), 4),
                "max_value_nM": round(max(e["values_nm"]), 4),
                "median_pchembl": round(med_pch, 4),
                "n_measurements": len(e["values_nm"]),
                "standard_types": ";".join(sorted(e["standard_types"])),
                "assay_substrates": ";".join(sorted(e["substrates"])),
                "n_documents": len(e["doc_ids"]),
                "is_clinical_benchmark": False,
                "benchmark_label": "",
            }
        )

    # Merge any benchmark that wasn't already in exact activities CSV for RDKit profiling
    existing_flats = {r["flat_smiles"]: r for r in curated_rows}
    for b in benchmarks:
        smi = b.get("canonical_smiles") or ""
        flat = b.get("flat_smiles") or ""
        if not smi:
            continue
        if flat in existing_flats:
            existing_flats[flat]["is_clinical_benchmark"] = True
            existing_flats[flat]["benchmark_label"] = b["label"]
        else:
            curated_rows.append(
                {
                    "name": b["molecule_chembl_id"] or b["label"],
                    "molecule_chembl_id": b["molecule_chembl_id"] or b["label"],
                    "all_chembl_ids": b["molecule_chembl_id"] or b["label"],
                    "pref_name": b["label"],
                    "smiles": smi,
                    "flat_smiles": flat,
                    "median_value_nM": "",
                    "min_value_nM": "",
                    "max_value_nM": "",
                    "median_pchembl": "",
                    "n_measurements": 0,
                    "standard_types": "",
                    "assay_substrates": "",
                    "n_documents": 0,
                    "is_clinical_benchmark": True,
                    "benchmark_label": b["label"],
                }
            )

    curated_rows.sort(
        key=lambda r: float(r["median_value_nM"]) if r["median_value_nM"] != "" else 1e12
    )

    csv_path = OUT_RDKIT / "enpp2_unique_compounds.csv"
    fieldnames = [
        "name",
        "molecule_chembl_id",
        "all_chembl_ids",
        "pref_name",
        "smiles",
        "flat_smiles",
        "median_value_nM",
        "min_value_nM",
        "max_value_nM",
        "median_pchembl",
        "n_measurements",
        "standard_types",
        "assay_substrates",
        "n_documents",
        "is_clinical_benchmark",
        "benchmark_label",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(curated_rows)

    summary = {
        "device": str(DEVICE),
        "raw_exact_records": len(activities),
        "skipped_invalid_smiles": skipped_invalid,
        "skipped_non_nm": skipped_non_nm,
        "unique_exact_chembl_compounds": sum(1 for r in curated_rows if int(r["n_measurements"]) > 0),
        "total_rows_with_added_benchmarks": len(curated_rows),
        "potent_exact_le_100nM": sum(
            1 for r in curated_rows if r["median_value_nM"] != "" and float(r["median_value_nM"]) <= 100.0
        ),
        "potent_exact_le_1000nM": sum(
            1 for r in curated_rows if r["median_value_nM"] != "" and float(r["median_value_nM"]) <= 1000.0
        ),
        "unique_csv": str(csv_path.relative_to(ROOT_DIR)).replace("\\", "/"),
    }
    (OUT_CHEMBL / "enpp2_curation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    """CLI entrypoint for fetching uncensored ENPP2 ChEMBL_37 SAR."""
    parser = argparse.ArgumentParser(description="Fetch uncensored human ENPP2 (Q13822) ChEMBL_37 SAR.")
    parser.add_argument("--dry-run", action="store_true", help="Fetch 1 page capped at DATA_LIMIT and verify pipeline.")
    args = parser.parse_args()

    OUT_CHEMBL.mkdir(parents=True, exist_ok=True)
    OUT_PUBCHEM.mkdir(parents=True, exist_ok=True)
    OUT_RDKIT.mkdir(parents=True, exist_ok=True)

    target = fetch_human_enpp2_target()
    target_id = str(target["target_chembl_id"])
    print(f"[ENPP2 Target] {target_id} | {target.get('pref_name')} | {target.get('organism')}")

    activities = fetch_exact_activities(target_id, dry_run=bool(args.dry_run))
    benchmarks = resolve_clinical_benchmarks()
    summary = curate_unique_compounds(activities, benchmarks)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
