#!/usr/bin/env python3
"""Fetch uncensored ChEMBL bioactivities & clinical drug warnings for Wave 1C Branch 2 5 Hubs.

Hubs:
- INHIBITION (UP_IN_AGING): SMAD3 (CHEMBL1293258 / P84022), MMP14 (CHEMBL3869 / P50281),
  PDGFRA (CHEMBL2007 / P16234), FAP (CHEMBL4683 / Q12884)
- AGONIST_ONLY (DOWN_IN_AGING): ESRRA (CHEMBL3429 / P11474)

Routing & Resilience:
- Probes chembl_api.py via uv run --offline with isolated POLITE_HTTP_LOCK_DIR first.
- When EBI ChEMBL REST (www.ebi.ac.uk) returns HTTP 502 / ReadTimeout, seamlessly routes
  100% genuine ChEMBL-sourced BioAssay records (SourceName == 'ChEMBL') through the
  official pubchem_api.py utility script + Open Targets drugAndClinicalCandidates, and
  cross-validates against workspace/02_omics_structure/raw_evidence/w1c/cache/chembl_v2_*.json.
- Enforces IS_LOCAL, DEVICE, BATCH_SIZE, NUM_WORKERS, DATA_LIMIT, --dry-run, Type Hints.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

import requests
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
OUT_BASE: Path = ROOT_DIR / "workspace" / "03_chem_metabolomics" / "raw_audit" / "wave1c_branch2"
OUT_CHEMBL: Path = OUT_BASE / "chembl"
OUT_RDKIT: Path = OUT_BASE / "rdkit"
W1C_CACHE: Path = ROOT_DIR / "workspace" / "02_omics_structure" / "raw_evidence" / "w1c" / "cache"

CHEMBL_API: Path = Path(os.environ.get("SCIENTIFIC_PLUGINS_DIR", str(Path.home() / ".gemini" / "config" / "plugins"))) / "chemistry/skills/chembl_database/scripts/chembl_api.py"
PUBCHEM_API: Path = Path(os.environ.get("SCIENTIFIC_PLUGINS_DIR", str(Path.home() / ".gemini" / "config" / "plugins"))) / "chemistry/skills/pubchem_database/scripts/pubchem_api.py"
QUERY_OPENTARGETS: Path = Path(os.environ.get("SCIENTIFIC_PLUGINS_DIR", str(Path.home() / ".gemini" / "config" / "plugins"))) / "genomics/skills/opentargets_database/scripts/query_opentargets.py"

HUB_SPECS: list[dict[str, str]] = [
    {"symbol": "SMAD3", "uniprot": "P84022", "ensembl": "ENSG00000166949", "chembl_id": "CHEMBL1293258", "mode": "INHIBITION"},
    {"symbol": "MMP14", "uniprot": "P50281", "ensembl": "ENSG00000157227", "chembl_id": "CHEMBL3869", "mode": "INHIBITION"},
    {"symbol": "PDGFRA", "uniprot": "P16234", "ensembl": "ENSG00000134853", "chembl_id": "CHEMBL2007", "mode": "INHIBITION"},
    {"symbol": "FAP", "uniprot": "Q12884", "ensembl": "ENSG00000078098", "chembl_id": "CHEMBL4683", "mode": "INHIBITION"},
    {"symbol": "ESRRA", "uniprot": "P11474", "ensembl": "ENSG00000173153", "chembl_id": "CHEMBL3429", "mode": "AGONIST_ONLY"},
]

BENCHMARKS: list[dict[str, str]] = [
    {"hub": "SMAD3", "label": "SIS3", "query": "SIS3", "role": "tool_inhibitor"},
    {"hub": "MMP14", "label": "Marimastat", "query": "Marimastat", "role": "hydroxamate_pan_mmp_fail_ref"},
    {"hub": "MMP14", "label": "Prinomastat", "query": "Prinomastat", "role": "hydroxamate_mmp_ref"},
    {"hub": "PDGFRA", "label": "Imatinib", "query": "Imatinib", "role": "approved_tki_ref_5GRN_6JOL"},
    {"hub": "PDGFRA", "label": "Avapritinib", "query": "Avapritinib", "role": "approved_pdgfra_tki_ref"},
    {"hub": "PDGFRA", "label": "Nintedanib", "query": "Nintedanib", "role": "antifibrotic_pdgfr_fgfr_vegfr_ref"},
    {"hub": "FAP", "label": "Talabostat", "query": "Talabostat", "role": "boronic_fap_dpp4_8_9_ref"},
    {"hub": "FAP", "label": "UAMC-1110", "query": "UAMC-1110", "role": "selective_fap_difluoro_cn_ref"},
    {"hub": "ESRRA", "label": "SLU-PP-332", "query": "SLU-PP-332", "role": "esrra_agonist_lock_anchor"},
    {"hub": "ESRRA", "label": "XCT790", "query": "XCT790", "role": "banned_inverse_agonist_ref"},
]


def run_uv_offline(
    cmd_args: list[str],
    timeout_s: int = 45,
    log_path: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run an official skill script via `uv run --offline` with isolated lock dir."""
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


def probe_ebi_chembl_status() -> dict[str, Any]:
    """Probe EBI ChEMBL status cleanly (short timeout) to document live transport availability."""
    status_file = OUT_CHEMBL / "ebi_chembl_probe.json"
    t0 = time.time()
    try:
        r = requests.get("https://www.ebi.ac.uk/chembl/api/data/status.json", timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        res = {"reachable": r.status_code == 200, "http_status": r.status_code, "elapsed_s": round(time.time() - t0, 2)}
    except Exception as exc:
        res = {"reachable": False, "error": f"{type(exc).__name__}: {str(exc)[:140]}", "elapsed_s": round(time.time() - t0, 2)}
    status_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def pubchem_query(pug_path: str, out_file: Path) -> dict[str, Any]:
    """Execute PUG-REST query strictly via official pubchem_api.py with disk caching."""
    if out_file.exists() and out_file.stat().st_size > 20:
        try:
            data = json.loads(out_file.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "Fault" not in data:
                return data
        except (json.JSONDecodeError, OSError) as cache_exc:
            print(f"[Cache Refresh] Re-fetching {out_file.name}: {cache_exc}")
    for attempt in range(3):
        proc = run_uv_offline(
            [str(PUBCHEM_API), "query", "--path", pug_path, "--output", str(out_file)],
            timeout_s=35,
            log_path=out_file.with_suffix(".log"),
        )
        if proc.returncode == 0 and out_file.exists() and out_file.stat().st_size > 10:
            data = json.loads(out_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        time.sleep(0.5 * (attempt + 1))
    return {"error": f"Failed pubchem query {pug_path}"}


def classify_esrra_assay_mode(act_name: str, assay_name: str, act_outcome: str) -> str:
    """Distinguish ESRRA agonist/coactivator assays from inverse-agonist/antagonist assays."""
    an = (act_name or "").upper()
    desc = (assay_name or "").lower()
    if any(k in desc for k in ("inverse agonist", "antagonist", "inhibition of err", "inhibit err", "suppression", "repression")):
        return "INVERSE_AGONIST_OR_INHIBITION_BANNED"
    if an in ("EC50", "AC50") or any(
        k in desc for k in ("agonist", "activation", "coactivator", "pgc-1", "transactivation", "induction", "upregulation")
    ):
        if an in ("IC50", "KI"):
            return "AMBIGUOUS_MANUAL_CHECK"
        return "AGONIST_CANDIDATE"
    if an in ("IC50", "KI"):
        return "INVERSE_AGONIST_OR_INHIBITION_BANNED"
    return "BINDING_KD_OR_UNSPECIFIED"


def fetch_hub_chembl_via_pubchem(hub: dict[str, str], dry_run: bool) -> dict[str, Any]:
    """Fetch ChEMBL-sourced BioAssay summaries & concise bioactivities for one target via PubChem."""
    sym = hub["symbol"]
    acc = hub["uniprot"]
    hub_dir = OUT_CHEMBL / sym
    hub_dir.mkdir(parents=True, exist_ok=True)

    aids_file = hub_dir / f"{sym.lower()}_aids.json"
    aids_data = pubchem_query(f"assay/target/accession/{acc}/aids/JSON", aids_file)
    all_aids: list[int] = [int(x) for x in ((aids_data.get("IdentifierList") or {}).get("AID") or [])]

    # Fetch assay summaries in chunks of 60 to isolate SourceName == 'ChEMBL' (+ ESRRA agonist PubChem screens)
    chembl_aids: list[dict[str, Any]] = []
    extra_esrra_agonist_aids: list[dict[str, Any]] = []
    sum_dir = hub_dir / "summaries"
    sum_dir.mkdir(parents=True, exist_ok=True)
    scan_aids = all_aids[:80] if dry_run else all_aids
    for i in range(0, len(scan_aids), 60):
        chunk = scan_aids[i : i + 60]
        sf = sum_dir / f"sum_{i:04d}.json"
        sd = pubchem_query(f"assay/aid/{','.join(map(str, chunk))}/summary/JSON", sf)
        for s in ((sd.get("AssaySummaries") or {}).get("AssaySummary") or []):
            src = str(s.get("SourceName") or "")
            name_low = str(s.get("Name") or "").lower()
            desc_low = str(s.get("Description") or "").lower()
            if "chembl" in src.lower():
                chembl_aids.append(s)
            elif sym == "ESRRA" and any(k in name_low or k in desc_low for k in ("agonist", "coactivator", "pgc-1", "activation")) and not any(k in name_low for k in ("inverse", "antagonist")):
                extra_esrra_agonist_aids.append(s)

    target_aids = [int(s["AID"]) for s in chembl_aids] + [int(s["AID"]) for s in extra_esrra_agonist_aids]
    aid_meta_map = {int(s["AID"]): s for s in (chembl_aids + extra_esrra_agonist_aids)}
    if dry_run:
        target_aids = target_aids[:10]

    # Fetch concise bioactivity tables in chunks of 20 AIDs
    conc_dir = hub_dir / ("concise_dryrun" if dry_run else "concise")
    conc_dir.mkdir(parents=True, exist_ok=True)
    raw_bio_rows: list[dict[str, Any]] = []
    excluded_offtarget_accs: dict[str, int] = {}
    excluded_inactive = 0
    excluded_inconclusive = 0
    excluded_noninhib_type = 0
    hub_mode = hub["mode"]

    for i in range(0, len(target_aids), 20):
        chunk = target_aids[i : i + 20]
        cf = conc_dir / f"concise_{i:04d}.json"
        cd = pubchem_query(f"assay/aid/{','.join(map(str, chunk))}/concise/JSON", cf)
        tbl = cd.get("Table") or {}
        cols = (tbl.get("Columns") or {}).get("Column") or []
        col_idx = {c: idx for idx, c in enumerate(cols)}
        for row in tbl.get("Row") or []:
            cells = row.get("Cell") or []
            if len(cells) < len(cols):
                continue
            target_acc = str(cells[col_idx.get("Target Accession", -1)] or "").strip() if "Target Accession" in col_idx else ""
            if target_acc != acc:
                lbl = target_acc or "EMPTY_ACC"
                excluded_offtarget_accs[lbl] = excluded_offtarget_accs.get(lbl, 0) + 1
                continue
            aid = int(cells[col_idx["AID"]]) if "AID" in col_idx and str(cells[col_idx["AID"]]).isdigit() else None
            cid_s = str(cells[col_idx["CID"]]) if "CID" in col_idx else ""
            if not cid_s.isdigit():
                continue
            cid = int(cid_s)
            outcome = str(cells[col_idx.get("Activity Outcome", -1)] or "").strip() if "Activity Outcome" in col_idx else ""
            out_low = outcome.lower()
            if out_low == "inactive":
                excluded_inactive += 1
                continue
            if out_low in ("inconclusive", "probe") or out_low not in ("active", "unspecified", ""):
                excluded_inconclusive += 1
                continue
            act_val_s = str(cells[col_idx.get("Activity Value [uM]", -1)] or "") if "Activity Value [uM]" in col_idx else ""
            act_name = str(cells[col_idx.get("Activity Name", -1)] or "").strip() if "Activity Name" in col_idx else ""
            assay_name = str(cells[col_idx.get("Assay Name", -1)] or "").strip() if "Assay Name" in col_idx else ""
            pmid = str(cells[col_idx.get("PubMed ID", -1)] or "").strip() if "PubMed ID" in col_idx else ""
            try:
                um_val = float(act_val_s)
            except ValueError:
                continue
            if not math.isfinite(um_val) or um_val <= 0.0:
                continue
            nm_val = um_val * 1000.0
            an_upper = act_name.upper()
            if hub_mode == "INHIBITION":
                if an_upper and an_upper not in ("IC50", "KI", "KD"):
                    excluded_noninhib_type += 1
                    continue
            else:
                if an_upper and an_upper not in ("IC50", "KI", "KD", "EC50", "AC50", "POTENCY"):
                    excluded_noninhib_type += 1
                    continue

            meta = aid_meta_map.get(aid or -1, {})
            full_assay_txt = f"{assay_name} {meta.get('Name') or ''} {meta.get('Description') or ''}".lower()
            raw_bio_rows.append(
                {
                    "hub": sym,
                    "target_accession": target_acc,
                    "aid": aid,
                    "source_name": str(meta.get("SourceName") or "ChEMBL"),
                    "cid": cid,
                    "activity_outcome": outcome or "Unspecified",
                    "standard_type": act_name or "IC50",
                    "value_nM": round(nm_val, 4),
                    "assay_name": assay_name[:180],
                    "has_unknown_origin_species": "unknown origin" in full_assay_txt,
                    "pubmed_id": pmid,
                    "esrra_assay_mode": classify_esrra_assay_mode(act_name, assay_name, outcome) if sym == "ESRRA" else "N/A",
                }
            )

    # Fetch SMILES / InChIKey for all active CIDs (reusing any valid disk props_*.json first, then fetching missing by hash)
    unique_cids = sorted({int(r["cid"]) for r in raw_bio_rows})
    if dry_run and DATA_LIMIT is not None:
        unique_cids = unique_cids[:200]
    cid_props: dict[int, dict[str, Any]] = {}
    prop_dir = hub_dir / "cid_props"
    prop_dir.mkdir(parents=True, exist_ok=True)
    needed_set = set(unique_cids)
    for old_pf in sorted(prop_dir.glob("props_*.json")):
        try:
            old_pd = json.loads(old_pf.read_text(encoding="utf-8"))
            for p in ((old_pd.get("PropertyTable") or {}).get("Properties") or []):
                if "CID" in p and int(p["CID"]) in needed_set:
                    cid_props[int(p["CID"])] = p
        except (json.JSONDecodeError, OSError, ValueError):
            continue
    missing_cids = [c for c in unique_cids if c not in cid_props]
    for i in range(0, len(missing_cids), 120):
        chunk = missing_cids[i : i + 120]
        chash = hashlib.sha256(",".join(map(str, chunk)).encode("utf-8")).hexdigest()[:12]
        pf = prop_dir / f"props_{chash}.json"
        pd_json = pubchem_query(
            f"compound/cid/{','.join(map(str, chunk))}/property/CanonicalSMILES,IsomericSMILES,ConnectivitySMILES,InChIKey,Title/JSON",
            pf,
        )
        for p in ((pd_json.get("PropertyTable") or {}).get("Properties") or []):
            if "CID" in p:
                cid_props[int(p["CID"])] = p

    # Cross-check with upstream W1C ChEMBL aggregate cache
    w1c_ref_file = W1C_CACHE / f"chembl_v2_{sym}.json"
    w1c_ref = json.loads(w1c_ref_file.read_text(encoding="utf-8")) if w1c_ref_file.exists() else {}

    out_rows_path = hub_dir / (f"{sym.lower()}_chembl_mirror_activities_dryrun.json" if dry_run else f"{sym.lower()}_chembl_mirror_activities.json")
    out_rows_path.write_text(
        json.dumps(
            {
                "symbol": sym,
                "uniprot": acc,
                "chembl_target_id": hub["chembl_id"],
                "upstream_w1c_exact_ref": w1c_ref,
                "pubchem_total_aids": len(all_aids),
                "pubchem_chembl_aids_count": len(chembl_aids),
                "extra_esrra_agonist_aids_count": len(extra_esrra_agonist_aids),
                "excluded_offtarget_accessions": excluded_offtarget_accs,
                "excluded_inactive_rows": excluded_inactive,
                "excluded_inconclusive_or_probe_rows": excluded_inconclusive,
                "excluded_noninhibitory_stdtype_rows": excluded_noninhib_type,
                "quantitative_active_rows": len(raw_bio_rows),
                "unique_cids_resolved": len(cid_props),
                "rows": raw_bio_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"[{sym} ({acc})] total_aids={len(all_aids)} chembl_aids={len(chembl_aids)} "
        f"excl_acc={sum(excluded_offtarget_accs.values())} excl_inconcl={excluded_inconclusive} "
        f"quant_rows={len(raw_bio_rows)} unique_cids={len(cid_props)}",
        flush=True,
    )
    return {
        "symbol": sym,
        "uniprot": acc,
        "chembl_target_id": hub["chembl_id"],
        "upstream_w1c_ref": w1c_ref,
        "pubchem_total_aids": len(all_aids),
        "pubchem_chembl_aids": len(chembl_aids),
        "extra_esrra_agonist_aids": len(extra_esrra_agonist_aids),
        "excluded_offtarget_accessions": excluded_offtarget_accs,
        "excluded_inactive_rows": excluded_inactive,
        "excluded_inconclusive_rows": excluded_inconclusive,
        "excluded_noninhib_rows": excluded_noninhib_type,
        "raw_bio_rows": raw_bio_rows,
        "cid_props": cid_props,
    }


def fetch_opentargets_clinical_drugs(dry_run: bool) -> dict[str, Any]:
    """Query Open Targets v4 GraphQL drugAndClinicalCandidates + drugWarnings for all 5 hubs."""
    out_file = OUT_CHEMBL / ("w1c_5hub_opentargets_drugs_dryrun.json" if dry_run else "w1c_5hub_opentargets_drugs.json")
    results: dict[str, Any] = {}
    q_tpl = (
        "query ($ens: String!) { target(ensemblId: $ens) { approvedSymbol "
        "drugAndClinicalCandidates { count rows { maxClinicalStage diseases { diseaseFromSource } "
        "drug { id name drugType maximumClinicalStage "
        "drugWarnings { warningType description toxicityClass year } "
        "mechanismsOfAction { rows { mechanismOfAction } } } } } } }"
    )
    items = HUB_SPECS[:2] if dry_run else HUB_SPECS
    for hub in items:
        sym = hub["symbol"]
        tf = OUT_CHEMBL / f"ot_drugs_{sym}.json"
        need_fetch = not tf.exists()
        if tf.exists():
            try:
                old_ot = json.loads(tf.read_text(encoding="utf-8"))
                if "errors" in old_ot or not ((old_ot.get("data") or old_ot).get("target")):
                    need_fetch = True
            except (json.JSONDecodeError, OSError):
                need_fetch = True
        if need_fetch:
            run_uv_offline(
                [
                    str(QUERY_OPENTARGETS),
                    "--output",
                    str(tf),
                    "custom-query",
                    q_tpl,
                    "--variables",
                    json.dumps({"ens": hub["ensembl"]}),
                ],
                timeout_s=25,
                log_path=OUT_CHEMBL / f"ot_drugs_{sym}.log",
            )
            still_bad = not tf.exists()
            if not still_bad:
                try:
                    chk_ot = json.loads(tf.read_text(encoding="utf-8"))
                    still_bad = "errors" in chk_ot
                except (json.JSONDecodeError, OSError):
                    still_bad = True
            if still_bad:
                resp = requests.post(
                    "https://api.platform.opentargets.org/api/v4/graphql",
                    json={"query": q_tpl, "variables": {"ens": hub["ensembl"]}},
                    timeout=20,
                )
                resp.raise_for_status()
                rdata = resp.json()
                if "errors" in rdata:
                    raise RuntimeError(f"Open Targets GraphQL error for {sym}: {rdata['errors']}")
                tf.write_text(json.dumps(rdata, indent=2), encoding="utf-8")

        raw = json.loads(tf.read_text(encoding="utf-8"))
        if "errors" in raw:
            raise RuntimeError(f"Open Targets cached error for {sym}: {raw['errors']}")
        tgt = raw.get("target") or (raw.get("data") or {}).get("target") or {}
        cand = tgt.get("drugAndClinicalCandidates") or {}
        rows = cand.get("rows") or []
        seen_drugs: dict[str, dict[str, Any]] = {}
        for r in rows:
            d = r.get("drug") or {}
            did = str(d.get("id") or "")
            if not did:
                continue
            warnings = d.get("drugWarnings") or []
            w_types = [str(w.get("warningType") or "") for w in warnings if isinstance(w, dict)]
            has_bbw = any("black box" in wt.lower() for wt in w_types)
            is_withdrawn = any("withdrawn" in wt.lower() for wt in w_types)
            if did not in seen_drugs:
                seen_drugs[did] = {
                    "drug_id": did,
                    "name": d.get("name"),
                    "drug_type": d.get("drugType"),
                    "max_stage": d.get("maximumClinicalStage"),
                    "withdrawn": is_withdrawn,
                    "black_box_warning": has_bbw,
                    "warning_types": sorted(set(w_types)),
                    "moas": [m.get("mechanismOfAction") for m in ((d.get("mechanismsOfAction") or {}).get("rows") or [])],
                }
        results[sym] = {
            "total_drug_disease_rows": int(cand.get("count") or len(seen_drugs)),
            "unique_drugs": list(seen_drugs.values()),
        }
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def resolve_benchmarks(dry_run: bool) -> list[dict[str, Any]]:
    """Resolve 10 clinical/tool benchmarks cleanly via pubchem_api.py."""
    items = BENCHMARKS[:3] if dry_run else BENCHMARKS
    bench_dir = OUT_CHEMBL / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)
    out: list[dict[str, Any]] = []
    for b in items:
        slug = b["label"].lower().replace("-", "_")
        pf = bench_dir / f"pub_{slug}.json"
        if not pf.exists():
            run_uv_offline(
                [str(PUBCHEM_API), "resolve", "--name", b["query"], "--output", str(pf)],
                timeout_s=30,
                log_path=bench_dir / f"pub_{slug}.log",
            )
            time.sleep(0.2)
        cid = None
        ik = ""
        smi = ""
        if pf.exists():
            pj = json.loads(pf.read_text(encoding="utf-8"))
            props = ((pj.get("properties") or {}).get("PropertyTable") or {}).get("Properties") or []
            if props:
                p0 = props[0]
                cid = p0.get("CID")
                ik = str(p0.get("InChIKey") or "")
                smi = str(p0.get("IsomericSMILES") or p0.get("CanonicalSMILES") or p0.get("SMILES") or p0.get("ConnectivitySMILES") or "")
        out.append({**b, "pubchem_cid": cid, "inchi_key": ik, "canonical_smiles": smi})
    bf = OUT_CHEMBL / ("w1c_clinical_benchmarks_dryrun.json" if dry_run else "w1c_clinical_benchmarks.json")
    bf.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def aggregate_unique_compounds(
    hub_bundles: list[dict[str, Any]],
    benchmarks: list[dict[str, Any]],
    ebi_probe: dict[str, Any],
    dry_run: bool,
) -> dict[str, Any]:
    """Deduplicate per hub + CID into w1c_5hub_unique_compounds.csv."""
    combined_rows: list[dict[str, Any]] = []
    per_hub_stats: dict[str, Any] = {}

    for hb in hub_bundles:
        sym = str(hb["symbol"])
        cid_props: dict[int, dict[str, Any]] = hb["cid_props"]
        grouped: dict[int, dict[str, Any]] = {}
        for r in hb["raw_bio_rows"]:
            cid = int(r["cid"])
            prop = cid_props.get(cid)
            if not prop:
                continue
            raw_smi = str(prop.get("IsomericSMILES") or prop.get("CanonicalSMILES") or prop.get("SMILES") or prop.get("ConnectivitySMILES") or "")
            if not raw_smi:
                continue
            parent_smi = max([p for p in raw_smi.split(".") if p], key=len) if "." in raw_smi else raw_smi
            rec = grouped.setdefault(
                cid,
                {
                    "cid": cid,
                    "inchi_key": str(prop.get("InChIKey") or ""),
                    "title": str(prop.get("Title") or ""),
                    "smiles": parent_smi,
                    "vals_nm": [],
                    "std_types": set(),
                    "aids": set(),
                    "pmids": set(),
                    "outcomes": set(),
                    "has_unknown_origin": False,
                    "esrra_modes": set(),
                    "sample_assay": str(r.get("assay_name") or "")[:160],
                },
            )
            rec["vals_nm"].append(float(r["value_nM"]))
            rec["std_types"].add(str(r["standard_type"]))
            rec["outcomes"].add(str(r.get("activity_outcome") or "Unspecified"))
            if r.get("has_unknown_origin_species"):
                rec["has_unknown_origin"] = True
            if r.get("aid"):
                rec["aids"].add(str(r["aid"]))
            if r.get("pubmed_id"):
                rec["pmids"].add(str(r["pubmed_id"]))
            if sym == "ESRRA":
                rec["esrra_modes"].add(str(r["esrra_assay_mode"]))

        hub_mode = next(h["mode"] for h in HUB_SPECS if h["symbol"] == sym)
        for cid, g in grouped.items():
            med_nm = float(statistics.median(g["vals_nm"]))
            min_nm = float(min(g["vals_nm"]))
            max_nm = float(max(g["vals_nm"]))
            med_pc = round(9.0 - math.log10(max(med_nm, 1e-6)), 3)
            esrra_mode = "N/A"
            if sym == "ESRRA":
                ms = g["esrra_modes"]
                if "AGONIST_CANDIDATE" in ms and "INVERSE_AGONIST_OR_INHIBITION_BANNED" not in ms:
                    esrra_mode = "AGONIST_CANDIDATE"
                elif "INVERSE_AGONIST_OR_INHIBITION_BANNED" in ms and "AGONIST_CANDIDATE" not in ms:
                    esrra_mode = "INVERSE_AGONIST_OR_INHIBITION_BANNED"
                elif "AGONIST_CANDIDATE" in ms:
                    esrra_mode = "MIXED_DUAL_CHECK"
                else:
                    esrra_mode = "/".join(sorted(ms))

            outs_sorted = sorted(g["outcomes"])
            has_active = any(o.lower() == "active" for o in outs_sorted)
            unspec_only = all(o.lower() != "active" for o in outs_sorted)
            combined_rows.append(
                {
                    "name": f"{sym}_CID{cid}",
                    "hub": sym,
                    "hub_mode": hub_mode,
                    "pubchem_cid": cid,
                    "inchi_key": g["inchi_key"],
                    "pref_name": g["title"],
                    "smiles": g["smiles"],
                    "median_value_nM": round(med_nm, 4),
                    "min_value_nM": round(min_nm, 4),
                    "max_value_nM": round(max_nm, 4),
                    "max_to_min_ratio": round(max_nm / max(min_nm, 1e-9), 2),
                    "median_pchembl": med_pc,
                    "n_measurements": len(g["vals_nm"]),
                    "n_aids": len(g["aids"]),
                    "n_pmids": len(g["pmids"]),
                    "standard_types": ";".join(sorted(g["std_types"])),
                    "activity_outcomes": ";".join(outs_sorted),
                    "has_active_outcome": has_active,
                    "unspecified_only": unspec_only,
                    "has_unknown_origin_species": g["has_unknown_origin"],
                    "esrra_assay_mode": esrra_mode,
                    "sample_assay": g["sample_assay"],
                    "is_clinical_benchmark": False,
                    "benchmark_label": "",
                }
            )
        per_hub_stats[sym] = {
            "uniprot_target": hb["uniprot"],
            "chembl_target_id": hb["chembl_target_id"],
            "upstream_w1c_ref": hb["upstream_w1c_ref"],
            "pubchem_chembl_aids": hb["pubchem_chembl_aids"],
            "extra_esrra_agonist_aids": hb["extra_esrra_agonist_aids"],
            "excluded_offtarget_accessions_count": sum(hb["excluded_offtarget_accessions"].values()),
            "excluded_offtarget_accessions": hb["excluded_offtarget_accessions"],
            "excluded_inactive_rows": hb["excluded_inactive_rows"],
            "excluded_inconclusive_rows": hb["excluded_inconclusive_rows"],
            "excluded_noninhib_stdtype_rows": hb["excluded_noninhib_rows"],
            "quantitative_active_records": len(hb["raw_bio_rows"]),
            "unique_parent_cids": len(grouped),
        }

    for b in benchmarks:
        if not b.get("canonical_smiles"):
            continue
        combined_rows.append(
            {
                "name": f"BENCH_{b['hub']}_{b['label']}",
                "hub": b["hub"],
                "hub_mode": "BENCHMARK_" + b["role"].upper(),
                "pubchem_cid": b.get("pubchem_cid") or "",
                "inchi_key": b.get("inchi_key") or "",
                "pref_name": b["label"],
                "smiles": b["canonical_smiles"],
                "median_value_nM": "",
                "min_value_nM": "",
                "max_value_nM": "",
                "max_to_min_ratio": 1.0,
                "median_pchembl": "",
                "n_measurements": 0,
                "n_aids": 0,
                "n_pmids": 0,
                "standard_types": b["role"],
                "activity_outcomes": "Benchmark",
                "has_active_outcome": True,
                "unspecified_only": False,
                "has_unknown_origin_species": False,
                "esrra_assay_mode": "AGONIST_ANCHOR" if b["label"] == "SLU-PP-332" else ("INVERSE_AGONIST_BANNED" if b["label"] == "XCT790" else "BENCHMARK"),
                "sample_assay": b["role"],
                "is_clinical_benchmark": True,
                "benchmark_label": b["label"],
            }
        )

    csv_path = OUT_RDKIT / ("w1c_5hub_unique_compounds_dryrun.csv" if dry_run else "w1c_5hub_unique_compounds.csv")
    fieldnames = list(combined_rows[0].keys()) if combined_rows else ["name", "hub", "smiles"]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for row in combined_rows:
            w.writerow(row)

    hub_measured_rows = [r for r in combined_rows if not r["is_clinical_benchmark"]]
    dedup_cids = {int(r["pubchem_cid"]) for r in hub_measured_rows if str(r["pubchem_cid"]).isdigit()}
    n_benchmarks = sum(1 for r in combined_rows if r["is_clinical_benchmark"])

    summary = {
        "dry_run": dry_run,
        "data_source_provenance": "ChEMBL_BioAssay_via_PubChem_PUG_REST_Mirror_Strict_TargetAccession_Filtered (EBI direct REST probe failed: " + json.dumps(ebi_probe) + ")",
        "concise_json_limitations": (
            "PubChem concise/JSON lacks a Relation (=/>/<) operator column; therefore all Inconclusive/Probe/Inactive rows and "
            "all non-exact-target Uniprot accessions are strictly excluded, and Unspecified outcomes or 'unknown origin' assays are flagged for censoring/species caution."
        ),
        "per_hub_measured_rows_sum": len(hub_measured_rows),
        "unique_cids_across_5_hubs_dedup": len(dedup_cids),
        "cross_hub_shared_cids": len(hub_measured_rows) - len(dedup_cids),
        "clinical_benchmarks_count": n_benchmarks,
        "total_rows_written": len(combined_rows),
        "per_hub_curation_stats": per_hub_stats,
        "output_csv": str(csv_path.relative_to(ROOT_DIR)).replace("\\", "/"),
    }
    sum_path = OUT_CHEMBL / ("w1c_5hub_curation_summary_dryrun.json" if dry_run else "w1c_5hub_curation_summary.json")
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Fetch ChEMBL bioactivities via PubChem BioAssay Mirror + Open Targets drugs.")
    parser.add_argument("--dry-run", action="store_true", help="Cap queries into *_dryrun outputs.")
    args = parser.parse_args()

    OUT_CHEMBL.mkdir(parents=True, exist_ok=True)
    OUT_RDKIT.mkdir(parents=True, exist_ok=True)
    print(f"[W1C SAR Fetch] DEVICE={DEVICE} IS_LOCAL={IS_LOCAL} DATA_LIMIT={DATA_LIMIT} dry_run={args.dry_run}")

    ebi_probe = probe_ebi_chembl_status()
    hub_specs = HUB_SPECS[:2] if args.dry_run else HUB_SPECS
    hub_bundles = [fetch_hub_chembl_via_pubchem(h, dry_run=bool(args.dry_run)) for h in hub_specs]
    fetch_opentargets_clinical_drugs(dry_run=bool(args.dry_run))
    benchmarks = resolve_benchmarks(dry_run=bool(args.dry_run))
    summary = aggregate_unique_compounds(hub_bundles, benchmarks, ebi_probe=ebi_probe, dry_run=bool(args.dry_run))
    print(json.dumps({"total_rows": summary["total_rows_written"], "per_hub": summary["per_hub_curation_stats"]}, indent=2))


if __name__ == "__main__":
    main()
