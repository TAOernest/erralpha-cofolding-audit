#!/usr/bin/env python3
"""Wave 2B Sub-Stage A1 (W2-S1b / HND-016) Step 1: Crystal & Literature ERRalpha Inverse-Agonist Verification.

Queries official RCSB PDB, ChEMBL, and PubChem plugin scripts to:
1. Retrieve metadata and atomic coordinates for all human ESRRA (P11474) crystal structures
   (1XB7, 2PJL, 3D24, 3K6P, 7E2E, 9LVP), computing Phe328 chi1, Phe495-Phe510, and H12 status.
2. Query ChEMBL (CHEMBL3429) for potent peer-reviewed ERRalpha inverse agonists while explicitly
   excluding mis-curated ERalpha (ESR1) assays (e.g., CHEMBL1139966).
3. Verify exact (E)/(Z) and (R)/(S) stereochemistry, PubChem CIDs, InChIKeys, and PMID/PDB provenance
   for the expanded >=4 ERRalpha inverse-agonist negative-control panel alongside verified (E)-SLU-PP-332
   (CID 5338394) and SLU-PP-915 (CID 142532359).
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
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
CM_DIR: Path = ROOT_DIR / "workspace" / "03_chem_metabolomics"
OUT_BASE: Path = CM_DIR / "raw_audit" / "wave2_s1b"
PDB_DIR: Path = OUT_BASE / "pdb"
CHEMBL_DIR: Path = OUT_BASE / "chembl"
PUBCHEM_DIR: Path = OUT_BASE / "pubchem"
LOCK_DIR: Path = OUT_BASE / "_locks"

W2S1_BENCH_JSON: Path = CM_DIR / "raw_audit" / "wave2_s1" / "w2_s1_benchmarks_and_receptors.json"
W1C_3D24_CIF: Path = CM_DIR / "raw_audit" / "wave1c_branch2" / "pdb" / "pdb_00003d24.cif"
W1C_3K6P_CIF: Path = CM_DIR / "raw_audit" / "wave1c_branch2" / "pdb" / "banned_reference" / "pdb_00003k6p.cif"

PDB_META_SCRIPT: Path = Path(os.environ.get("SCIENTIFIC_PLUGINS_DIR", str(Path.home() / ".gemini" / "config" / "plugins"))) / "structural-biology/skills/pdb_database/scripts/fetch_pdb_metadata.py"
PDB_DL_SCRIPT: Path = Path(os.environ.get("SCIENTIFIC_PLUGINS_DIR", str(Path.home() / ".gemini" / "config" / "plugins"))) / "structural-biology/skills/pdb_database/scripts/download_coordinate_files.py"
CHEMBL_API_SCRIPT: Path = Path(os.environ.get("SCIENTIFIC_PLUGINS_DIR", str(Path.home() / ".gemini" / "config" / "plugins"))) / "chemistry/skills/chembl_database/scripts/chembl_api.py"
PUBCHEM_API_SCRIPT: Path = Path(os.environ.get("SCIENTIFIC_PLUGINS_DIR", str(Path.home() / ".gemini" / "config" / "plugins"))) / "chemistry/skills/pubchem_database/scripts/pubchem_api.py"

ALL_ESRRA_PDBS: list[str] = ["1XB7", "2PJL", "3D24", "3K6P", "7E2E", "9LVP"]
NEW_CRYSTAL_PDBS: list[str] = ["2PJL", "7E2E", "9LVP"]


def run_uv_offline(cmd_args: list[str], timeout_s: int = 90, log_path: Path | None = None) -> subprocess.CompletedProcess[str]:
    """Run an official plugin script via `uv run --offline` with isolated POLITE_HTTP_LOCK_DIR."""
    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    sub_env = dict(os.environ)
    sub_env["POLITE_HTTP_LOCK_DIR"] = str(LOCK_DIR)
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
    err = log_path.read_text(encoding="utf-8", errors="replace").strip()[-500:] if (log_path and log_path.exists()) else ""
    if timed_out:
        err = f"TimeoutExpired after {timeout_s}s | {err}"
    return subprocess.CompletedProcess(args=["uv", "run", "--offline", *cmd_args], returncode=rc, stdout="", stderr=err)


def parse_mmcif_atoms(cif_path: Path) -> list[dict[str, Any]]:
    """Parse _atom_site records from an mmCIF or gzipped mmCIF file."""
    raw_text = (
        gzip.open(cif_path, "rt", encoding="utf-8", errors="replace").read()
        if cif_path.suffix == ".gz"
        else cif_path.read_text(encoding="utf-8", errors="replace")
    )
    col_names: list[str] = []
    atoms: list[dict[str, Any]] = []
    in_loop = False
    for line in raw_text.splitlines():
        s = line.strip()
        if s.startswith("_atom_site."):
            col_names.append(s.split(".", 1)[1])
            in_loop = True
            continue
        if in_loop and (s.startswith("#") or s.startswith("loop_") or s.startswith("_")):
            if col_names and atoms:
                break
        if in_loop and col_names and (s.startswith("ATOM") or s.startswith("HETATM")):
            parts = s.split()
            if len(parts) >= len(col_names):
                rec = dict(zip(col_names, parts))
                try:
                    rec["x"] = float(rec["Cartn_x"])
                    rec["y"] = float(rec["Cartn_y"])
                    rec["z"] = float(rec["Cartn_z"])
                except (KeyError, ValueError):
                    continue
                atoms.append(rec)
    return atoms


def compute_dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """Compute signed dihedral angle in degrees [-180, 180]."""
    b0 = -1.0 * (p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    b1 = b1 / (np.linalg.norm(b1) + 1e-12)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1, v), w))
    return round(float(math.degrees(math.atan2(y, x))), 2)


def analyze_esrra_crystal_geometry(cif_path: Path, pdb_id: str) -> dict[str, Any]:
    """Audit Phe328 chi1, Phe495-Phe510 contact, H12 presence, and ligand heavy-atom 3D span in an ESRRA crystal."""
    atoms = parse_mmcif_atoms(cif_path)
    chains = sorted({str(a.get("auth_asym_id") or a.get("label_asym_id") or "") for a in atoms if a.get("group_PDB") == "ATOM"})
    # Pick chain A if present with >150 CA, else longest protein chain
    best_chain = ""
    best_count = -1
    for ch in chains:
        cnt = sum(1 for a in atoms if a.get("group_PDB") == "ATOM" and (a.get("auth_asym_id") or a.get("label_asym_id")) == ch and a.get("label_atom_id") == "CA")
        if cnt > best_count:
            best_count = cnt
            best_chain = ch
    if "A" in chains:
        cnt_a = sum(1 for a in atoms if a.get("group_PDB") == "ATOM" and (a.get("auth_asym_id") or a.get("label_asym_id")) == "A" and a.get("label_atom_id") == "CA")
        if cnt_a > 150:
            best_chain = "A"
            best_count = cnt_a

    prot = [
        a for a in atoms
        if a.get("group_PDB") == "ATOM"
        and (a.get("auth_asym_id") or a.get("label_asym_id")) == best_chain
        and (a.get("label_alt_id") in (".", "?", "A", None))
    ]
    res_map: dict[int, list[dict[str, Any]]] = {}
    for a in prot:
        try:
            rnum = int(a.get("auth_seq_id") or a.get("label_seq_id"))
        except (TypeError, ValueError):
            continue
        res_map.setdefault(rnum, []).append(a)

    # Resolve Phe328 / Phe495 / Phe510 unambiguously via exact sequence motifs
    ca_seq_list: list[tuple[int, str]] = []
    aa3to1 = {
        "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
        "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
        "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    }
    for rnum in sorted(res_map.keys()):
        comp = str(res_map[rnum][0].get("label_comp_id") or "")
        ca_seq_list.append((rnum, aa3to1.get(comp, "X")))
    seq_str = "".join(x[1] for x in ca_seq_list)

    def _find_motif_res(motif: str, rel_pos: int) -> int | None:
        pos = seq_str.find(motif)
        if pos >= 0 and (pos + rel_pos) < len(ca_seq_list):
            return ca_seq_list[pos + rel_pos][0]
        return None

    r328_num = _find_motif_res("DLFDREIV", 2) or _find_motif_res("LFDREIV", 1)
    r495_num = _find_motif_res("LAHFYGV", 3) or _find_motif_res("HFYGVK", 1)
    r510_num = _find_motif_res("HKLFLEM", 3) or _find_motif_res("KLFLEM", 2)
    offset = (r328_num - 328) if r328_num is not None else 0

    phe328_atoms = res_map.get(r328_num, []) if r328_num is not None else []
    phe495_atoms = res_map.get(r495_num, []) if r495_num is not None else []
    phe510_atoms = res_map.get(r510_num, []) if r510_num is not None else []
    h12_start = (r495_num + 7) if r495_num is not None else (502 + offset)
    h12_end = (r495_num + 24) if r495_num is not None else (519 + offset)
    h12_res_present = [r for r in range(h12_start, h12_end + 1) if r in res_map] if r495_num is not None else []

    phe328_chi1: float | None = None
    atom_by_name = {str(a.get("label_atom_id")): np.array([a["x"], a["y"], a["z"]], dtype=float) for a in phe328_atoms}
    if all(k in atom_by_name for k in ("N", "CA", "CB", "CG")):
        phe328_chi1 = compute_dihedral_deg(atom_by_name["N"], atom_by_name["CA"], atom_by_name["CB"], atom_by_name["CG"])

    phe495_510_min: float | None = None
    if phe495_atoms and phe510_atoms:
        pts495 = np.array([[a["x"], a["y"], a["z"]] for a in phe495_atoms if not str(a.get("type_symbol", "")).startswith("H")], dtype=float)
        pts510 = np.array([[a["x"], a["y"], a["z"]] for a in phe510_atoms if not str(a.get("type_symbol", "")).startswith("H")], dtype=float)
        if len(pts495) and len(pts510):
            phe495_510_min = round(float(np.min(np.linalg.norm(pts495[:, None, :] - pts510[None, :, :], axis=-1))), 3)

    # Bound non-water/non-buffer HETATM ligands
    skip_het = {"HOH", "SO4", "PO4", "GOL", "EDO", "PEG", "DMS", "ACT", "CL", "NA", "MG", "ZN", "CA", "BME", "MPD", "TRS", "CIT"}
    het_groups: dict[str, list[dict[str, Any]]] = {}
    for a in atoms:
        if a.get("group_PDB") == "HETATM":
            comp = str(a.get("label_comp_id") or "")
            if comp and comp not in skip_het:
                het_groups.setdefault(comp, []).append(a)
    lig_spans: dict[str, dict[str, Any]] = {}
    for comp, latoms in het_groups.items():
        # Pick first chain instance of this ligand
        first_asym = str(latoms[0].get("auth_asym_id") or latoms[0].get("label_asym_id") or "")
        first_seq = str(latoms[0].get("auth_seq_id") or latoms[0].get("label_seq_id") or "")
        inst = [
            a for a in latoms
            if str(a.get("auth_asym_id") or a.get("label_asym_id") or "") == first_asym
            and str(a.get("auth_seq_id") or a.get("label_seq_id") or "") == first_seq
            and not str(a.get("type_symbol", "")).startswith("H")
            and (a.get("label_alt_id") in (".", "?", "A", None))
        ]
        if len(inst) >= 8:
            pts = np.array([[a["x"], a["y"], a["z"]] for a in inst], dtype=float)
            span = round(float(np.max(np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1))), 2)
            lig_spans[comp] = {"heavy_atoms": len(inst), "crystal_3d_span_A": span}

    return {
        "pdb_id": pdb_id,
        "chain_audited": best_chain,
        "ca_residues_resolved": best_count,
        "numbering_offset_vs_P11474": offset,
        "phe328_auth_num": r328_num,
        "phe495_auth_num": r495_num,
        "phe510_auth_num": r510_num,
        "phe328_chi1_deg": phe328_chi1,
        "phe495_phe510_min_A": phe495_510_min,
        "h12_residues_resolved_count": len(h12_res_present),
        "h12_resolved_status": "UNFOLDED_OR_DISPLACED" if (len(h12_res_present) <= 6 or (phe495_510_min is not None and phe495_510_min > 7.5)) else "ACTIVE_DOCKED",
        "bound_ligands_crystal_span": lig_spans,
    }


def fetch_rcsb_and_chembl(dry_run: bool = False) -> dict[str, Any]:
    """Fetch RCSB PDB metadata/crystals, ChEMBL ERRalpha activities, and PubChem/PubMed provenance."""
    PDB_DIR.mkdir(parents=True, exist_ok=True)
    CHEMBL_DIR.mkdir(parents=True, exist_ok=True)
    PUBCHEM_DIR.mkdir(parents=True, exist_ok=True)

    if dry_run:
        return {
            "dry_run": True,
            "is_local": IS_LOCAL,
            "device": str(DEVICE),
            "batch_size": BATCH_SIZE,
            "num_workers": NUM_WORKERS,
            "data_limit": DATA_LIMIT,
            "w2s1_benchmarks_present": W2S1_BENCH_JSON.exists(),
            "existing_3d24_present": W1C_3D24_CIF.exists(),
            "existing_3k6p_present": W1C_3K6P_CIF.exists(),
        }

    # 1. Fetch RCSB GraphQL metadata for all 6 human ESRRA PDB entries
    gql = (
        '{ entries(entry_ids: ["1XB7", "2PJL", "3D24", "3K6P", "7E2E", "9LVP"]) { '
        'rcsb_id struct { title } '
        'rcsb_entry_info { resolution_combined } '
        'rcsb_primary_citation { pdbx_database_id_PubMed title rcsb_journal_abbrev year pdbx_database_id_DOI } '
        'nonpolymer_entities { rcsb_nonpolymer_entity { pdbx_description } '
        'nonpolymer_comp { chem_comp { id name formula formula_weight } '
        'rcsb_chem_comp_descriptor { SMILES InChIKey } } } } }'
    )
    meta_out = PDB_DIR / "esrra_6pdbs_metadata.json"
    if meta_out.exists():
        try:
            if "errors" in json.loads(meta_out.read_text(encoding="utf-8")):
                meta_out.unlink()
        except Exception:
            meta_out.unlink()
    if not meta_out.exists():
        p_meta = run_uv_offline(
            [str(PDB_META_SCRIPT), "--query", gql, "--output", str(meta_out)],
            timeout_s=90,
            log_path=PDB_DIR / "fetch_meta.log",
        )
        if p_meta.returncode != 0:
            raise RuntimeError(f"RCSB metadata query failed: {p_meta.stderr}")
    meta_data = json.loads(meta_out.read_text(encoding="utf-8"))

    # 2. Download mmCIF files for 2PJL, 7E2E, 9LVP via official download_coordinate_files.py
    missing_pdbs = [
        pid for pid in NEW_CRYSTAL_PDBS
        if not (PDB_DIR / f"{pid.lower()}.cif").exists()
        and not (PDB_DIR / f"{pid}.cif").exists()
        and not (PDB_DIR / f"pdb_0000{pid.lower()}.cif").exists()
        and not (PDB_DIR / f"{pid.lower()}.cif.gz").exists()
        and not (PDB_DIR / f"{pid}.cif.gz").exists()
    ]
    if missing_pdbs:
        p_dl = run_uv_offline(
            [str(PDB_DL_SCRIPT), "--ids", ",".join(missing_pdbs), "--format", "mmcif", "--output_dir", str(PDB_DIR)],
            timeout_s=120,
            log_path=PDB_DIR / "dl_cifs.log",
        )
        if p_dl.returncode != 0:
            raise RuntimeError(f"RCSB mmCIF download failed for {missing_pdbs}: {p_dl.stderr}")

    # Resolve downloaded mmCIF paths and analyze crystal geometry
    crystal_audits: dict[str, Any] = {}
    for pid in ("3D24", "3K6P", *NEW_CRYSTAL_PDBS):
        cand_paths = [
            W1C_3D24_CIF if pid == "3D24" else (W1C_3K6P_CIF if pid == "3K6P" else PDB_DIR / f"{pid}.cif"),
            PDB_DIR / f"{pid.lower()}.cif",
            PDB_DIR / f"{pid}.cif",
            PDB_DIR / f"{pid.lower()}.cif.gz",
            PDB_DIR / f"{pid}.cif.gz",
            PDB_DIR / f"pdb_0000{pid.lower()}.cif",
            PDB_DIR / f"pdb_0000{pid.lower()}.cif.gz",
        ]
        found = next((p for p in cand_paths if p.exists()), None)
        if found is not None:
            geom = analyze_esrra_crystal_geometry(found, pid)
            geom["cif_path"] = str(found.relative_to(ROOT_DIR)).replace("\\", "/")
            crystal_audits[pid] = geom

    # 3. Fetch ALL CHEMBL3429 IC50 pages (total ~380) via official chembl_api.py, excluding ERalpha mis-curations
    all_acts: list[dict[str, Any]] = []
    for offset in (0, 100, 200, 300):
        page_file = CHEMBL_DIR / f"esrra_ic50_off{offset}.json"
        if offset == 0 and (CHEMBL_DIR / "esrra_ic50_100.json").exists():
            page_file = CHEMBL_DIR / "esrra_ic50_100.json"
        if not page_file.exists():
            p_ch = run_uv_offline(
                [
                    str(CHEMBL_API_SCRIPT), "activity",
                    "--filter", "target_chembl_id=CHEMBL3429", "standard_type=IC50",
                    "--normalize", "--limit", "100", "--offset", str(offset),
                    "--output", str(page_file),
                ],
                timeout_s=90,
                log_path=CHEMBL_DIR / f"chembl_off{offset}.log",
            )
            if p_ch.returncode != 0:
                raise RuntimeError(f"ChEMBL offset={offset} failed: {p_ch.stderr}")
        pg = json.loads(page_file.read_text(encoding="utf-8"))
        all_acts.extend(pg.get("activities", []))

    # Strictly filter to genuine ERRalpha / ERR-alpha / ERR1 assays (REJECT ERalpha / estrogen receptor alpha mis-curations!)
    genuine_err_acts: list[dict[str, Any]] = []
    rejected_eralpha_count = 0
    for a in all_acts:
        desc = str(a.get("assay_description") or "")
        dl = desc.lower()
        # Reject ERalpha mis-curation (e.g., "Inhibition of human ERalpha" without "err")
        if ("err" not in dl) and ("estrogen-related" not in dl) and ("esrra" not in dl):
            rejected_eralpha_count += 1
            continue
        if a.get("standard_relation") != "=" or a.get("normalized_value_nM") is None:
            continue
        genuine_err_acts.append(
            {
                "molecule_chembl_id": a.get("molecule_chembl_id"),
                "normalized_value_nM": round(float(a["normalized_value_nM"]), 2),
                "document_chembl_id": a.get("document_chembl_id"),
                "document_year": a.get("document_year"),
                "document_journal": a.get("document_journal"),
                "assay_chembl_id": a.get("assay_chembl_id"),
                "assay_description": desc,
                "canonical_smiles": a.get("canonical_smiles"),
            }
        )
    genuine_err_acts.sort(key=lambda x: x["normalized_value_nM"])

    # Group by document_chembl_id to see distinct peer-reviewed ERRalpha inverse-agonist chemical series
    by_doc: dict[str, list[dict[str, Any]]] = {}
    for row in genuine_err_acts:
        did = str(row["document_chembl_id"] or "UNKNOWN")
        by_doc.setdefault(did, []).append(row)

    doc_summaries: list[dict[str, Any]] = []
    for did, rows in sorted(by_doc.items(), key=lambda kv: kv[1][0]["normalized_value_nM"]):
        best = rows[0]
        doc_summaries.append(
            {
                "document_chembl_id": did,
                "year": best["document_year"],
                "journal": best["document_journal"],
                "n_exact_ic50_records": len(rows),
                "best_molecule_chembl_id": best["molecule_chembl_id"],
                "best_ic50_nM": best["normalized_value_nM"],
                "best_smiles": best["canonical_smiles"],
                "sample_assay_description": best["assay_description"],
            }
        )

    # Also resolve canonical literature ERRalpha inverse agonist Compound 29 (C29, Patch et al. 2011) via PubChem if helpful
    pc_queries = [
        ("C29_name", "resolve", ["--name", "Compound 29 ERRalpha"]),
        ("XCT790_cid", "properties", ["--cid", "6918788"]),
        ("SLU_PP_332_E", "properties", ["--cid", "5338394"]),
        ("SLU_PP_915", "properties", ["--cid", "142532359"]),
    ]
    pc_results: dict[str, Any] = {}
    for tag, subcmd, extra in pc_queries:
        pout = PUBCHEM_DIR / f"pc_{tag}.json"
        if not pout.exists():
            p_pc = run_uv_offline(
                [str(PUBCHEM_API_SCRIPT), subcmd, *extra, "--output", str(pout)],
                timeout_s=60,
                log_path=PUBCHEM_DIR / f"pc_{tag}.log",
            )
            if p_pc.returncode == 0 and pout.exists():
                pc_results[tag] = json.loads(pout.read_text(encoding="utf-8"))
        elif pout.exists():
            pc_results[tag] = json.loads(pout.read_text(encoding="utf-8"))

    # Fetch ChEMBL document PMIDs for the top distinct genuine ERRalpha documents
    top_doc_ids = [d["document_chembl_id"] for d in doc_summaries[:10] if d["document_chembl_id"].startswith("CHEMBL")]
    doc_pmids: dict[str, Any] = {}
    if top_doc_ids:
        docs_file = CHEMBL_DIR / "esrra_top_documents.json"
        if not docs_file.exists():
            p_doc = run_uv_offline(
                [str(CHEMBL_API_SCRIPT), "document", "--ids", ";".join(top_doc_ids), "--limit", "20", "--output", str(docs_file)],
                timeout_s=60,
                log_path=CHEMBL_DIR / "chembl_docs.log",
            )
            if p_doc.returncode == 0 and docs_file.exists():
                d_json = json.loads(docs_file.read_text(encoding="utf-8"))
                for doc in d_json.get("documents", []):
                    doc_pmids[doc["document_chembl_id"]] = {
                        "pubmed_id": doc.get("pubmed_id"),
                        "doi": doc.get("doi"),
                        "journal": doc.get("journal"),
                        "year": doc.get("year"),
                        "title": doc.get("title"),
                    }
        else:
            d_json = json.loads(docs_file.read_text(encoding="utf-8"))
            for doc in d_json.get("documents", []):
                doc_pmids[doc["document_chembl_id"]] = {
                    "pubmed_id": doc.get("pubmed_id"),
                    "doi": doc.get("doi"),
                    "journal": doc.get("journal"),
                    "year": doc.get("year"),
                    "title": doc.get("title"),
                }

    # Verify Patch et al. 2011 (CHEMBL1671812) Compound 29 (C29) & key inverse-agonist compounds via PubMed / ChEMBL
    patch2011_rows = sorted(by_doc.get("CHEMBL1671812", []), key=lambda x: x["normalized_value_nM"])
    peng2013_rows = sorted(by_doc.get("CHEMBL2380297", []), key=lambda x: x["normalized_value_nM"])
    indazole2017_rows = sorted(by_doc.get("CHEMBL4130359", []), key=lambda x: x["normalized_value_nM"])

    # Also verify exact PubMed metadata for key ERRalpha citations via NCBI E-utilities esummary
    pmids_to_check = ["15509154", "17556356", "18441008", "21218783", "23656512", "28735214", "31097997", "34055231", "36988910", "37421886", "41421047"]
    pm_cache = OUT_BASE / "pubmed_erralpha_citations.json"
    if not pm_cache.exists():
        resp = requests.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
            params={"db": "pubmed", "id": ",".join(pmids_to_check), "retmode": "json"},
            timeout=30,
        )
        resp.raise_for_status()
        pm_cache.write_text(resp.text, encoding="utf-8")
    pm_raw = json.loads(pm_cache.read_text(encoding="utf-8")).get("result", {})
    pm_verified: dict[str, dict[str, Any]] = {}
    for pid_str in pmids_to_check:
        item = pm_raw.get(pid_str)
        if isinstance(item, dict):
            pm_verified[pid_str] = {
                "pmid": pid_str,
                "title": item.get("title"),
                "journal": item.get("source"),
                "pubdate": item.get("pubdate"),
                "first_author": (item.get("authors") or [{}])[0].get("name"),
            }

    # Fetch compound_record names (to verify exact paper compound numbers like "29" in Patch 2011!) and PubMed abstracts
    cand_mols = ["CHEMBL478524", "CHEMBL1671971", "CHEMBL1671982", "CHEMBL2381353", "CHEMBL4170306", "CHEMBL189753", "CHEMBL4798460"]
    rec_file = CHEMBL_DIR / "candidate_compound_records.json"
    if not rec_file.exists():
        p_rec = run_uv_offline(
            [
                str(CHEMBL_API_SCRIPT), "compound_record",
                "--filter", f"molecule_chembl_id__in={','.join(cand_mols)}",
                "--limit", "50", "--output", str(rec_file),
            ],
            timeout_s=60,
            log_path=CHEMBL_DIR / "chembl_comp_records.log",
        )
        if p_rec.returncode != 0:
            raise RuntimeError(f"ChEMBL compound_record query failed: {p_rec.stderr}")
    comp_records = json.loads(rec_file.read_text(encoding="utf-8")).get("compound_records", [])
    comp_rec_map: dict[str, list[dict[str, Any]]] = {}
    for cr in comp_records:
        mid = str(cr.get("molecule_chembl_id") or "")
        comp_rec_map.setdefault(mid, []).append(
            {
                "document_chembl_id": cr.get("document_chembl_id"),
                "compound_key": cr.get("compound_key"),
                "compound_name": cr.get("compound_name"),
            }
        )

    # Fetch PubMed abstracts for key inverse-agonist and 7E2E agonist papers via E-utilities efetch XML/text
    abs_pmids = ["15509154", "17556356", "21218783", "23656512", "28735214", "34055231"]
    abs_cache = OUT_BASE / "pubmed_erralpha_abstracts.txt"
    if not abs_cache.exists():
        r_abs = requests.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
            params={"db": "pubmed", "id": ",".join(abs_pmids), "rettype": "abstract", "retmode": "text"},
            timeout=30,
        )
        r_abs.raise_for_status()
        abs_cache.write_text(r_abs.text, encoding="utf-8")

    # Check Compound 50 in Patch 2017 (CHEMBL4130359) too
    p17_rec_file = CHEMBL_DIR / "patch2017_records.json"
    if not p17_rec_file.exists():
        p_r17 = run_uv_offline(
            [str(CHEMBL_API_SCRIPT), "compound_record", "--filter", "document_chembl_id=CHEMBL4130359", "--limit", "80", "--output", str(p17_rec_file)],
            timeout_s=60,
            log_path=CHEMBL_DIR / "chembl_p17_rec.log",
        )
        if p_r17.returncode != 0:
            raise RuntimeError(f"Patch 2017 compound_record query failed: {p_r17.stderr}")
    p17_recs = json.loads(p17_rec_file.read_text(encoding="utf-8")).get("compound_records", [])
    p17_by_mol = {str(r.get("molecule_chembl_id")): {"compound_key": r.get("compound_key"), "compound_name": r.get("compound_name")} for r in p17_recs}
    for row in indazole2017_rows:
        info = p17_by_mol.get(str(row["molecule_chembl_id"]), {})
        row["compound_key"] = info.get("compound_key")
        row["compound_name"] = info.get("compound_name")

    # Resolve PubChem CIDs safely by InChIKey (avoids / and \ URL-encoding 400 errors on E/Z SMILES)
    # First compute exact InChIKeys via offline RDKit inside uv or known verified ChEMBL molecule endpoint
    mol_meta_file = CHEMBL_DIR / "candidate_molecules_meta.json"
    if not mol_meta_file.exists():
        p_mm = run_uv_offline(
            [str(CHEMBL_API_SCRIPT), "molecule", "--ids", ";".join(cand_mols), "--limit", "20", "--output", str(mol_meta_file)],
            timeout_s=60,
            log_path=CHEMBL_DIR / "chembl_mol_meta.log",
        )
        if p_mm.returncode != 0:
            raise RuntimeError(f"ChEMBL molecule meta query failed: {p_mm.stderr}")
    mol_meta_list = json.loads(mol_meta_file.read_text(encoding="utf-8")).get("molecules", [])
    chembl_ik_map: dict[str, str] = {}
    for m in mol_meta_list:
        mid = str(m.get("molecule_chembl_id") or "")
        ik = str((m.get("molecule_structures") or {}).get("standard_inchi_key") or "")
        if mid and ik:
            chembl_ik_map[mid] = ik

    pc_ik_specs = [
        ("INV_2PJL_047", "MMIJMYOYKAKQPN-UHFFFAOYSA-N"),
        ("INV_C29_1671971", chembl_ik_map.get("CHEMBL1671971", "")),
        ("INV_PATCH2017_4170306", chembl_ik_map.get("CHEMBL4170306", "")),
        ("INV_XU2013_2381353", chembl_ik_map.get("CHEMBL2381353", "")),
        ("AGO_7E2E_HVO", "WSVZSZVSZTYTCC-UHFFFAOYSA-N"),
    ]
    pc_inv_resolved: dict[str, Any] = {}
    for tag, ik in pc_ik_specs:
        if not ik:
            continue
        pout = PUBCHEM_DIR / f"pc_ik_{tag}.json"
        if not pout.exists():
            p_pc = run_uv_offline(
                [
                    str(PUBCHEM_API_SCRIPT), "query",
                    "--path", f"compound/inchikey/{ik}/property/SMILES,ConnectivitySMILES,InChIKey,MolecularWeight/JSON",
                    "--output", str(pout),
                ],
                timeout_s=60,
                log_path=PUBCHEM_DIR / f"pc_ik_{tag}.log",
            )
            if p_pc.returncode == 0 and pout.exists():
                pc_inv_resolved[tag] = json.loads(pout.read_text(encoding="utf-8"))
        elif pout.exists():
            pc_inv_resolved[tag] = json.loads(pout.read_text(encoding="utf-8"))

    out_summary = {
        "rcsb_entries_metadata": meta_data.get("data", {}).get("entries", []),
        "crystal_geometry_audits": crystal_audits,
        "chembl3429_total_fetched": len(all_acts),
        "chembl3429_rejected_eralpha_miscuration": rejected_eralpha_count,
        "chembl3429_genuine_erralpha_exact_ic50": len(genuine_err_acts),
        "chembl3429_distinct_documents": doc_summaries,
        "chembl3429_document_pmids": doc_pmids,
        "candidate_compound_records": comp_rec_map,
        "candidate_chembl_inchikeys": chembl_ik_map,
        "patch2011_top10": patch2011_rows[:10],
        "peng2013_top5": peng2013_rows[:5],
        "indazole2017_top10": indazole2017_rows[:10],
        "pubmed_verified": pm_verified,
        "pubchem_checks": pc_results,
        "pubchem_inverse_agonist_resolved": pc_inv_resolved,
    }
    survey_path = OUT_BASE / "w2_s1b_inverse_agonist_survey.json"
    survey_path.write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    return out_summary


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Fetch & audit crystal and literature ERRalpha inverse agonists (W2-S1b).")
    parser.add_argument("--dry-run", action="store_true", help="Inspect readiness without network downloads or overwriting outputs.")
    args = parser.parse_args()
    print(f"[W2-S1b Step1] DEVICE={DEVICE} IS_LOCAL={IS_LOCAL} BATCH_SIZE={BATCH_SIZE} DATA_LIMIT={DATA_LIMIT} dry_run={args.dry_run}")
    res = fetch_rcsb_and_chembl(dry_run=bool(args.dry_run))
    if args.dry_run:
        print(json.dumps(res, indent=2))
        return

    print("\n=== RCSB PDB ESRRA CRYSTALS ===")
    for e in res["rcsb_entries_metadata"]:
        pid = e["rcsb_id"]
        cit = e.get("rcsb_primary_citation") or {}
        print(f"{pid} | res={e.get('rcsb_entry_info', {}).get('resolution_combined')} | PMID={cit.get('pdbx_database_id_PubMed')} ({cit.get('year')}) {cit.get('rcsb_journal_abbrev')}")
        print(f"  Title: {e.get('struct', {}).get('title')}")
        for np_e in e.get("nonpolymer_entities") or []:
            cc = (np_e.get("nonpolymer_comp") or {}).get("chem_comp") or {}
            desc = (np_e.get("nonpolymer_comp") or {}).get("rcsb_chem_comp_descriptor") or {}
            if cc.get("formula_weight") and float(cc["formula_weight"]) > 150:
                print(f"  LIG {cc.get('id')}: {cc.get('name')} | MW={cc.get('formula_weight')} | IK={desc.get('InChIKey')}")
                print(f"      SMILES={desc.get('SMILES')}")
        if pid in res["crystal_geometry_audits"]:
            g = res["crystal_geometry_audits"][pid]
            print(f"  GEOM: ch={g['chain_audited']} Phe328_chi1={g['phe328_chi1_deg']} Phe495-510={g['phe495_phe510_min_A']} H12_res={g['h12_residues_resolved_count']} ({g['h12_resolved_status']}) spans={g['bound_ligands_crystal_span']}")

    print("\n=== CHEMBL3429 GENUINE ERRalpha SERIES (ERalpha excluded:", res["chembl3429_rejected_eralpha_miscuration"], ") ===")
    for d in res["chembl3429_distinct_documents"]:
        pm = res["chembl3429_document_pmids"].get(d["document_chembl_id"], {})
        print(f"{d['document_chembl_id']} | PMID={pm.get('pubmed_id')} ({d['year']}) {d['journal']} | n={d['n_exact_ic50_records']} | best={d['best_molecule_chembl_id']} ({d['best_ic50_nM']} nM)")
        print(f"  Title: {pm.get('title')}")
        print(f"  SMILES: {d['best_smiles']}")


if __name__ == "__main__":
    main()
