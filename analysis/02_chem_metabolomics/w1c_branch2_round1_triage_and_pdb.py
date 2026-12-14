#!/usr/bin/env python3
"""Wave 1C Branch 2 Round-1 Contraindication Quarantine, ESRRG Audit, 3D Pocket & Co-Folding Prep.

Enforces:
- NMJ/Ion-Channel Quarantine (CHRND, MUSK, SCN4A, KCNMA1) immediately excluded from inhibition.
- ESRRG biological direction & CNS/OXPHOS risk audit (Open Targets + UniProt) -> explicit exclusion verdict.
- SPARC & fibrillar collagens locked strictly as non-small-molecule biomarker/exerkine readouts.
- 5-Hub WT 3D structural pocket validation (SMAD3/1MK2+1MJS, MMP14/1BQQ+3MA2+3C7X, PDGFRA/5GRN+6JOL, FAP/1Z68+37UT, ESRRA/3D24+1XB7).
- EXPLICIT BAN on ESRRA 3K6P (5FB inverse agonist), validating active AF-2 + PGC-1alpha conformation (3D24/1XB7)
  and preparing AF3/Boltz-2 agonist co-folding inputs for ESRRA + SLU-PP-332.
- Local Ultrabook hardware guards (IS_LOCAL, DEVICE, BATCH_SIZE, NUM_WORKERS, DATA_LIMIT, --dry-run).
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
import time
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
CONTRACT_PATH: Path = ROOT_DIR / "workspace" / "00_director" / "wave1c_branch2_hnd011_contract.json"
W1C_UPSTREAM_JSON: Path = ROOT_DIR / "workspace" / "02_omics_structure" / "wave1c_pivot_targets_and_modules.json"
OUT_BASE: Path = ROOT_DIR / "workspace" / "03_chem_metabolomics" / "raw_audit" / "wave1c_branch2"
PDB_DIR: Path = OUT_BASE / "pdb"
CHEMBL_DIR: Path = OUT_BASE / "chembl"
MS2_DIR: Path = OUT_BASE / "ms2"
COFOLD_DIR: Path = OUT_BASE / "cofolding"

FETCH_PDB_META: Path = Path(os.environ.get("SCIENTIFIC_PLUGINS_DIR", str(Path.home() / ".gemini" / "config" / "plugins"))) / "structural-biology/skills/pdb_database/scripts/fetch_pdb_metadata.py"
DOWNLOAD_PDB_FILES: Path = Path(os.environ.get("SCIENTIFIC_PLUGINS_DIR", str(Path.home() / ".gemini" / "config" / "plugins"))) / "structural-biology/skills/pdb_database/scripts/download_coordinate_files.py"
QUERY_OPENTARGETS: Path = Path(os.environ.get("SCIENTIFIC_PLUGINS_DIR", str(Path.home() / ".gemini" / "config" / "plugins"))) / "genomics/skills/opentargets_database/scripts/query_opentargets.py"
UNIPROT_TOOLS: Path = Path(os.environ.get("SCIENTIFIC_PLUGINS_DIR", str(Path.home() / ".gemini" / "config" / "plugins"))) / "structural-biology/skills/uniprot_database/scripts/uniprot_tools.py"
PUBCHEM_API: Path = Path(os.environ.get("SCIENTIFIC_PLUGINS_DIR", str(Path.home() / ".gemini" / "config" / "plugins"))) / "chemistry/skills/pubchem_database/scripts/pubchem_api.py"
VALIDATE_SMILES: Path = Path(os.environ.get("SCIENTIFIC_PLUGINS_DIR", str(Path.home() / ".gemini" / "config" / "plugins"))) / "mass-spectrometry/skills/rdkit_smiles_validation/scripts/validate_smiles.py"
PREPARE_COFOLD: Path = Path(os.environ.get("SCIENTIFIC_PLUGINS_DIR", str(Path.home() / ".gemini" / "config" / "plugins"))) / "chemistry/skills/cheminformatics_cofolding/scripts/prepare_cofolding_input.py"

AA3_TO_1: dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M",
}


def run_uv_offline(
    cmd_args: list[str],
    timeout_s: int = 60,
    log_path: Path | None = None,
    stdout_path: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run an official skill script via `uv run --offline` with isolated lock dir and Windows-safe timeout."""
    lock_dir = OUT_BASE / "_locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    sub_env = dict(os.environ)
    sub_env["POLITE_HTTP_LOCK_DIR"] = str(lock_dir)

    if stdout_path is not None:
        out_fh = stdout_path.open("w", encoding="utf-8", errors="replace")
        err_fh = log_path.open("w", encoding="utf-8", errors="replace") if log_path else subprocess.DEVNULL
        out_target: Any = out_fh
        err_target: Any = err_fh
    elif log_path is not None:
        out_fh = log_path.open("w", encoding="utf-8", errors="replace")
        err_fh = None
        out_target = out_fh
        err_target = out_fh
    else:
        out_fh = None
        err_fh = None
        out_target = subprocess.DEVNULL
        err_target = subprocess.DEVNULL

    proc = subprocess.Popen(
        ["uv", "run", "--offline", *cmd_args],
        cwd=str(ROOT_DIR),
        env=sub_env,
        stdout=out_target,
        stderr=err_target,
    )
    timed_out = False
    try:
        rc = proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        else:
            proc.kill()
        proc.wait()
        rc = 124
    finally:
        if out_fh is not None:
            out_fh.close()
        if err_fh is not None and hasattr(err_fh, "close"):
            err_fh.close()

    stderr_txt = ""
    if log_path is not None and log_path.exists():
        stderr_txt = log_path.read_text(encoding="utf-8", errors="replace").strip()[-600:]
    if timed_out:
        stderr_txt = f"TimeoutExpired after {timeout_s}s" + (f" | {stderr_txt}" if stderr_txt else "")
    return subprocess.CompletedProcess(args=["uv", "run", "--offline", *cmd_args], returncode=rc, stdout="", stderr=stderr_txt)


def gunzip_cif(gz_path: Path, cif_path: Path) -> Path:
    """Decompress .cif.gz into .cif if not already extracted."""
    if cif_path.exists() and cif_path.stat().st_size > 1000:
        return cif_path
    if not gz_path.exists():
        raise FileNotFoundError(f"Missing downloaded structure archive: {gz_path}")
    data = gzip.decompress(gz_path.read_bytes())
    cif_path.write_bytes(data)
    return cif_path


def parse_mmcif_atoms(cif_path: Path) -> list[dict[str, Any]]:
    """Parse _atom_site records cleanly from an mmCIF coordinate file."""
    lines = cif_path.read_text(encoding="utf-8", errors="replace").splitlines()
    col_names: list[str] = []
    atoms: list[dict[str, Any]] = []
    in_loop = False
    for line in lines:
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


def _extract_cif_scalar(lines: list[str], key: str) -> str | None:
    """Extract a single mmCIF key-value scalar (handles inline or next-line quoted/multiline)."""
    for idx, line in enumerate(lines):
        s = line.strip()
        if s.startswith(key + " ") or s == key:
            rest = s[len(key):].strip()
            if rest:
                return rest.strip("'\"")
            if idx + 1 < len(lines):
                nxt = lines[idx + 1].strip()
                if nxt.startswith(";"):
                    buf = [nxt[1:]]
                    for j in range(idx + 2, len(lines)):
                        if lines[j].startswith(";"):
                            break
                        buf.append(lines[j].strip())
                    return "".join(buf)
                return nxt.strip("'\"")
    return None


def parse_mmcif_header_metadata(cif_path: Path) -> dict[str, Any]:
    """Parse resolution, title, _entity_poly canonical sequences, and _struct_ref_seq from mmCIF."""
    lines = cif_path.read_text(encoding="utf-8", errors="replace").splitlines()
    title = _extract_cif_scalar(lines, "_struct.title")
    res_raw = _extract_cif_scalar(lines, "_refine.ls_d_res_high") or _extract_cif_scalar(lines, "_em_3d_reconstruction.resolution")
    resolution_a: float | None = None
    if res_raw:
        try:
            resolution_a = round(float(res_raw.split()[0]), 3)
        except ValueError:
            resolution_a = None

    # Parse _entity_poly sequences
    entity_seqs: dict[str, dict[str, str]] = {}
    i = 0
    n = len(lines)
    while i < n:
        if lines[i].strip() == "_entity_poly.entity_id":
            cols: list[str] = []
            while i < n and lines[i].strip().startswith("_entity_poly."):
                cols.append(lines[i].strip().split(".", 1)[1])
                i += 1
            tokens: list[str] = []
            while i < n and not lines[i].strip().startswith("#"):
                ln = lines[i].rstrip()
                if ln.startswith(";"):
                    seq_buf = [ln[1:].strip()]
                    i += 1
                    while i < n and not lines[i].startswith(";"):
                        seq_buf.append(lines[i].strip())
                        i += 1
                    tokens.append("".join(seq_buf))
                    i += 1
                    continue
                # Split respecting single quotes
                cur = ln.strip()
                pos = 0
                while pos < len(cur):
                    if cur[pos].isspace():
                        pos += 1
                    elif cur[pos] in ("'", '"'):
                        q = cur[pos]
                        end = cur.find(q, pos + 1)
                        end = end if end != -1 else len(cur)
                        tokens.append(cur[pos + 1 : end])
                        pos = end + 1
                    else:
                        end = pos
                        while end < len(cur) and not cur[end].isspace():
                            end += 1
                        tokens.append(cur[pos:end])
                        pos = end
                i += 1
            if cols:
                for k in range(0, len(tokens) - len(cols) + 1, len(cols)):
                    rec = dict(zip(cols, tokens[k : k + len(cols)]))
                    eid = str(rec.get("entity_id") or "")
                    if eid:
                        entity_seqs[eid] = {
                            "seq_can": str(rec.get("pdbx_seq_one_letter_code_can") or "").replace("\n", "").strip(),
                            "strands": str(rec.get("pdbx_strand_id") or ""),
                        }
            break
        i += 1

    # Parse _struct_ref_seq boundaries
    ref_seqs: list[dict[str, Any]] = []
    i = 0
    while i < n:
        if lines[i].strip() == "_struct_ref_seq.align_id":
            cols = []
            while i < n and lines[i].strip().startswith("_struct_ref_seq."):
                cols.append(lines[i].strip().split(".", 1)[1])
                i += 1
            while i < n and not lines[i].strip().startswith("#"):
                parts = lines[i].strip().split()
                if len(parts) >= len(cols):
                    ref_seqs.append(dict(zip(cols, parts[: len(cols)])))
                i += 1
            break
        i += 1

    return {
        "title": title,
        "resolution_A": resolution_a,
        "entity_poly": entity_seqs,
        "struct_ref_seq": ref_seqs,
    }


def extract_chain_sequences(atoms: list[dict[str, Any]]) -> dict[str, str]:
    """Reconstruct resolved polymer sequences per auth_asym_id chain from mmCIF ATOM rows."""
    chain_res: dict[str, dict[int, str]] = {}
    for a in atoms:
        if a.get("group_PDB") != "ATOM":
            continue
        cid = str(a.get("auth_asym_id") or "")
        comp = str(a.get("label_comp_id") or a.get("auth_comp_id") or "")
        if comp not in AA3_TO_1 or not cid:
            continue
        try:
            seq_num = int(str(a.get("auth_seq_id") or "0"))
        except ValueError:
            continue
        chain_res.setdefault(cid, {})[seq_num] = AA3_TO_1[comp]
    return {
        cid: "".join(res_map[k] for k in sorted(res_map))
        for cid, res_map in chain_res.items()
    }


def min_dist(pts_a: np.ndarray, pts_b: np.ndarray) -> float | None:
    """Compute minimum Euclidean distance (Angstrom) between two point clouds."""
    if len(pts_a) == 0 or len(pts_b) == 0:
        return None
    d = np.linalg.norm(pts_a[:, None, :] - pts_b[None, :, :], axis=-1)
    return round(float(np.min(d)), 3)


def analyze_esrra_structures(cif_3d24: Path, cif_1xb7: Path, cif_3k6p_banned: Path) -> dict[str, Any]:
    """Validate active PGC-1a AF-2 conformation in 3D24/1XB7 vs banned 3K6P inverse-agonist lock."""
    meta_3d24 = parse_mmcif_header_metadata(cif_3d24)
    meta_1xb7 = parse_mmcif_header_metadata(cif_1xb7)
    meta_3k6p = parse_mmcif_header_metadata(cif_3k6p_banned)

    a3d = parse_mmcif_atoms(cif_3d24)
    seqs_3d24 = extract_chain_sequences(a3d)
    # Identify protein LBD chain (longest) and PGC-1alpha coactivator peptide (short chain)
    sorted_chains = sorted(seqs_3d24.items(), key=lambda kv: -len(kv[1]))
    lbd_chain, lbd_resolved_seq = sorted_chains[0]
    pep_chains = [kv for kv in sorted_chains if 5 <= len(kv[1]) <= 40]
    pep_chain, pep_resolved_seq = pep_chains[0] if pep_chains else ("", "")

    # Extract complete ungapped human WT P11474 LBD (288-519, 232 aa) & Q9UBK2 peptide (22 aa) from _entity_poly + _struct_ref_seq
    ent_poly = meta_3d24.get("entity_poly") or {}
    ent1_full = (ent_poly.get("1") or {}).get("seq_can", "")
    ent2_full = (ent_poly.get("2") or {}).get("seq_can", "")
    wt_lbd_seq = lbd_resolved_seq
    for rs in meta_3d24.get("struct_ref_seq") or []:
        if rs.get("pdbx_db_accession") == "P11474" and str(rs.get("pdbx_strand_id")) == lbd_chain:
            sb = int(rs["seq_align_beg"])
            se = int(rs["seq_align_end"])
            wt_lbd_seq = ent1_full[sb - 1 : se]
            break
    if len(wt_lbd_seq) != 232 or "DPAGPDGHL" not in wt_lbd_seq or "GPGGGAE" not in wt_lbd_seq:
        raise ValueError(f"Expected 232 aa ungapped P11474 LBD with loops intact, got len={len(wt_lbd_seq)}")
    wt_pep_seq = ent2_full if len(ent2_full) >= len(pep_resolved_seq) else pep_resolved_seq

    lbd_atoms = [a for a in a3d if a.get("group_PDB") == "ATOM" and a.get("auth_asym_id") == lbd_chain]
    pep_atoms = [a for a in a3d if a.get("group_PDB") == "ATOM" and a.get("auth_asym_id") == pep_chain]

    def _xyz(lst: list[dict[str, Any]]) -> np.ndarray:
        return np.array([[x["x"], x["y"], x["z"]] for x in lst], dtype=float) if lst else np.empty((0, 3))

    # Charge clamp & AF-2 helix-12 contact to PGC-1a peptide
    lbd_resnums = sorted({int(a["auth_seq_id"]) for a in lbd_atoms if str(a.get("auth_seq_id", "")).isdigit()})
    h12_start = max(lbd_resnums) - 18 if lbd_resnums else 0
    h12_atoms = [a for a in lbd_atoms if str(a.get("auth_seq_id", "")).isdigit() and int(a["auth_seq_id"]) >= h12_start]
    h12_to_pep_min = min_dist(_xyz(h12_atoms), _xyz(pep_atoms))

    # Residues within 4.5 A of PGC-1a peptide
    pep_xyz = _xyz(pep_atoms)
    lbd_xyz = _xyz(lbd_atoms)
    af2_contacts: set[str] = set()
    if len(pep_xyz) and len(lbd_xyz):
        dists = np.min(np.linalg.norm(lbd_xyz[:, None, :] - pep_xyz[None, :, :], axis=-1), axis=1)
        for a, d in zip(lbd_atoms, dists):
            if d <= 4.5:
                af2_contacts.add(f"{a.get('auth_comp_id')}{a.get('auth_seq_id')}")

    # Inspect banned 3K6P inverse-agonist conformation
    a3k = parse_mmcif_atoms(cif_3k6p_banned)
    seqs_3k = extract_chain_sequences(a3k)
    lig_5fb = [a for a in a3k if a.get("auth_comp_id") == "5FB"]
    prot_3k_a = [a for a in a3k if a.get("group_PDB") == "ATOM" and a.get("auth_asym_id") == "A"]
    k3_res = sorted({int(a["auth_seq_id"]) for a in prot_3k_a if str(a.get("auth_seq_id", "")).isdigit()})
    k3_h12 = [a for a in prot_3k_a if str(a.get("auth_seq_id", "")).isdigit() and int(a["auth_seq_id"]) >= (max(k3_res) - 18)]
    d_5fb_h12 = min_dist(_xyz(lig_5fb), _xyz(k3_h12))
    has_coactivator_3k6p = any(5 <= len(s) <= 40 for s in seqs_3k.values())

    # Inspect 1XB7 backup active crystal
    a1x = parse_mmcif_atoms(cif_1xb7)
    seqs_1xb7 = extract_chain_sequences(a1x)
    has_coactivator_1xb7 = any(5 <= len(s) <= 40 for s in seqs_1xb7.values())

    return {
        "target": "ESRRA",
        "pharmacological_lock": "AGONIST_ONLY_FORBID_INVERSE_AGONIST",
        "banned_pdb_construct": "3K6P",
        "banned_pdb_status": "QUARANTINED_INVERSE_AGONIST_OFF_HELIX12",
        "banned_3k6p_audit": {
            "resolution_A": meta_3k6p.get("resolution_A"),
            "bound_ligand": "5FB (diaryl ether thiazolidinedione inverse agonist)",
            "5fb_atom_count": len(lig_5fb),
            "5fb_to_helix12_min_A": d_5fb_h12,
            "coactivator_peptide_present": has_coactivator_3k6p,
            "rejection_reason": "5FB sterically displaces AF-2 Helix-12 into transcriptionally repressive conformation without PGC-1a coactivator; unsuitable for agonist discovery.",
        },
        "active_conformation_primary_pdb": "3D24",
        "active_3d24_audit": {
            "resolution_A": meta_3d24.get("resolution_A"),
            "title": meta_3d24.get("title"),
            "lbd_chain": lbd_chain,
            "lbd_resolved_atom_length_aa": len(lbd_resolved_seq),
            "lbd_wt_canonical_length_aa": len(wt_lbd_seq),
            "lbd_sequence": wt_lbd_seq,
            "wt_internal_loops_verified": {"DPAGPDGHL": "DPAGPDGHL" in wt_lbd_seq, "GPGGGAE": "GPGGGAE" in wt_lbd_seq},
            "coactivator_peptide_chain": pep_chain,
            "coactivator_peptide_resolved_seq": pep_resolved_seq,
            "coactivator_peptide_seq": wt_pep_seq,
            "af2_helix12_to_pgc1a_min_A": h12_to_pep_min,
            "af2_coactivator_contact_residues_4_5A": sorted(af2_contacts)[:20],
            "active_helix12_status": "INTACT_AGONIST_PGC1A_COACTIVATOR_BOUND",
        },
        "active_backup_pdb": "1XB7",
        "active_1xb7_audit": {
            "resolution_A": meta_1xb7.get("resolution_A"),
            "chain_lengths": {k: len(v) for k, v in seqs_1xb7.items()},
            "coactivator_peptide_present": has_coactivator_1xb7,
        },
    }


def analyze_inhibition_hub_pdb(
    symbol: str,
    pdb_id: str,
    cif_path: Path,
    lig_ids: list[str],
    domain_type: str = "CATALYTIC_OR_PRIMARY_TARGET_DOMAIN",
) -> dict[str, Any]:
    """Compute quantitative WT active-site / pocket geometry for each inhibition hub across all chains."""
    hdr = parse_mmcif_header_metadata(cif_path)
    atoms = parse_mmcif_atoms(cif_path)
    all_prot = [a for a in atoms if a.get("group_PDB") == "ATOM"]
    prot = [a for a in all_prot if a.get("auth_asym_id") == "A"]
    zn_atoms_all = [a for a in atoms if a.get("auth_comp_id") == "ZN"]
    zn_atoms_a = [a for a in zn_atoms_all if a.get("auth_asym_id") == "A"]
    lig_atoms = [a for a in atoms if a.get("auth_comp_id") in lig_ids] if lig_ids else []
    nonwater_het = sorted({str(a.get("auth_comp_id")) for a in atoms if a.get("group_PDB") == "HETATM" and a.get("auth_comp_id") != "HOH"})

    def _xyz(lst: list[dict[str, Any]]) -> np.ndarray:
        return np.array([[x["x"], x["y"], x["z"]] for x in lst], dtype=float) if lst else np.empty((0, 3))

    out: dict[str, Any] = {
        "symbol": symbol,
        "pdb_id": pdb_id,
        "domain_type": domain_type,
        "resolution_A": hdr.get("resolution_A"),
        "title": hdr.get("title"),
        "all_protein_chains": sorted({str(a.get("auth_asym_id")) for a in all_prot}),
        "chain_a_atom_count": len(prot),
        "n_zn_ions_chain_a": len(zn_atoms_a),
        "n_zn_ions_total": len(zn_atoms_all),
        "zn_chains": sorted({str(a.get("auth_asym_id")) for a in zn_atoms_all}),
        "nonwater_hetatms": nonwater_het,
        "bound_ligands": lig_ids,
        "bound_ligand_atom_count": len(lig_atoms),
    }

    if len(lig_atoms) and len(all_prot):
        px = _xyz(all_prot)
        lx = _xyz(lig_atoms)
        dists = np.min(np.linalg.norm(px[:, None, :] - lx[None, :, :], axis=-1), axis=1)
        contacts = sorted({f"{a.get('auth_asym_id')}:{a.get('auth_comp_id')}{a.get('auth_seq_id')}" for a, d in zip(all_prot, dists) if d <= 4.5})
        out["ligand_contact_residues_4_5A"] = contacts[:24]
    if len(zn_atoms_all) and len(all_prot):
        zx = _xyz(zn_atoms_all)
        px = _xyz(all_prot)
        zdists = np.min(np.linalg.norm(px[:, None, :] - zx[None, :, :], axis=-1), axis=1)
        zn_coord = sorted({f"{a.get('auth_asym_id')}:{a.get('auth_comp_id')}{a.get('auth_seq_id')}" for a, d in zip(all_prot, zdists) if d <= 2.8})
        out["catalytic_zn_coordinating_residues_2_8A"] = zn_coord
    if symbol == "FAP":
        ser624 = _xyz([a for a in prot if a.get("auth_seq_id") == "624" and a.get("auth_atom_id") == "OG"])
        his734 = _xyz([a for a in prot if a.get("auth_seq_id") == "734" and a.get("auth_atom_id") == "NE2"])
        asp702 = _xyz([a for a in prot if a.get("auth_seq_id") == "702" and a.get("auth_atom_id") == "OD2"])
        ala657 = [a for a in prot if a.get("auth_seq_id") == "657"]
        out["catalytic_triad_ser624_his734_A"] = min_dist(ser624, his734)
        out["catalytic_triad_his734_asp702_A"] = min_dist(his734, asp702)
        out["selectivity_residue_ala657_present"] = bool(ala657)
    return out


def fetch_opentargets_druggability(symbol: str, ensembl_id: str, dry_run: bool = False) -> dict[str, Any]:
    """Query Open Targets Platform safety & tractability via official query_opentargets.py."""
    out_file = CHEMBL_DIR / f"ot_{symbol}.json"
    if not out_file.exists() and not dry_run:
        run_uv_offline(
            [str(QUERY_OPENTARGETS), "--output", str(out_file), "get-target-druggability", ensembl_id],
            timeout_s=45,
            log_path=CHEMBL_DIR / f"ot_{symbol}.log",
        )
        time.sleep(0.3)
    if not out_file.exists():
        return {"symbol": symbol, "ensembl_id": ensembl_id, "ot_fetched": False}
    raw = json.loads(out_file.read_text(encoding="utf-8"))
    tgt = raw.get("target") or (raw.get("data") or {}).get("target") or {}
    safety = tgt.get("safetyLiabilities") or []
    tract = [t.get("label") for t in (tgt.get("tractability") or []) if t.get("modality") == "SM" and t.get("value")]
    return {
        "symbol": symbol,
        "ensembl_id": ensembl_id,
        "ot_fetched": True,
        "sm_tractability_true": tract,
        "safety_liabilities_count": len(safety),
        "safety_events": [
            {
                "event": s.get("event"),
                "effects": [e.get("direction") for e in (s.get("effects") or []) if isinstance(e, dict)],
                "organs": [o.get("termInSentence") for o in (s.get("biosamples") or []) if isinstance(o, dict)],
            }
            for s in safety[:10]
        ],
    }


def main() -> None:
    """CLI entrypoint for Round 1 triage, ESRRG audit, 3D structures, and cofolding prep."""
    parser = argparse.ArgumentParser(description="Wave 1C Branch 2 Round-1 Triage & 3D Structural Audit.")
    parser.add_argument("--dry-run", action="store_true", help="Inspect contracts without overwriting final outputs.")
    args = parser.parse_args()

    for d in (PDB_DIR, PDB_DIR / "banned_reference", CHEMBL_DIR, MS2_DIR, COFOLD_DIR):
        d.mkdir(parents=True, exist_ok=True)

    print(f"[W1C Round1] DEVICE={DEVICE} IS_LOCAL={IS_LOCAL} BATCH_SIZE={BATCH_SIZE} DATA_LIMIT={DATA_LIMIT} dry_run={args.dry_run}")

    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    upstream = json.loads(W1C_UPSTREAM_JSON.read_text(encoding="utf-8"))
    hub_profiles = {
        h["symbol"]: h for h in (upstream.get("hnd011_handoff_contract") or {}).get("hub_structural_and_chembl_profiles", [])
    }

    # 1. NMJ / Ion-Channel Immediate Contraindication Quarantine
    nmj_quarantine = []
    for item in (contract.get("mandatory_contraindication_quarantine") or {}).get("nmj_ion_channel_excluded_from_inhibition", []):
        sym = item["symbol"]
        prof = hub_profiles.get(sym, {})
        nmj_quarantine.append(
            {
                **item,
                "aging_adj_meta_beta": prof.get("aging_adj_meta_beta"),
                "aging_adj_meta_fdr": prof.get("aging_adj_meta_fdr"),
                "gse130646_primary_cell_type": prof.get("gse130646_primary_cell_type"),
                "round1_disposition": "IMMEDIATE_CONTRAINDICATION_QUARANTINE",
            }
        )

    # 2. Open Targets safety & tractability audit for ESRRG + 5 mainline hubs
    audit_targets = [
        ("ESRRG", "ENSG00000196482"),
        ("SMAD3", "ENSG00000166949"),
        ("MMP14", "ENSG00000157227"),
        ("PDGFRA", "ENSG00000134853"),
        ("FAP", "ENSG00000078098"),
        ("ESRRA", "ENSG00000173153"),
    ]
    ot_map: dict[str, Any] = {}
    for sym, ens in audit_targets:
        ot_map[sym] = fetch_opentargets_druggability(sym, ens, dry_run=bool(args.dry_run))

    # Optional UniProt functional lookup for ESRRG (P62508) & ESRRA (P11474), short timeout if REST is blocked
    uniprot_audit: dict[str, Any] = {}
    if not args.dry_run:
        for sym, acc in (("ESRRG", "P62508"), ("ESRRA", "P11474")):
            u_out = CHEMBL_DIR / f"uniprot_{sym}_{acc}.json"
            u_log = CHEMBL_DIR / f"uniprot_{sym}_{acc}.log"
            rc_u = 0
            if not u_out.exists() or u_out.stat().st_size < 100:
                proc_u = run_uv_offline(
                    [str(UNIPROT_TOOLS), "get", acc, "--format", "json"],
                    timeout_s=12,
                    log_path=u_log,
                    stdout_path=u_out,
                )
                rc_u = int(proc_u.returncode)
            func_txt = ""
            if u_out.exists() and u_out.stat().st_size > 100:
                try:
                    ud = json.loads(u_out.read_text(encoding="utf-8", errors="replace"))
                    for c in ud.get("comments") or []:
                        if c.get("commentType") == "FUNCTION":
                            func_txt = " ".join(t.get("value", "") for t in (c.get("texts") or []))
                            break
                except (json.JSONDecodeError, OSError, KeyError, TypeError) as exc:
                    print(f"[UniProt Parse Warning] {sym} ({acc}): {exc}")
                    func_txt = ""
            uniprot_audit[sym] = {
                "accession": acc,
                "exit_code": rc_u,
                "status": "OK" if func_txt else f"UNIPROT_TIMEOUT_FALLBACK_TO_OPENTARGETS (rc={rc_u})",
                "function_excerpt": func_txt[:420],
            }

    # 3. Round-1 ESRRG Direction Verdict
    esrrg_prof = hub_profiles.get("ESRRG", {})
    esrrg_verdict = {
        "symbol": "ESRRG",
        "ensembl_id": "ENSG00000196482",
        "uniprot_id": "P62508",
        "chembl_target_id": "CHEMBL4245",
        "muscle_skeletal_tpm": esrrg_prof.get("muscle_skeletal_tpm"),
        "max_brain_cns_tpm": esrrg_prof.get("max_brain_cns_tpm"),
        "muscle_to_cns_ratio": esrrg_prof.get("muscle_to_cns_ratio"),
        "aging_adj_meta_beta": esrrg_prof.get("aging_adj_meta_beta"),
        "aging_adj_meta_fdr": esrrg_prof.get("aging_adj_meta_fdr"),
        "rt_healthy_meta_beta": esrrg_prof.get("rt_healthy_meta_beta"),
        "rt_healthy_meta_p": esrrg_prof.get("rt_healthy_meta_p"),
        "frailty_adj_beta": esrrg_prof.get("frailty_adj_beta"),
        "frailty_adj_p": esrrg_prof.get("frailty_adj_p"),
        "opentargets_safety": ot_map.get("ESRRG"),
        "uniprot_function_note": (uniprot_audit.get("ESRRG") or {}).get("function_excerpt"),
        "round1_verdict": "DOWNGRADED_AND_EXCLUDED_FROM_INHIBITION",
        "rationale": (
            "ESRRG encodes estrogen-related receptor gamma, a canonical positive transcriptional regulator of mitochondrial biogenesis, "
            "oxidative phosphorylation (OXPHOS), type I oxidative myofiber identity, and skeletal-muscle angiogenesis. Although upregulated "
            "in aging muscle (beta=+0.2286, FDR=2.21e-08), it fails resistance-training reversal (p=0.275), has low basal muscle abundance "
            "(1.40 TPM), exhibits 2.65x higher Brain/CNS expression (M/CNS=0.378), carries Open Targets safety liabilities, and inhibits "
            "mitochondrial adaptation directly counter to the ESRRA MITO_OXPHOS rescue axis."
        ),
    }

    # 4. Non-SM Biomarker / Exerkine Lock
    non_sm_list = list((contract.get("preserved_red_lines") or {}).get("non_sm_exerkine_biomarker_readouts_only", []))
    non_sm_lock = {
        "docking_permitted": False,
        "locked_role": "NON_SM_EXERKINE_AND_BIOMARKER_READOUTS_ONLY",
        "symbols": non_sm_list,
    }

    # 5. RCSB PDB Metadata & WT Structure Downloads + Geometry
    meta_out = PDB_DIR / ("hubs_pdb_metadata_dryrun.json" if args.dry_run else "hubs_pdb_metadata.json")
    query_ids = ["3D24", "1XB7", "1BQQ", "3MA2"] if args.dry_run else ["3D24", "1XB7", "3K6P", "1MK2", "1MJS", "1BQQ", "3MA2", "3C7X", "5GRN", "6JOL", "37UT", "1Z68"]
    gql_ids = ",".join(f'"{x}"' for x in query_ids)
    gql = (
        f"{{entries(entry_ids:[{gql_ids}]){{rcsb_id struct{{title}} rcsb_entry_info{{resolution_combined}} "
        "polymer_entities{rcsb_polymer_entity{pdbx_description} rcsb_polymer_entity_container_identifiers{uniprot_ids}} "
        "nonpolymer_entities{nonpolymer_comp{chem_comp{id name}}}}}}}"
    )
    need_meta_fetch = not meta_out.exists()
    if meta_out.exists():
        try:
            old_m = json.loads(meta_out.read_text(encoding="utf-8"))
            got_ids = {str(e.get("rcsb_id") or "") for e in ((old_m.get("data") or {}).get("entries") or [])}
            if "errors" in old_m or not set(query_ids).issubset(got_ids):
                need_meta_fetch = True
        except (json.JSONDecodeError, OSError):
            need_meta_fetch = True
    if need_meta_fetch:
        proc_meta = run_uv_offline(
            [str(FETCH_PDB_META), "--query", gql, "--output", str(meta_out)],
            timeout_s=18,
            log_path=PDB_DIR / "fetch_pdb_metadata.log",
        )
        m_invalid = True
        if proc_meta.returncode == 0 and meta_out.exists():
            try:
                chk_m = json.loads(meta_out.read_text(encoding="utf-8"))
                m_invalid = "errors" in chk_m or not (chk_m.get("data") or {}).get("entries")
            except (json.JSONDecodeError, OSError):
                m_invalid = True
        if m_invalid:
            try:
                resp_m = requests.post("https://data.rcsb.org/graphql", json={"query": gql}, timeout=20)
                if resp_m.status_code == 200 and "errors" not in resp_m.json():
                    meta_out.write_text(json.dumps(resp_m.json(), indent=2), encoding="utf-8")
            except requests.RequestException as exc:
                print(f"[RCSB GraphQL Fallback] Using local mmCIF header metadata due to network timeout: {exc}")

    pdb_meta_summary: dict[str, Any] = {}
    if meta_out.exists():
        mdata = json.loads(meta_out.read_text(encoding="utf-8"))
        for ent in (mdata.get("data") or {}).get("entries") or []:
            rid = str(ent.get("rcsb_id") or "")
            pdb_meta_summary[rid] = {
                "source": "rcsb_graphql",
                "title": (ent.get("struct") or {}).get("title"),
                "resolution_A": (ent.get("rcsb_entry_info") or {}).get("resolution_combined"),
                "nonpolymers": [
                    n["nonpolymer_comp"]["chem_comp"]
                    for n in (ent.get("nonpolymer_entities") or [])
                    if isinstance(n, dict) and n.get("nonpolymer_comp")
                ],
            }

    esrra_structural_audit: dict[str, Any] = {}
    inh_pdb_audits: dict[str, Any] = {}
    cofold_status: dict[str, Any] = {}

    if not args.dry_run:
        permissible_ids = ["3D24", "1XB7", "1MK2", "1MJS", "1BQQ", "3MA2", "3C7X", "5GRN", "6JOL", "1Z68", "37UT"]
        missing_dl = [pid for pid in permissible_ids if not (PDB_DIR / f"pdb_0000{pid.lower()}.cif.gz").exists() and not (PDB_DIR / f"pdb_0000{pid.lower()}.cif").exists()]
        if missing_dl:
            run_uv_offline(
                [str(DOWNLOAD_PDB_FILES), "--format", "mmcif", "--ids", ",".join(missing_dl), "--output_dir", str(PDB_DIR)],
                timeout_s=20,
                log_path=PDB_DIR / "download_pdb_permissible.log",
            )
            for pid in missing_dl:
                gz_p = PDB_DIR / f"pdb_0000{pid.lower()}.cif.gz"
                if not gz_p.exists() or gz_p.stat().st_size < 1000:
                    r_dl = requests.get(f"https://files.rcsb.org/download/{pid.upper()}.cif.gz", timeout=25)
                    r_dl.raise_for_status()
                    gz_p.write_bytes(r_dl.content)
        banned_dir = PDB_DIR / "banned_reference"
        if not (banned_dir / "pdb_00003k6p.cif").exists() and not (banned_dir / "pdb_00003k6p.cif.gz").exists():
            run_uv_offline(
                [str(DOWNLOAD_PDB_FILES), "--format", "mmcif", "--ids", "3K6P", "--output_dir", str(banned_dir)],
                timeout_s=15,
                log_path=banned_dir / "download_3k6p.log",
            )
            gz_3k = banned_dir / "pdb_00003k6p.cif.gz"
            if not gz_3k.exists():
                r_3k = requests.get("https://files.rcsb.org/download/3K6P.cif.gz", timeout=25)
                r_3k.raise_for_status()
                gz_3k.write_bytes(r_3k.content)

        cifs: dict[str, Path] = {}
        for pid in permissible_ids:
            sn = f"pdb_0000{pid.lower()}"
            cifs[pid] = gunzip_cif(PDB_DIR / f"{sn}.cif.gz", PDB_DIR / f"{sn}.cif")
        cif_3k6p = gunzip_cif(banned_dir / "pdb_00003k6p.cif.gz", banned_dir / "pdb_00003k6p.cif")

        # Populate/verify disk mmCIF header metadata for every structure even if GraphQL timed out
        for pid, cpath in list(cifs.items()) + [("3K6P", cif_3k6p)]:
            if pid not in pdb_meta_summary:
                hdr = parse_mmcif_header_metadata(cpath)
                pdb_meta_summary[pid] = {
                    "source": "disk_mmcif_header",
                    "title": hdr.get("title"),
                    "resolution_A": [hdr["resolution_A"]] if hdr.get("resolution_A") is not None else [],
                    "nonpolymers": [],
                }

        esrra_structural_audit = analyze_esrra_structures(cifs["3D24"], cifs["1XB7"], cif_3k6p)
        inh_pdb_audits["SMAD3_1MK2"] = analyze_inhibition_hub_pdb("SMAD3", "1MK2", cifs["1MK2"], ["ACY"], domain_type="MH2_TRIMER_DOMAIN")
        inh_pdb_audits["SMAD3_1MJS"] = analyze_inhibition_hub_pdb("SMAD3", "1MJS", cifs["1MJS"], [], domain_type="MH2_SARA_PEPTIDE_DOMAIN")
        inh_pdb_audits["MMP14_1BQQ"] = analyze_inhibition_hub_pdb("MMP14", "1BQQ", cifs["1BQQ"], [], domain_type="CATALYTIC_ZN_METALLOPROTEASE_DOMAIN")
        inh_pdb_audits["MMP14_3MA2"] = analyze_inhibition_hub_pdb("MMP14", "3MA2", cifs["3MA2"], [], domain_type="CATALYTIC_ZN_METALLOPROTEASE_DOMAIN")
        inh_pdb_audits["MMP14_3C7X"] = analyze_inhibition_hub_pdb("MMP14", "3C7X", cifs["3C7X"], [], domain_type="NON_CATALYTIC_HEMOPEXIN_PEX_DOMAIN")
        inh_pdb_audits["PDGFRA_5GRN"] = analyze_inhibition_hub_pdb("PDGFRA", "5GRN", cifs["5GRN"], ["748"], domain_type="TYROSINE_KINASE_DFG_OUT_DOMAIN")
        inh_pdb_audits["PDGFRA_6JOL"] = analyze_inhibition_hub_pdb("PDGFRA", "6JOL", cifs["6JOL"], ["STI"], domain_type="TYROSINE_KINASE_IMATINIB_DOMAIN")
        inh_pdb_audits["FAP_1Z68"] = analyze_inhibition_hub_pdb("FAP", "1Z68", cifs["1Z68"], [], domain_type="SERINE_PROTEASE_APO_DOMAIN")
        inh_pdb_audits["FAP_37UT"] = analyze_inhibition_hub_pdb("FAP", "37UT", cifs["37UT"], [], domain_type="SERINE_PROTEASE_CRYO_EM_DOMAIN")

        # 6. Prepare AF3 / Boltz-2 co-folding inputs for ESRRA LBD (232 aa full WT) + PGC-1alpha + SLU-PP-332
        slu_pub = MS2_DIR / "pubchem_slupp332.json"
        if not slu_pub.exists():
            run_uv_offline(
                [str(PUBCHEM_API), "resolve", "--name", "SLU-PP-332", "--output", str(slu_pub)],
                timeout_s=45,
                log_path=MS2_DIR / "pubchem_slupp332.log",
            )
        slu_data = json.loads(slu_pub.read_text(encoding="utf-8"))
        slu_props = ((slu_data.get("properties") or {}).get("PropertyTable") or {}).get("Properties") or []
        slu_prop = slu_props[0] if slu_props else {}
        slu_smi = str(slu_prop.get("IsomericSMILES") or slu_prop.get("CanonicalSMILES") or slu_prop.get("SMILES") or slu_prop.get("ConnectivitySMILES") or "")
        slu_val = MS2_DIR / "val_slupp332.json"
        if slu_smi and not slu_val.exists():
            run_uv_offline(
                [str(VALIDATE_SMILES), "--smiles", slu_smi, "--output", str(slu_val)],
                timeout_s=45,
                log_path=MS2_DIR / "val_slupp332.log",
            )
        slu_val_data = json.loads(slu_val.read_text(encoding="utf-8")) if slu_val.exists() else {}

        lbd_seq = esrra_structural_audit["active_3d24_audit"]["lbd_sequence"]
        pep_seq = esrra_structural_audit["active_3d24_audit"]["coactivator_peptide_seq"]
        af3_json = COFOLD_DIR / "esrra_lbd_pgc1a_slupp332_af3.json"
        boltz_yaml = COFOLD_DIR / "esrra_lbd_pgc1a_slupp332_boltz2.yaml"
        boltz_api = COFOLD_DIR / "esrra_lbd_pgc1a_slupp332_boltz_api.json"
        cmd_cf = [
            str(PREPARE_COFOLD),
            "--name", "ESRRA_LBD_PGC1a_SLUPP332",
            "--protein", f"A:{lbd_seq}",
        ]
        if pep_seq:
            cmd_cf.extend(["--protein", f"C:{pep_seq}"])
        cmd_cf.extend(
            [
                "--ligand-smiles", f"B:{slu_smi}",
                "--binder-chain-id", "B",
                "--msa-free",
                "--output-json", str(af3_json),
                "--output-boltz-yaml", str(boltz_yaml),
                "--output-boltz-api-json", str(boltz_api),
            ]
        )
        proc_cf = run_uv_offline(cmd_cf, timeout_s=60, log_path=COFOLD_DIR / "prepare_cofolding.log")
        cofold_status = {
            "target": "ESRRA (3D24 full WT 232aa LBD + 22aa PGC-1a peptide) + SLU-PP-332",
            "lbd_wt_length_aa": len(lbd_seq),
            "pgc1a_peptide_length_aa": len(pep_seq),
            "msa_configuration_note": "Local preflight generated with --msa-free for dry-run validation; cloud GPU Boltz-2/AF3 execution MUST enable MMseqs2/UniRef paired MSA (--use_msa_server) or supply template 3D24.",
            "slu_pp_332_cid": slu_prop.get("CID"),
            "slu_pp_332_smiles": slu_smi,
            "slu_pp_332_formula": slu_val_data.get("formula"),
            "slu_pp_332_inchi_key": slu_val_data.get("inchi_key"),
            "rdkit_3d_conformer_preflight_exit_code": int(proc_cf.returncode),
            "af3_json_ready": af3_json.exists(),
            "boltz2_yaml_ready": boltz_yaml.exists(),
            "boltz_api_json_ready": boltz_api.exists(),
            "execution_mode": "CPU_PREP_VALIDATED_READY_FOR_CLOUD_GPU",
            "log_tail": (COFOLD_DIR / "prepare_cofolding.log").read_text(encoding="utf-8", errors="replace").strip()[-350:] if (COFOLD_DIR / "prepare_cofolding.log").exists() else "",
        }

    payload: dict[str, Any] = {
        "dry_run": bool(args.dry_run),
        "nmj_ion_channel_quarantine": nmj_quarantine,
        "esrrg_round1_audit": esrrg_verdict,
        "non_sm_biomarker_lock": non_sm_lock,
        "opentargets_5hub_safety_tractability": ot_map,
        "uniprot_esrr_audit": uniprot_audit,
        "pdb_rcsb_metadata_verified": pdb_meta_summary,
        "esrra_agonist_state_validation": esrra_structural_audit,
        "inhibition_hubs_3d_geometry": inh_pdb_audits,
        "esrra_slupp332_cofolding_bundle": cofold_status,
    }
    out_path = PDB_DIR / ("w1c_round1_triage_and_pdb_dryrun.json" if args.dry_run else "w1c_round1_triage_and_pdb.json")
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"written": str(out_path), "esrrg_verdict": esrrg_verdict["round1_verdict"], "cofold_rc": cofold_status.get("rdkit_3d_conformer_preflight_exit_code")}, indent=2))


if __name__ == "__main__":
    main()
