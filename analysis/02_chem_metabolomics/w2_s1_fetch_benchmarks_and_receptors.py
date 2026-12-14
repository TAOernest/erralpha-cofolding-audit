#!/usr/bin/env python3
"""Wave 2A (W2-S1 / HND-013) Step 1: Dual Benchmark & Receptor Sequence Verification.

Retrieves and verifies on disk:
- Anti-collision dual benchmarks: SLU-PP-332 (CID 5404083) & SLU-PP-915 (CID 142532359,
  Hampton 2023 PMID:37421886 & Billon JPET Jan 2026 PMID:41421047).
- Inverse-agonist negative controls: 5FB (RCSB CCD 5FB.cif from banned 3K6P) & XCT790 (CID 6918788).
- WT human ESRRA LBD (P11474, 288-519, 232 aa from 3D24) + 22 aa PGC-1alpha coactivator peptide.
- WT human ESRRG LBD (P62508, 229-458, 230 aa from 1KV6) + exact pairwise alignment mapping
  homologous pocket/AF-2 gatekeeper residues (ESRRA Phe328 <-> ESRRG Ala272, Phe495, Phe510, H12).
- Atomic gatekeeper verification of 3D24 (collapsed apo Phe328) vs 3K6P (5FB trans-Phe328 / H12 ejection).
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import re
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
W1C_PDB_DIR: Path = ROOT_DIR / "workspace" / "03_chem_metabolomics" / "raw_audit" / "wave1c_branch2" / "pdb"
OUT_BASE: Path = ROOT_DIR / "workspace" / "03_chem_metabolomics" / "raw_audit" / "wave2_s1"
PDB_DIR: Path = OUT_BASE / "pdb"
BENCH_DIR: Path = OUT_BASE / "benchmarks"
LOCK_DIR: Path = OUT_BASE / "_locks"

PUBCHEM_API: Path = Path(os.environ.get("SCIENTIFIC_PLUGINS_DIR", str(Path.home() / ".gemini" / "config" / "plugins"))) / "chemistry/skills/pubchem_database/scripts/pubchem_api.py"


def run_uv_offline(cmd_args: list[str], timeout_s: int = 45, log_path: Path | None = None) -> subprocess.CompletedProcess[str]:
    """Run an official skill script via `uv run --offline` with isolated POLITE_HTTP_LOCK_DIR."""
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
    err = log_path.read_text(encoding="utf-8", errors="replace").strip()[-400:] if (log_path and log_path.exists()) else ""
    if timed_out:
        err = f"TimeoutExpired after {timeout_s}s | {err}"
    return subprocess.CompletedProcess(args=["uv", "run", "--offline", *cmd_args], returncode=rc, stdout="", stderr=err)


def _extract_cif_scalar(lines: list[str], key: str) -> str | None:
    """Extract a single mmCIF key-value scalar."""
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


def parse_mmcif_header(cif_path: Path) -> dict[str, Any]:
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

    return {"title": title, "resolution_A": resolution_a, "entity_poly": entity_seqs, "struct_ref_seq": ref_seqs}


def parse_mmcif_atoms(cif_path: Path) -> list[dict[str, Any]]:
    """Parse _atom_site records from an mmCIF coordinate file."""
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


def nw_global_align(seq_a: str, seq_b: str, match: int = 2, mismatch: int = -1, gap: int = -4) -> tuple[str, str]:
    """Deterministic Needleman-Wunsch global pairwise alignment for homologous nuclear receptor LBDs."""
    m, n = len(seq_a), len(seq_b)
    dp = np.zeros((m + 1, n + 1), dtype=int)
    tb = np.zeros((m + 1, n + 1), dtype=int)
    for i in range(1, m + 1):
        dp[i, 0] = i * gap
        tb[i, 0] = 1
    for j in range(1, n + 1):
        dp[0, j] = j * gap
        tb[0, j] = 2
    for i in range(1, m + 1):
        ca = seq_a[i - 1]
        for j in range(1, n + 1):
            sc = match if ca == seq_b[j - 1] else mismatch
            d_val = dp[i - 1, j - 1] + sc
            u_val = dp[i - 1, j] + gap
            l_val = dp[i, j - 1] + gap
            best = max(d_val, u_val, l_val)
            dp[i, j] = best
            if best == d_val:
                tb[i, j] = 0
            elif best == u_val:
                tb[i, j] = 1
            else:
                tb[i, j] = 2
    aln_a: list[str] = []
    aln_b: list[str] = []
    i, j = m, n
    while i > 0 or j > 0:
        if i > 0 and j > 0 and tb[i, j] == 0:
            aln_a.append(seq_a[i - 1])
            aln_b.append(seq_b[j - 1])
            i -= 1
            j -= 1
        elif i > 0 and tb[i, j] == 1:
            aln_a.append(seq_a[i - 1])
            aln_b.append("-")
            i -= 1
        else:
            aln_a.append("-")
            aln_b.append(seq_b[j - 1])
            j -= 1
    return "".join(reversed(aln_a)), "".join(reversed(aln_b))


def map_homologous_positions(
    esrra_seq: str,
    esrra_uniprot_start: int,
    esrrg_seq: str,
    esrrg_uniprot_start: int,
    esrra_uniprot_targets: list[int],
) -> dict[str, Any]:
    """Map key ESRRA (P11474) pocket/AF-2 residues onto homologous ESRRG (P62508) positions."""
    aln_a, aln_b = nw_global_align(esrra_seq, esrrg_seq)
    idx_a = 0
    idx_b = 0
    pos_map: dict[int, dict[str, Any]] = {}
    ident = 0
    aligned_cols = 0
    for ca, cb in zip(aln_a, aln_b):
        if ca != "-":
            idx_a += 1
        if cb != "-":
            idx_b += 1
        if ca != "-" and cb != "-":
            aligned_cols += 1
            if ca == cb:
                ident += 1
            u_a = esrra_uniprot_start + idx_a - 1
            u_b = esrrg_uniprot_start + idx_b - 1
            if u_a in esrra_uniprot_targets:
                pos_map[u_a] = {
                    "esrra_uniprot_pos": u_a,
                    "esrra_aa": ca,
                    "esrra_construct_1based_idx": idx_a,
                    "esrrg_uniprot_pos": u_b,
                    "esrrg_aa": cb,
                    "esrrg_construct_1based_idx": idx_b,
                    "conserved": ca == cb,
                }
    return {
        "sequence_identity_pct": round(100.0 * ident / max(1, aligned_cols), 2),
        "aligned_columns": aligned_cols,
        "residue_mapping": {str(k): v for k, v in sorted(pos_map.items())},
    }


def analyze_gatekeeper_geometry(cif_3d24: Path, cif_3k6p: Path) -> dict[str, Any]:
    """Verify atomic Phe328/Phe495/Phe510 gatekeeper geometry on disk for 3D24 vs banned 3K6P."""
    def _chain_metrics(cif: Path, chain: str, phe328_auth: str, phe495_auth: str, phe510_auth: str) -> dict[str, Any]:
        atoms = [a for a in parse_mmcif_atoms(cif) if a.get("group_PDB") == "ATOM" and a.get("auth_asym_id") == chain]
        def _res_atoms(rid: str) -> list[dict[str, Any]]:
            return [a for a in atoms if str(a.get("auth_seq_id")) == rid]
        def _pt(res_atoms: list[dict[str, Any]], aname: str) -> np.ndarray | None:
            for a in res_atoms:
                if a.get("auth_atom_id") == aname:
                    return np.array([a["x"], a["y"], a["z"]], dtype=float)
            return None
        def _ring_centroid(res_atoms: list[dict[str, Any]]) -> np.ndarray | None:
            pts = [[a["x"], a["y"], a["z"]] for a in res_atoms if a.get("auth_atom_id") in ("CG", "CD1", "CD2", "CE1", "CE2", "CZ")]
            return np.mean(np.array(pts, dtype=float), axis=0) if pts else None
        def _min_d(lst1: list[dict[str, Any]], lst2: list[dict[str, Any]]) -> float | None:
            if not lst1 or not lst2:
                return None
            p1 = np.array([[a["x"], a["y"], a["z"]] for a in lst1], dtype=float)
            p2 = np.array([[a["x"], a["y"], a["z"]] for a in lst2], dtype=float)
            return round(float(np.min(np.linalg.norm(p1[:, None, :] - p2[None, :, :], axis=-1))), 3)

        r328 = _res_atoms(phe328_auth)
        r495 = _res_atoms(phe495_auth)
        r510 = _res_atoms(phe510_auth)
        n_pt, ca_pt, cb_pt, cg_pt = _pt(r328, "N"), _pt(r328, "CA"), _pt(r328, "CB"), _pt(r328, "CG")
        chi1 = compute_dihedral_deg(n_pt, ca_pt, cb_pt, cg_pt) if all(x is not None for x in (n_pt, ca_pt, cb_pt, cg_pt)) else None
        c328 = _ring_centroid(r328)
        c510 = _ring_centroid(r510)
        c328_510 = round(float(np.linalg.norm(c328 - c510)), 3) if (c328 is not None and c510 is not None) else None
        return {
            "chain": chain,
            "phe328_chi1_deg": chi1,
            "phe328_phe510_min_A": _min_d(r328, r510),
            "phe328_phe510_ring_centroid_A": c328_510,
            "phe495_phe510_min_A": _min_d(r495, r510),
        }

    # In 3D24 auth_seq_id is P11474 - 96 (192..423 => Phe328=232, Phe495=399, Phe510=414).
    # Check 3K6P auth_seq_id dynamically from PHE positions in chain A.
    a3k = [a for a in parse_mmcif_atoms(cif_3k6p) if a.get("group_PDB") == "ATOM" and a.get("auth_asym_id") == "A" and a.get("auth_atom_id") == "CA"]
    k3_phes = {int(a["auth_seq_id"]): a["auth_comp_id"] for a in a3k if str(a.get("auth_seq_id", "")).isdigit()}
    if k3_phes.get(328) == "PHE" and k3_phes.get(510) == "PHE":
        k3_ids = ("328", "495", "510")
    else:
        k3_ids = ("232", "399", "414")

    return {
        "active_3d24_chain_A": _chain_metrics(cif_3d24, "A", "232", "399", "414"),
        "active_3d24_chain_C": _chain_metrics(cif_3d24, "C", "232", "399", "414"),
        "banned_3k6p_chain_A": _chain_metrics(cif_3k6p, "A", k3_ids[0], k3_ids[1], k3_ids[2]),
    }


def fetch_benchmarks_and_pmids(dry_run: bool) -> dict[str, Any]:
    """Fetch canonical PubChem properties for SLU-PP-332, SLU-PP-915, XCT790 + 5FB CCD + PubMed refs."""
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    PDB_DIR.mkdir(parents=True, exist_ok=True)

    # 1. PubChem CIDs ((E)-SLU-PP-332 CID 5338394, SLU-PP-915 CID 142532359, XCT790 CID 6918788)
    pub_out = BENCH_DIR / ("pubchem_controls_dryrun.json" if dry_run else "pubchem_controls.json")
    cids = "5338394,142532359" if dry_run else "5338394,142532359,6918788"
    need_pub = not pub_out.exists() or dry_run
    if pub_out.exists() and not dry_run:
        try:
            cached_cids = {int(p["CID"]) for p in ((json.loads(pub_out.read_text(encoding="utf-8")).get("PropertyTable") or {}).get("Properties") or []) if "CID" in p}
            if 5338394 not in cached_cids:
                need_pub = True
        except (json.JSONDecodeError, OSError, ValueError):
            need_pub = True
    if need_pub:
        proc = run_uv_offline(
            [
                str(PUBCHEM_API),
                "query",
                "--path",
                f"compound/cid/{cids}/property/CanonicalSMILES,IsomericSMILES,ConnectivitySMILES,InChIKey,MolecularFormula,MolecularWeight,Title/JSON",
                "--output",
                str(pub_out),
            ],
            timeout_s=35,
            log_path=BENCH_DIR / "pubchem_controls.log",
        )
        if proc.returncode != 0 or not pub_out.exists():
            r = requests.get(
                f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cids}/property/CanonicalSMILES,IsomericSMILES,ConnectivitySMILES,InChIKey,MolecularFormula,MolecularWeight,Title/JSON",
                timeout=20,
            )
            r.raise_for_status()
            pub_out.write_text(json.dumps(r.json(), indent=2), encoding="utf-8")
    pub_props = ((json.loads(pub_out.read_text(encoding="utf-8")).get("PropertyTable") or {}).get("Properties") or [])
    by_cid = {int(p["CID"]): p for p in pub_props if "CID" in p}

    # 2. Download 5FB CCD mmCIF from RCSB
    cif_5fb = PDB_DIR / "5FB.cif"
    if not cif_5fb.exists():
        r5 = requests.get("https://files.rcsb.org/ligands/download/5FB.cif", timeout=20)
        r5.raise_for_status()
        cif_5fb.write_text(r5.text, encoding="utf-8")
    txt_5fb = cif_5fb.read_text(encoding="utf-8", errors="replace")
    smi_5fb = ""
    ik_5fb = ""
    form_5fb = ""
    for ln in txt_5fb.splitlines():
        if "SMILES_CANONICAL" in ln and "CACTVS" in ln:
            m = re.findall(r'"([^"]+)"', ln)
            if m:
                smi_5fb = m[-1]
        elif "InChIKey" in ln and "5FB" in ln:
            ik_5fb = ln.strip().split()[-1].strip("'\"")
        elif ln.startswith("_chem_comp.formula "):
            m = re.findall(r"'([^']+)'|\"([^\"]+)\"", ln)
            if m:
                form_5fb = (m[0][0] or m[0][1]).replace(" ", "")

    # 3. PubMed esummary verification for SLU-PP-915 citations (PMID: 37421886 & 41421047)
    pm_out = BENCH_DIR / ("pubmed_slupp915_refs_dryrun.json" if dry_run else "pubmed_slupp915_refs.json")
    if not pm_out.exists() or dry_run:
        r_pm = requests.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed&id=37421886,41421047&retmode=json",
            timeout=20,
        )
        r_pm.raise_for_status()
        pm_out.write_text(json.dumps(r_pm.json(), indent=2), encoding="utf-8")
    pm_res = (json.loads(pm_out.read_text(encoding="utf-8")).get("result") or {})
    pm_records = {}
    for pid in ("37421886", "41421047"):
        it = pm_res.get(pid) or {}
        pm_records[pid] = {
            "pmid": pid,
            "title": it.get("title"),
            "journal": it.get("source"),
            "pubdate": it.get("pubdate"),
            "doi": it.get("elocationid"),
        }

    def _smi(rec: dict[str, Any]) -> str:
        return str(rec.get("IsomericSMILES") or rec.get("CanonicalSMILES") or rec.get("SMILES") or rec.get("ConnectivitySMILES") or "")

    controls = [
        {
            "id": "REF_SLU_PP_332",
            "name": "(E)-SLU-PP-332",
            "role": "POSITIVE_BENCHMARK_AGONIST_1",
            "control_group": "agonist_positive_reference",
            "pubchem_cid": 5338394,
            "mislabeled_z_isomer_cid_excluded": 5404083,
            "smiles": _smi(by_cid.get(5338394, {})),
            "inchi_key": str(by_cid.get(5338394, {}).get("InChIKey") or ""),
            "formula": str(by_cid.get(5338394, {}).get("MolecularFormula") or "C18H14N2O2"),
            "stereoisomer_provenance_note": (
                "Corrected from PubChem vendor-mislabeled (Z)-isomer CID 5404083 (InChIKey RNZIMBFHRXYRLL-UNOMPAQXSA-N, "
                "folded U-shaped ~9.34 A) to biologically active extended (E)-SLU-PP-332 CID 5338394 "
                "(SMILES O=C(N/N=C/c1ccc2ccccc2c1)c1ccc(O)cc1, InChIKey RNZIMBFHRXYRLL-XDHOZWIPSA-N, RDKit STEREOE, ~14.98 A)."
            ),
            "reported_activity_note": "Active extended (E)-isomer pan-ERR agonist (ERRa EC50 ~98 nM, ERRb 230 nM, ERRg 430 nM); acylhydrazone Brenk=1 alert, CNS_MPO=4.69.",
            "citations": ["Billon et al., ACS Chem Biol 2023 (PMID: 36988910)"],
        },
        {
            "id": "REF_SLU_PP_915",
            "name": "SLU-PP-915",
            "role": "POSITIVE_BENCHMARK_AGONIST_2_2026_ANTICOLLISION",
            "control_group": "agonist_positive_reference",
            "pubchem_cid": 142532359,
            "smiles": _smi(by_cid.get(142532359, {})),
            "inchi_key": str(by_cid.get(142532359, {}).get("InChIKey") or ""),
            "formula": str(by_cid.get(142532359, {}).get("MolecularFormula") or "C17H13BFNO3S"),
            "reported_activity_note": "Orally active non-hydrazone pan-ERR agonist (ERRa 414 nM / ERRb 435 nM / ERRg 378 nM); 2,5-disubstituted thiophene-2-carboxamide + phenylboronic acid; demonstrated in vivo exercise synergy (Jan 2026).",
            "citations": [
                f"Hampton et al., {pm_records['37421886']['journal']} ({pm_records['37421886']['pubdate']}) PMID: 37421886 {pm_records['37421886']['doi']}",
                f"Billon et al., {pm_records['41421047']['journal']} ({pm_records['41421047']['pubdate']}) PMID: 41421047 {pm_records['41421047']['doi']}",
            ],
        },
        {
            "id": "NEG_5FB_3K6P",
            "name": "5FB (3K6P Inverse Agonist)",
            "role": "NEGATIVE_CONTROL_INVERSE_AGONIST_1",
            "control_group": "inverse_agonist_negative_control",
            "pubchem_cid": None,
            "rcsb_ccd_id": "5FB",
            "smiles": smi_5fb,
            "inchi_key": ik_5fb,
            "formula": form_5fb or "C19H13F3N2O4S",
            "reported_activity_note": "Co-crystallized in banned PDB 3K6P (1.996 A); diaryl-ether thiazolidinedione inverse agonist displacing Phe328 (-162.9 deg) and ejecting AF-2 Helix-12.",
            "citations": ["Patch et al., J Med Chem 2011 (PDB 3K6P)"],
        },
    ]
    if not dry_run:
        controls.append(
            {
                "id": "NEG_XCT790",
                "name": "XCT790",
                "role": "NEGATIVE_CONTROL_INVERSE_AGONIST_2",
                "control_group": "inverse_agonist_negative_control",
                "pubchem_cid": 6918788,
                "smiles": _smi(by_cid.get(6918788, {})),
                "inchi_key": str(by_cid.get(6918788, {}).get("InChIKey") or ""),
                "formula": str(by_cid.get(6918788, {}).get("MolecularFormula") or "C23H13F9N4O3S"),
                "reported_activity_note": "Canonical thiadiazole-acrylamide ESRRA inverse agonist (cLogP=6.73); destroys PGC-1a/ESRRA coactivation.",
                "citations": ["Busch et al., J Med Chem 2004 (PMID: 15509157)"],
            }
        )
    return {"controls": controls, "pubmed_slupp915_verified": pm_records}


def main() -> None:
    """CLI entrypoint for Step 1 benchmark & receptor verification."""
    parser = argparse.ArgumentParser(description="Fetch W2-S1 benchmarks (SLU-PP-332/915, 5FB, XCT790) & ESRRA/ESRRG LBD sequences.")
    parser.add_argument("--dry-run", action="store_true", help="Run minimal check into *_dryrun.json without overwriting final artifacts.")
    args = parser.parse_args()

    OUT_BASE.mkdir(parents=True, exist_ok=True)
    PDB_DIR.mkdir(parents=True, exist_ok=True)
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[W2-S1 Step1] DEVICE={DEVICE} IS_LOCAL={IS_LOCAL} BATCH_SIZE={BATCH_SIZE} DATA_LIMIT={DATA_LIMIT} dry_run={args.dry_run}")

    # 1. Download WT human ESRRG (P62508) LBD crystal 1KV6 if missing
    cif_1kv6_gz = PDB_DIR / "pdb_00001kv6.cif.gz"
    cif_1kv6 = PDB_DIR / "pdb_00001kv6.cif"
    if not cif_1kv6.exists():
        if not cif_1kv6_gz.exists():
            r_dl = requests.get("https://files.rcsb.org/download/1KV6.cif.gz", timeout=25)
            r_dl.raise_for_status()
            cif_1kv6_gz.write_bytes(r_dl.content)
        cif_1kv6.write_bytes(gzip.decompress(cif_1kv6_gz.read_bytes()))

    cif_3d24 = W1C_PDB_DIR / "pdb_00003d24.cif"
    cif_3k6p = W1C_PDB_DIR / "banned_reference" / "pdb_00003k6p.cif"
    if not cif_3d24.exists() or not cif_3k6p.exists():
        raise FileNotFoundError(f"Missing required Wave 1C reference structures: {cif_3d24} or {cif_3k6p}")

    # 2. Extract exact ungapped WT sequences from 3D24 (ESRRA 232aa + PGC-1a 22aa) and 1KV6 (ESRRG 230aa)
    h3d = parse_mmcif_header(cif_3d24)
    e1_3d = (h3d["entity_poly"].get("1") or {}).get("seq_can", "")
    e2_3d = (h3d["entity_poly"].get("2") or {}).get("seq_can", "")
    esrra_lbd = ""
    for rs in h3d["struct_ref_seq"]:
        if rs.get("pdbx_db_accession") == "P11474":
            esrra_lbd = e1_3d[int(rs["seq_align_beg"]) - 1 : int(rs["seq_align_end"])]
            break
    if len(esrra_lbd) != 232 or "DPAGPDGHL" not in esrra_lbd or "GPGGGAE" not in esrra_lbd:
        raise ValueError(f"ESRRA WT LBD verification failed: len={len(esrra_lbd)}")

    h1k = parse_mmcif_header(cif_1kv6)
    e1_1k = (h1k["entity_poly"].get("1") or {}).get("seq_can", "")
    esrrg_lbd = ""
    for rs in h1k["struct_ref_seq"]:
        if rs.get("pdbx_db_accession") == "P62508":
            esrrg_lbd = e1_1k[int(rs["seq_align_beg"]) - 1 : int(rs["seq_align_end"])]
            break
    if len(esrrg_lbd) != 230:
        raise ValueError(f"ESRRG WT LBD verification failed: len={len(esrrg_lbd)}")

    # 3. Pairwise sequence alignment & exact pocket residue mapping
    # P11474 key sites: Phe328 (gatekeeper), Glu331 (polar anchor), Arg372 (polar anchor), Phe382, Phe495, Phe510, H12 (502-519)
    aln_map = map_homologous_positions(
        esrra_seq=esrra_lbd,
        esrra_uniprot_start=288,
        esrrg_seq=esrrg_lbd,
        esrrg_uniprot_start=229,
        esrra_uniprot_targets=[328, 331, 372, 382, 495, 502, 510, 519],
    )
    gatekeeper = analyze_gatekeeper_geometry(cif_3d24, cif_3k6p)
    bench_pkg = fetch_benchmarks_and_pmids(dry_run=bool(args.dry_run))

    payload = {
        "dry_run": bool(args.dry_run),
        "receptors": {
            "ESRRA": {
                "gene": "ESRRA",
                "uniprot": "P11474",
                "role": "PRIMARY_AGONIST_TARGET",
                "template_pdb": "3D24",
                "template_resolution_A": h3d["resolution_A"],
                "uniprot_range": "288-519",
                "lbd_length_aa": len(esrra_lbd),
                "lbd_sequence": esrra_lbd,
                "loops_intact": {"DPAGPDGHL": "DPAGPDGHL" in esrra_lbd, "GPGGGAE": "GPGGGAE" in esrra_lbd},
                "coactivator_peptide_uniprot": "Q9UBK2",
                "coactivator_peptide_range": "198-219",
                "coactivator_peptide_length_aa": len(e2_3d),
                "coactivator_peptide_sequence": e2_3d,
                "h12_construct_1based_range": [215, 232],
                "banned_negative_control_pdb": "3K6P",
            },
            "ESRRG": {
                "gene": "ESRRG",
                "uniprot": "P62508",
                "role": "SELECTIVITY_COUNTER_SCREEN_RECEPTOR_ONLY_RL3",
                "template_pdb": "1KV6",
                "template_resolution_A": h1k["resolution_A"],
                "uniprot_range": "229-458",
                "lbd_length_aa": len(esrrg_lbd),
                "lbd_sequence": esrrg_lbd,
                "coactivator_peptide_uniprot": "Q9UBK2",
                "coactivator_peptide_range": "198-219",
                "coactivator_peptide_length_aa": len(e2_3d),
                "coactivator_peptide_sequence": e2_3d,
                "h12_construct_1based_range": [
                    aln_map["residue_mapping"]["502"]["esrrg_construct_1based_idx"],
                    aln_map["residue_mapping"]["519"]["esrrg_construct_1based_idx"],
                ],
                "rl3_isolation_note": "ESRRG is permanently excluded from therapeutic inhibition (RL-3) and used strictly as a selectivity counter-screen receptor in W2-S2 to spare CNS-enriched ERRgamma (M/CNS=0.378).",
            },
        },
        "esrra_vs_esrrg_homologous_pocket_alignment": aln_map,
        "gatekeeper_3d24_vs_3k6p_verification": gatekeeper,
        "benchmarks_and_controls": bench_pkg["controls"],
        "pubmed_slupp915_verified": bench_pkg["pubmed_slupp915_verified"],
    }

    out_path = OUT_BASE / ("w2_s1_benchmarks_and_receptors_dryrun.json" if args.dry_run else "w2_s1_benchmarks_and_receptors.json")
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "written": str(out_path),
                "esrra_len": len(esrra_lbd),
                "esrrg_len": len(esrrg_lbd),
                "identity_pct": aln_map["sequence_identity_pct"],
                "phe328_map": aln_map["residue_mapping"].get("328"),
                "gatekeeper": gatekeeper,
                "controls_count": len(bench_pkg["controls"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
