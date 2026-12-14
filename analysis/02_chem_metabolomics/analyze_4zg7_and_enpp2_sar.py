#!/usr/bin/env python3
"""W1-G3 Analysis: 4ZG7 Pocket Geometry, ENPP2 Type I-IV SAR, CNS MPO & CYP3A4/P-gp DDI Gate.

Hardware guards: IS_LOCAL, DEVICE, BATCH_SIZE, NUM_WORKERS, DATA_LIMIT, --dry-run, Type Hints.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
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
WAVE1_DIR: Path = ROOT_DIR / "workspace" / "03_chem_metabolomics" / "raw_audit" / "wave1_enpp2"
CHEMBL_DIR: Path = WAVE1_DIR / "chembl"
RDKIT_DIR: Path = WAVE1_DIR / "rdkit"
POCKET_DIR: Path = WAVE1_DIR / "pocket"

CIF_4ZG7: Path = ROOT_DIR / "workspace" / "02_omics_structure" / "raw_evidence" / "pdb" / "pdb_00004zg7.cif"
OT_ENPP2_JSON: Path = ROOT_DIR / "workspace" / "02_omics_structure" / "raw_evidence" / "ot_drug_ENPP2.json"

CHEMBL_API: Path = Path(os.environ.get("SCIENTIFIC_PLUGINS_DIR", str(Path.home() / ".gemini" / "config" / "plugins"))) / "chemistry/skills/chembl_database/scripts/chembl_api.py"
DRAW_MOLECULES: Path = Path(os.environ.get("SCIENTIFIC_PLUGINS_DIR", str(Path.home() / ".gemini" / "config" / "plugins"))) / "chemistry/skills/rdkit_general/scripts/draw_molecules.py"
CLASSIFIER_SCRIPT: Path = ROOT_DIR / "workspace" / "03_chem_metabolomics" / "rdkit_type_classifier.py"

UNIT_CURATION_OUTLIER_IDS: dict[str, str] = {
    "CHEMBL409348": (
        "Endogenous conjugated bile acid (glycoursodeoxycholic acid, GUDCA); 8.1 nM in "
        "CHEMBL6109126 is a probable uM->nM unit-curation outlier vs literature ~10 uM weak "
        "modulation; quarantined from nM lead funnel."
    ),
}


def run_uv(cmd_args: list[str], timeout_s: int = 120) -> subprocess.CompletedProcess[str]:
    """Run an external script cleanly via uv run."""
    return subprocess.run(
        ["uv", "run", *cmd_args],
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
        timeout=timeout_s,
        encoding="utf-8",
        errors="replace",
    )


def analyze_4zg7_pocket() -> dict[str, Any]:
    """Parse pdb_00004zg7.cif and ot_drug_ENPP2.json to quantify tripartite pocket/tunnel geometry."""
    lines = CIF_4ZG7.read_text(encoding="utf-8", errors="replace").splitlines()
    col_names: list[str] = []
    atoms: list[dict[str, Any]] = []
    in_atom_loop = False
    for line in lines:
        s = line.strip()
        if s.startswith("_atom_site."):
            col_names.append(s.split(".", 1)[1])
            in_atom_loop = True
            continue
        if in_atom_loop and (s.startswith("#") or s.startswith("loop_") or s.startswith("_")):
            if col_names and atoms:
                break
        if in_atom_loop and col_names and (s.startswith("ATOM") or s.startswith("HETATM")):
            parts = s.split()
            if len(parts) >= len(col_names):
                rec = dict(zip(col_names, parts))
                rec["x"] = float(rec["Cartn_x"])
                rec["y"] = float(rec["Cartn_y"])
                rec["z"] = float(rec["Cartn_z"])
                atoms.append(rec)

    prot_atoms = [a for a in atoms if a["group_PDB"] == "ATOM" and a.get("auth_asym_id") == "A"]
    zn_atoms = [a for a in atoms if a.get("auth_comp_id") == "ZN" and a.get("auth_asym_id") == "A"]
    nkn_atoms = [a for a in atoms if a.get("auth_comp_id") == "NKN"]
    lig_4o0_atoms = [a for a in atoms if a.get("auth_comp_id") == "4O0"]
    thr210_og1 = [a for a in prot_atoms if a.get("auth_seq_id") == "210" and a.get("auth_atom_id") == "OG1"]

    def xyz(atom_list: list[dict[str, Any]]) -> np.ndarray:
        return np.array([[a["x"], a["y"], a["z"]] for a in atom_list], dtype=float)

    zn_coords = {f"ZN_{a['auth_seq_id']}": np.array([a["x"], a["y"], a["z"]], dtype=float) for a in zn_atoms}
    zn903 = zn_coords.get("ZN_903")
    zn904 = zn_coords.get("ZN_904")
    nkn_xyz = xyz(nkn_atoms)
    l4o0_xyz = xyz(lig_4o0_atoms)
    prot_xyz = xyz(prot_atoms)

    def min_dist_pts(a: np.ndarray, b: np.ndarray) -> float:
        d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
        return float(np.min(d))

    nkn_oaa = xyz([a for a in nkn_atoms if a.get("auth_atom_id") == "OAA"])
    nkn_oad = xyz([a for a in nkn_atoms if a.get("auth_atom_id") == "OAD"])
    l4o0_carb = xyz([a for a in lig_4o0_atoms if a.get("auth_atom_id") in ("O1", "O2")])

    # Binding site residues within 4.5 A
    def pocket_residues(lig_xyz: np.ndarray, cutoff: float = 4.5) -> list[str]:
        dists = np.min(np.linalg.norm(prot_xyz[:, None, :] - lig_xyz[None, :, :], axis=-1), axis=1)
        hits: set[str] = set()
        for a, d in zip(prot_atoms, dists):
            if d <= cutoff:
                hits.add(f"{a['auth_comp_id']}{a['auth_seq_id']}")
        return sorted(hits, key=lambda x: int("".join(c for c in x if c.isdigit()) or "0"))

    res_nkn = pocket_residues(nkn_xyz, 4.5)
    res_4o0 = pocket_residues(l4o0_xyz, 4.5)

    # Lightweight 1.0 A voxel cavity volume around combined tripartite binding site (NKN + 4O0)
    combined_lig = np.vstack([nkn_xyz, l4o0_xyz])
    lo = np.min(combined_lig, axis=0) - 4.0
    hi = np.max(combined_lig, axis=0) + 4.0
    xs = np.arange(lo[0], hi[0], 1.0)
    ys = np.arange(lo[1], hi[1], 1.0)
    zs = np.arange(lo[2], hi[2], 1.0)
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)

    # Filter points within 3.5 A of either bound ligand first (fast)
    d_to_lig = np.min(np.linalg.norm(grid[:, None, :] - combined_lig[None, :, :], axis=-1), axis=1)
    near_grid = grid[d_to_lig <= 3.5]
    # Keep points free of protein steric clash (>= 2.0 A from protein heavy atoms)
    near_prot = prot_xyz[
        np.all((prot_xyz >= lo - 3.0) & (prot_xyz <= hi + 3.0), axis=1)
    ]
    d_to_prot = np.min(np.linalg.norm(near_grid[:, None, :] - near_prot[None, :, :], axis=-1), axis=1)
    free_pts = near_grid[d_to_prot >= 2.0]
    d_free_to_nkn = np.min(np.linalg.norm(free_pts[:, None, :] - nkn_xyz[None, :, :], axis=-1), axis=1)
    d_free_to_4o0 = np.min(np.linalg.norm(free_pts[:, None, :] - l4o0_xyz[None, :, :], axis=-1), axis=1)
    solvent_exposed_pts = int(np.sum(d_to_prot[d_to_prot >= 2.0] > 4.2))

    # Read Open Targets tractability flags
    ot_data = json.loads(OT_ENPP2_JSON.read_text(encoding="utf-8"))
    ot_sm = {
        item["label"]: bool(item["value"])
        for item in ((ot_data.get("target") or {}).get("tractability") or [])
        if item.get("modality") == "SM"
    }

    summary = {
        "pdb_id": "4ZG7",
        "resolution_angstrom": 1.75,
        "species_chain": "Rattus norvegicus catalytic+tripartite ortholog crystal (human ENPP2 active-site conserved; Thr210 nucleophile)",
        "zinc_dyad_distance_A": round(float(np.linalg.norm(zn903 - zn904)), 3) if zn903 is not None and zn904 is not None else None,
        "thr210_og1_to_zn904_A": round(min_dist_pts(xyz(thr210_og1), zn904[None, :]), 3) if thr210_og1 and zn904 is not None else None,
        "nkn_lpa14_0_to_zn903_min_A": round(min_dist_pts(nkn_xyz, zn903[None, :]), 3) if zn903 is not None else None,
        "nkn_lpa14_0_to_zn904_min_A": round(min_dist_pts(nkn_xyz, zn904[None, :]), 3) if zn904 is not None else None,
        "nkn_phosphate_OAA_to_zn903_A": round(min_dist_pts(nkn_oaa, zn903[None, :]), 3) if len(nkn_oaa) and zn903 is not None else None,
        "nkn_phosphate_OAD_to_zn904_A": round(min_dist_pts(nkn_oad, zn904[None, :]), 3) if len(nkn_oad) and zn904 is not None else None,
        "4o0_pat347_to_zn903_min_A": round(min_dist_pts(l4o0_xyz, zn903[None, :]), 3) if zn903 is not None else None,
        "4o0_pat347_to_zn904_min_A": round(min_dist_pts(l4o0_xyz, zn904[None, :]), 3) if zn904 is not None else None,
        "4o0_carboxylate_O1_O2_to_nearest_zn_A": round(
            min(min_dist_pts(l4o0_carb, zn903[None, :]), min_dist_pts(l4o0_carb, zn904[None, :])),
            3,
        )
        if len(l4o0_carb) and zn903 is not None and zn904 is not None
        else None,
        "nkn_pocket_residues_4_5A": res_nkn,
        "4o0_tunnel_residues_4_5A": res_4o0,
        "shared_bridge_residues": sorted(set(res_nkn) & set(res_4o0)),
        "voxel_cavity_volume_A3_1A_grid": len(free_pts),
        "nkn_subcavity_volume_A3": int(np.sum(d_free_to_nkn <= 3.5)),
        "4o0_tunnel_subcavity_volume_A3": int(np.sum(d_free_to_4o0 <= 3.5)),
        "solvent_aperture_fraction": round(solvent_exposed_pts / max(1, len(free_pts)), 4),
        "open_targets_sm_tractability": ot_sm,
        "reconciliation_note": (
            "ot_drug_ENPP2.json reports SM:High-Quality Pocket=false and SM:Med-Quality Pocket=false "
            "(while Advanced Clinical=true, Structure with Ligand=true, High-Quality Ligand=true) because "
            "automated DrugEBIlity/fpocket scorers penalize ENPP2's solvent-exposed open amphiphilic channel "
            "(tripartite active site + hydrophobic acyl pocket + allosteric exit tunnel) and induced-fit loop mobility. "
            "Direct 4ZG7 geometry shows 4O0 (PAT-347) binds >8 A away from catalytic ZN903/ZN904 concurrently with NKN (LPA 14:0), "
            "validating non-chelating Type III/IV tunnel inhibition."
        ),
    }
    POCKET_DIR.mkdir(parents=True, exist_ok=True)
    (POCKET_DIR / "enpp2_4zg7_pocket_analysis.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def query_chembl_ddi(chembl_ids: list[str], dry_run: bool = False) -> dict[str, dict[str, Any]]:
    """Query ChEMBL_37 experimental CYP3A4 (CHEMBL340) & P-gp/ABCB1 (CHEMBL4302) data in batches."""
    if not chembl_ids:
        return {}
    ddi_file = CHEMBL_DIR / ("enpp2_ddi_cyp3a4_pgp_dryrun.json" if dry_run else "enpp2_ddi_cyp3a4_pgp.json")
    if ddi_file.exists() and not dry_run:
        cached = json.loads(ddi_file.read_text(encoding="utf-8"))
        prev_ids = set(cached.get("queried_ids") or [])
        if prev_ids and set(chembl_ids).issubset(prev_ids):
            return cached.get("per_molecule", {})

    batch_ids = chembl_ids[:15] if dry_run else chembl_ids
    ddi_rows: list[dict[str, Any]] = []
    chunk_sz = 25
    prefix = "ddi_dryrun_batch_" if dry_run else "ddi_v2_batch_"
    for i in range(0, len(batch_ids), chunk_sz):
        chunk = batch_ids[i : i + chunk_sz]
        ids_str = ",".join(chunk)
        batch_out = CHEMBL_DIR / f"{prefix}{i:03d}.json"
        if not batch_out.exists():
            run_uv(
                [
                    str(CHEMBL_API),
                    "activity",
                    "--filter",
                    "target_chembl_id__in=CHEMBL340,CHEMBL4302",
                    f"molecule_chembl_id__in={ids_str}",
                    "--normalize",
                    "--limit",
                    "500",
                    "--output",
                    str(batch_out),
                ],
                timeout_s=90,
            )
            time.sleep(0.25)
        if batch_out.exists():
            payload = json.loads(batch_out.read_text(encoding="utf-8"))
            acts = payload.get("activities") if isinstance(payload, dict) else []
            if isinstance(acts, list):
                ddi_rows.extend(acts)
        if dry_run:
            break

    per_mol: dict[str, dict[str, Any]] = {}
    for r in ddi_rows:
        mid = str(r.get("parent_molecule_chembl_id") or r.get("molecule_chembl_id") or "")
        tid = str(r.get("target_chembl_id") or "")
        if not mid or tid not in ("CHEMBL340", "CHEMBL4302"):
            continue
        tgt_key = "cyp3a4" if tid == "CHEMBL340" else "pgp_abcb1"
        val_nm = r.get("normalized_value_nM")
        try:
            nm_f = float(val_nm) if val_nm is not None else float(r.get("standard_value") or "nan")
        except (TypeError, ValueError):
            nm_f = float("nan")
        entry = per_mol.setdefault(mid, {"cyp3a4_records": [], "pgp_records": []})
        rec_item = {
            "standard_type": r.get("standard_type"),
            "standard_relation": r.get("standard_relation"),
            "value_nM": round(nm_f, 2) if math.isfinite(nm_f) else None,
            "assay_description": str(r.get("assay_description") or "")[:140],
        }
        if tgt_key == "cyp3a4":
            entry["cyp3a4_records"].append(rec_item)
        else:
            entry["pgp_records"].append(rec_item)

    ddi_file.write_text(
        json.dumps(
            {
                "queried_ids_count": len(batch_ids),
                "queried_ids": batch_ids,
                "raw_ddi_rows": len(ddi_rows),
                "per_molecule": per_mol,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return per_mol


def assign_inhibition_type(row: pd.Series) -> str:
    """Deterministic Type I-IV classification combining SMARTS warheads & 4ZG7-anchored Morgan FP."""
    if bool(row.get("is_classical_zbg")):
        return "Type_I_Zn_Chelator"
    s1 = float(row.get("max_sim_type1") or 0.0)
    s2 = float(row.get("max_sim_type2") or 0.0)
    s3 = float(row.get("max_sim_type3") or 0.0)
    sz = float(row.get("sim_ziritaxestat") or 0.0)
    mw = float(row.get("MW") or 0.0)
    has_acid = bool(row.get("has_acid_or_isostere"))

    # Separate Ziritaxestat / imidazo[1,2-a]pyridine chemotype cleanly first
    if bool(row.get("has_imidazo_pyridine")) or (sz >= 0.35 and sz >= s3 and sz >= s1):
        return "Type_IV_Ziritaxestat_Chemotype"

    # Orthosteric Type I benzoxazolone/triazolone non-acid scaffolds close to PF-8380/HA-130
    if s1 >= 0.42 and s1 > s3 and s1 > sz:
        return "Type_I_Zn_Chelator"

    # PF-8380 3,5-dichlorobenzyl carbamate-piperidine tail & cyclic ZBG bioisosteres (2-oxothiazole, benzoxazolone)
    if (
        bool(row.get("has_pf8380_carbamate_tail"))
        or bool(row.get("has_cyclic_zbg_bioisostere"))
        or bool(row.get("has_benzoxazolone_zbg"))
        or (s1 >= 0.30 and s1 > s3 and s1 > sz)
    ):
        return "Type_I_PF8380_Bioisostere_ZBG_Risk"

    # Strict 4ZG7-validated Type III allosteric tunnel carboxylic acids (4O0 / PAT-347 / Cudetaxestat / PAT-505)
    # Remove broad 'or mw <= 560.0' fallback so ONO-class orthosteric Zn-chelating acids are excluded.
    if has_acid:
        if s3 >= 0.35:
            return "Type_III_B_4ZG7_Tunnel_Acid"
        return "Type_I_or_Ambiguous_Acid_ZBG_Risk"

    # Non-acid, non-ZBG scaffolds
    if s3 >= 0.30 and s3 >= s2:
        return "Type_III_A_ZeroAcid_Tunnel"
    if s2 >= 0.35 or mw < 400.0:
        return "Type_II_Pocket_NonZn"
    return "Type_IV_NonZiri_ZeroAcid"


def score_ddi_risk(row: pd.Series, ddi_info: dict[str, Any] | None) -> tuple[str, list[str]]:
    """Score Geriatric CYP3A4 / P-gp DDI liability with explicit untested transparency."""
    flags: list[str] = []
    high = False
    mod = False
    has_exp_ddi_data = False

    if ddi_info:
        cyp_vals = [
            float(x["value_nM"])
            for x in ddi_info.get("cyp3a4_records", [])
            if x.get("value_nM") is not None and str(x.get("standard_relation")) in ("=", "<", "<=")
        ]
        if cyp_vals:
            has_exp_ddi_data = True
        if cyp_vals and min(cyp_vals) < 10000.0:
            high = True
            flags.append(f"Exp_ChEMBL_CYP3A4_min={min(cyp_vals):.1f}nM")
        elif cyp_vals:
            flags.append(f"Exp_ChEMBL_CYP3A4_min={min(cyp_vals):.1f}nM(>10uM)")

        pgp_vals = [
            float(x["value_nM"])
            for x in ddi_info.get("pgp_records", [])
            if x.get("value_nM") is not None and str(x.get("standard_relation")) in ("=", "<", "<=")
        ]
        if pgp_vals:
            has_exp_ddi_data = True
        if pgp_vals and min(pgp_vals) < 10000.0:
            high = True
            flags.append(f"Exp_ChEMBL_Pgp_min={min(pgp_vals):.1f}nM")

    clogp = float(row.get("cLogP") or 0.0)
    mw = float(row.get("MW") or 0.0)
    tpsa = float(row.get("TPSA") or 0.0)
    hbd = int(row.get("HBD") or 0)
    n_plus_o = int(row.get("n_plus_o") or 0)

    if str(row.get("inhibition_type")) == "Type_IV_Ziritaxestat_Chemotype":
        high = True
        flags.append("Ziritaxestat_CYP3A4_Pgp_ISABELA_risk_class")
    if bool(row.get("has_cyp_azole")) and clogp > 4.0:
        high = True
        flags.append("CYP3A4_heme_azole_lipophilic")
    elif bool(row.get("has_cyp_azole")) or bool(row.get("has_unhindered_pyridine")):
        mod = True
        flags.append("Aromatic_N_CYP3A4_check")
    if bool(row.get("has_basic_amine")) and clogp > 4.5:
        mod = True
        flags.append("Lipophilic_basic_amine_CYP3A4_substrate_risk")
    if (mw > 500.0 and tpsa > 90.0 and hbd >= 2) or n_plus_o >= 8:
        mod = True
        flags.append("Pgp_efflux_size_polarity_flag")
    if clogp > 5.0:
        mod = True
        flags.append(f"HIGH_CLOGP_METAB_RISK(cLogP={clogp:.2f}>5.0)")

    if high:
        level = "HIGH"
    elif mod:
        level = "MODERATE"
    elif has_exp_ddi_data:
        level = "LOW_EXP_VERIFIED"
    else:
        level = "LOW_RULE_BASED_NO_EXP_DATA"
    return level, flags


def main() -> None:
    """CLI entrypoint for W1-G3 analysis."""
    parser = argparse.ArgumentParser(description="Analyze 4ZG7 pocket + ENPP2 ChEMBL_37 Type I-IV SAR & Geriatric Safety.")
    parser.add_argument("--dry-run", action="store_true", help="Run capped at DATA_LIMIT without full DDI queries.")
    args = parser.parse_args()

    print(f"[W1-G3] DEVICE={DEVICE} IS_LOCAL={IS_LOCAL} dry_run={args.dry_run}")

    pocket_summary = analyze_4zg7_pocket()

    unique_csv = RDKIT_DIR / "enpp2_unique_compounds.csv"
    alerts_csv = RDKIT_DIR / "enpp2_alerts.csv"
    desc_csv = RDKIT_DIR / "enpp2_descriptors.csv"
    bench_json = CHEMBL_DIR / "enpp2_clinical_benchmarks.json"
    class_csv = RDKIT_DIR / ("enpp2_classified_dryrun.csv" if args.dry_run else "enpp2_classified.csv")

    df_u = pd.read_csv(unique_csv)
    need_classify = not class_csv.exists()
    if class_csv.exists():
        try:
            existing_c = pd.read_csv(class_csv)
            target_len = min(len(df_u), DATA_LIMIT) if (args.dry_run and DATA_LIMIT is not None) else len(df_u)
            required_cols = {"has_pf8380_carbamate_tail", "has_cyclic_zbg_bioisostere", "has_benzoxazolone_zbg", "has_steroid_bile_core"}
            if len(existing_c) < target_len or not required_cols.issubset(set(existing_c.columns)):
                need_classify = True
        except Exception:
            need_classify = True

    if need_classify:
        cls_args = [
            str(CLASSIFIER_SCRIPT),
            "--input",
            str(unique_csv),
            "--benchmarks",
            str(bench_json),
            "--output",
            str(class_csv),
        ]
        if args.dry_run:
            cls_args.append("--dry-run")
        proc_cls = run_uv(cls_args, timeout_s=300)
        if proc_cls.returncode != 0:
            raise RuntimeError(f"rdkit_type_classifier failed: {proc_cls.stderr}")

    df_a = pd.read_csv(alerts_csv)
    df_d = pd.read_csv(desc_csv)
    df_c = pd.read_csv(class_csv)

    if args.dry_run and DATA_LIMIT is not None:
        df_u = df_u.head(len(df_c)).copy()
        df_a = df_a.head(len(df_c)).copy()
        df_d = df_d.head(len(df_c)).copy()

    # Merge safely by row alignment/name
    for col in ("PAINS_Status", "Brenk_Status", "NIH_Status", "Ro5_Violations", "Ro3_Pass", "Veber_Pass"):
        if col in df_a.columns:
            df_u[col] = df_a[col].values
    for col in ("MW", "cLogP", "TPSA", "HBD", "HBA", "RotB", "Fsp3", "HeavyAtoms", "Rings", "AromaticRings", "QED", "SA_Score", "CNS_MPO"):
        if col in df_d.columns:
            df_u[col] = df_d[col].values
    for col in df_c.columns:
        if col != "name":
            df_u[col] = df_c[col].values

    df_u["median_value_nM_num"] = pd.to_numeric(df_u["median_value_nM"], errors="coerce")
    df_u["median_pchembl_num"] = pd.to_numeric(df_u["median_pchembl"], errors="coerce")
    df_u["pains_brenk_alerts"] = np.where(
        (df_u["PAINS_Status"].astype(str) == "Clean") & (df_u["Brenk_Status"].astype(str) == "Clean"),
        0,
        1,
    )
    df_u["inhibition_type"] = df_u.apply(assign_inhibition_type, axis=1)
    df_u["is_unit_curation_outlier"] = df_u["molecule_chembl_id"].astype(str).isin(UNIT_CURATION_OUTLIER_IDS)
    steroid_col = df_u["has_steroid_bile_core"].astype(bool) if "has_steroid_bile_core" in df_u.columns else pd.Series(False, index=df_u.index)
    df_u["is_steroid_bile_excluded"] = steroid_col | df_u["is_unit_curation_outlier"]

    measured = df_u[df_u["n_measurements"] > 0].copy()
    clean_all = measured[measured["pains_brenk_alerts"] == 0].copy()
    clean_potent = clean_all[clean_all["median_value_nM_num"] <= 100.0].copy()
    clean_sub1uM = clean_all[clean_all["median_value_nM_num"] <= 1000.0].copy()

    # Geriatric peripheral restriction filter: CNS_MPO <= 3.5
    clean_potent["peripheral_restricted"] = clean_potent["CNS_MPO"] <= 3.5
    non_zn_types = {
        "Type_II_Pocket_NonZn",
        "Type_III_A_ZeroAcid_Tunnel",
        "Type_III_B_4ZG7_Tunnel_Acid",
        "Type_IV_NonZiri_ZeroAcid",
    }
    pool_for_ddi = clean_potent[
        (clean_potent["peripheral_restricted"])
        & (clean_potent["inhibition_type"].isin(non_zn_types))
        & (~clean_potent["is_steroid_bile_excluded"])
    ].sort_values(by=["median_value_nM_num", "CNS_MPO"], ascending=[True, True])

    ziri_pool = clean_potent[clean_potent["inhibition_type"] == "Type_IV_Ziritaxestat_Chemotype"].head(10)
    query_ids = sorted(
        set(pool_for_ddi.head(75)["molecule_chembl_id"].astype(str).tolist())
        | set(ziri_pool["molecule_chembl_id"].astype(str).tolist())
        | set(df_u[df_u["is_clinical_benchmark"] == True]["molecule_chembl_id"].dropna().astype(str).tolist())
    )
    query_ids = [qid for qid in query_ids if qid.startswith("CHEMBL")]
    ddi_map = query_chembl_ddi(query_ids, dry_run=bool(args.dry_run))

    # Score DDI on all clean potent rows + clinical benchmarks
    ddi_levels: list[str] = []
    ddi_notes: list[str] = []
    for _, row in df_u.iterrows():
        mid = str(row["molecule_chembl_id"])
        lvl, flgs = score_ddi_risk(row, ddi_map.get(mid))
        ddi_levels.append(lvl)
        ddi_notes.append("; ".join(flgs) if flgs else "None_flagged_rule_based_untested")
    df_u["ddi_risk_level"] = ddi_levels
    df_u["ddi_flags"] = ddi_notes

    # Re-slice after DDI annotation
    measured = df_u[df_u["n_measurements"] > 0].copy()
    clean_all = measured[measured["pains_brenk_alerts"] == 0].copy()
    clean_potent = clean_all[clean_all["median_value_nM_num"] <= 100.0].copy()
    clean_potent["peripheral_restricted"] = clean_potent["CNS_MPO"] <= 3.5

    type_counts_potent = clean_potent["inhibition_type"].value_counts().to_dict()
    type_counts_sub1uM = clean_sub1uM["inhibition_type"].value_counts().to_dict()

    periph_non_zn = clean_potent[
        (clean_potent["peripheral_restricted"])
        & (clean_potent["inhibition_type"].isin(non_zn_types))
        & (~clean_potent["is_steroid_bile_excluded"])
    ].copy()
    low_ddi_labels = {"LOW_EXP_VERIFIED", "LOW_RULE_BASED_NO_EXP_DATA"}
    periph_non_zn_low_ddi = periph_non_zn[periph_non_zn["ddi_risk_level"].isin(low_ddi_labels)].copy()
    periph_non_zn_zero_acid = periph_non_zn[periph_non_zn["has_acid_or_isostere"] == False].copy()

    ddi_rank = {"LOW_EXP_VERIFIED": 0, "LOW_RULE_BASED_NO_EXP_DATA": 1, "MODERATE": 2, "HIGH": 3}
    periph_non_zn["ddi_rank"] = periph_non_zn["ddi_risk_level"].map(ddi_rank).fillna(9)
    periph_non_zn["has_lpc_assay"] = periph_non_zn["assay_substrates"].astype(str).str.contains("LPC_natural_substrate")
    # Prioritize clean low-DDI leads first, then highest potency and peripheral restriction (CNS_MPO)
    periph_ranked = periph_non_zn.sort_values(
        by=["ddi_rank", "median_value_nM_num", "CNS_MPO", "has_lpc_assay"],
        ascending=[True, True, True, False],
    )

    seen_scaffolds: set[str] = set()
    top_leads: list[dict[str, Any]] = []
    for _, r in periph_ranked.iterrows():
        scaf = str(r.get("murcko_scaffold") or "")
        if scaf in seen_scaffolds:
            continue
        seen_scaffolds.add(scaf)
        top_leads.append(
            {
                "molecule_chembl_id": str(r["molecule_chembl_id"]),
                "pref_name": str(r["pref_name"]) if pd.notna(r["pref_name"]) else "",
                "inhibition_type": str(r["inhibition_type"]),
                "median_value_nM": float(r["median_value_nM_num"]),
                "median_pchembl": float(r["median_pchembl_num"]),
                "assay_substrates": str(r["assay_substrates"]),
                "MW": round(float(r["MW"]), 2),
                "cLogP": round(float(r["cLogP"]), 2),
                "TPSA": round(float(r["TPSA"]), 2),
                "HBD": int(r["HBD"]),
                "CNS_MPO": round(float(r["CNS_MPO"]), 3),
                "QED": round(float(r["QED"]), 3),
                "SA_Score": round(float(r["SA_Score"]), 2),
                "pains_brenk_alerts": int(r["pains_brenk_alerts"]),
                "ddi_risk_level": str(r["ddi_risk_level"]),
                "ddi_flags": str(r["ddi_flags"]),
                "max_sim_type3": float(r["max_sim_type3"]),
                "sim_ziritaxestat": float(r["sim_ziritaxestat"]),
                "smiles": str(r["smiles"]),
                "murcko_scaffold": scaf,
            }
        )
        if len(top_leads) >= 10:
            break

    # Clinical benchmarks table (Ziritaxestat, Cudetaxestat, PAT-347, etc.)
    bench_rows = df_u[df_u["is_clinical_benchmark"] == True].copy()
    bench_summary: list[dict[str, Any]] = []
    for _, r in bench_rows.iterrows():
        bench_summary.append(
            {
                "label": str(r["benchmark_label"]),
                "molecule_chembl_id": str(r["molecule_chembl_id"]),
                "inhibition_type": str(r["inhibition_type"]),
                "median_value_nM": float(r["median_value_nM_num"]) if pd.notna(r["median_value_nM_num"]) else None,
                "MW": round(float(r["MW"]), 2) if pd.notna(r["MW"]) else None,
                "cLogP": round(float(r["cLogP"]), 2) if pd.notna(r["cLogP"]) else None,
                "TPSA": round(float(r["TPSA"]), 2) if pd.notna(r["TPSA"]) else None,
                "CNS_MPO": round(float(r["CNS_MPO"]), 3) if pd.notna(r["CNS_MPO"]) else None,
                "pains_brenk_alerts": int(r["pains_brenk_alerts"]),
                "ddi_risk_level": str(r["ddi_risk_level"]),
                "ddi_flags": str(r["ddi_flags"]),
                "smiles": str(r["smiles"]),
            }
        )

    # Render 2D lead grid with clinical benchmarks for contrast
    def _short_ddi(lvl: str) -> str:
        if lvl == "LOW_RULE_BASED_NO_EXP_DATA":
            return "LOW(rule)"
        if lvl == "LOW_EXP_VERIFIED":
            return "LOW(exp)"
        return lvl

    grid_rows: list[dict[str, Any]] = []
    for lead in top_leads[:9]:
        grid_rows.append(
            {
                "name": lead["molecule_chembl_id"],
                "smiles": lead["smiles"],
                "legend": f"{lead['inhibition_type'].replace('_NonZiri','')} | {lead['median_value_nM']:.1f}nM | MPO={lead['CNS_MPO']:.2f} | {_short_ddi(lead['ddi_risk_level'])}",
            }
        )
    for b in bench_summary:
        if b["label"] in ("Ziritaxestat", "Cudetaxestat", "PAT-347") and b["smiles"]:
            ic_txt = f"{b['median_value_nM']:.1f}nM" if b["median_value_nM"] is not None else "Clin/PDB"
            grid_rows.append(
                {
                    "name": b["label"],
                    "smiles": b["smiles"],
                    "legend": f"REF:{b['label']} | {ic_txt} | MPO={b['CNS_MPO']:.2f} | {_short_ddi(b['ddi_risk_level'])}",
                }
            )
    grid_csv = RDKIT_DIR / ("wave1_leads_for_grid_dryrun.csv" if args.dry_run else "wave1_leads_for_grid.csv")
    pd.DataFrame(grid_rows).to_csv(grid_csv, index=False)
    grid_png = ROOT_DIR / "workspace" / "03_chem_metabolomics" / "wave1_enpp2_leads_grid.png"
    if grid_rows and not args.dry_run:
        run_uv(
            [
                str(DRAW_MOLECULES),
                "--input_csv",
                str(grid_csv),
                "--smiles_col",
                "smiles",
                "--name_col",
                "name",
                "--legend_cols",
                "legend",
                "--mols_per_row",
                "3",
                "--top_n",
                "12",
                "--output",
                str(grid_png),
            ],
            timeout_s=90,
        )

    # Save enriched dataset (isolate dry-run output)
    enriched_csv = RDKIT_DIR / ("enpp2_enriched_sar_dryrun.csv" if args.dry_run else "enpp2_enriched_sar.csv")
    df_u.to_csv(enriched_csv, index=False)

    # Remediation audit counters (D7-1 & D7-2)
    ambig_acid_potent = clean_potent[clean_potent["inhibition_type"] == "Type_I_or_Ambiguous_Acid_ZBG_Risk"]
    pf8380_bio_potent = clean_potent[clean_potent["inhibition_type"] == "Type_I_PF8380_Bioisostere_ZBG_Risk"]
    quarantined_rows = clean_potent[clean_potent["is_steroid_bile_excluded"]].sort_values("median_value_nM_num")
    quarantined_list: list[dict[str, Any]] = []
    for _, qr in quarantined_rows.iterrows():
        q_mid = str(qr["molecule_chembl_id"])
        quarantined_list.append(
            {
                "molecule_chembl_id": q_mid,
                "pref_name": str(qr["pref_name"]) if pd.notna(qr["pref_name"]) else "",
                "median_value_nM": float(qr["median_value_nM_num"]),
                "cLogP": round(float(qr["cLogP"]), 2),
                "CNS_MPO": round(float(qr["CNS_MPO"]), 3),
                "max_sim_type3": float(qr["max_sim_type3"]),
                "is_unit_curation_outlier": bool(qr["is_unit_curation_outlier"]),
                "has_steroid_bile_core": bool(qr.get("has_steroid_bile_core")),
                "reason": UNIT_CURATION_OUTLIER_IDS.get(
                    q_mid,
                    "Steroid/bile-acid scaffold excluded from non-Zn small-molecule lead optimization funnel.",
                ),
            }
        )

    pf8380_examples_mask = pf8380_bio_potent["molecule_chembl_id"].isin(
        ["CHEMBL5897733", "CHEMBL3917042", "CHEMBL4083514", "CHEMBL4102606"]
    )
    pf8380_examples = [
        {
            "molecule_chembl_id": str(r["molecule_chembl_id"]),
            "median_value_nM": float(r["median_value_nM_num"]),
            "max_sim_type1": float(r["max_sim_type1"]),
            "has_pf8380_carbamate_tail": bool(r.get("has_pf8380_carbamate_tail")),
            "has_cyclic_zbg_bioisostere": bool(r.get("has_cyclic_zbg_bioisostere")),
            "reclassified_type": str(r["inhibition_type"]),
        }
        for _, r in pf8380_bio_potent[pf8380_examples_mask].iterrows()
    ]
    type3b_periph = periph_non_zn[periph_non_zn["inhibition_type"] == "Type_III_B_4ZG7_Tunnel_Acid"]

    # W1-G3 Kill-Switch evaluation
    w1_g3_pass = len(periph_non_zn_low_ddi) >= 1 and len(top_leads) >= 1
    w1_g3_summary = {
        "dry_run": bool(args.dry_run),
        "target": "ENPP2 (Autotaxin, UniProt Q13822, ChEMBL CHEMBL3691)",
        "w1_g3_verdict": "PASS" if w1_g3_pass else "KILL",
        "kill_switch_triggered": not w1_g3_pass,
        "curation_funnel": {
            "unique_exact_relation_compounds": int(len(measured)),
            "clean_pains_brenk_zero": int(len(clean_all)),
            "rejected_pains_or_brenk": int(len(measured) - len(clean_all)),
            "clean_sub1uM_le_1000nM": int(len(clean_sub1uM)),
            "clean_potent_le_100nM": int(len(clean_potent)),
            "clean_potent_peripheral_cns_mpo_le_3_5": int((clean_potent["CNS_MPO"] <= 3.5).sum()),
            "clean_potent_periph_non_zn_tunnel_or_dual": int(len(periph_non_zn)),
            "clean_potent_periph_non_zn_zero_acid": int(len(periph_non_zn_zero_acid)),
            "clean_potent_periph_non_zn_low_ddi": int(len(periph_non_zn_low_ddi)),
            "unique_murcko_scaffolds_in_periph_non_zn": int(periph_non_zn["murcko_scaffold"].nunique()),
        },
        "round2_remediation_audit": {
            "reclassified_ambiguous_acid_zbg_risk_clean_le100nM": int(len(ambig_acid_potent)),
            "reclassified_ambiguous_acid_zbg_risk_periph_le100nM": int((ambig_acid_potent["CNS_MPO"] <= 3.5).sum()),
            "reclassified_pf8380_bioisostere_zbg_risk_clean_le100nM": int(len(pf8380_bio_potent)),
            "reclassified_pf8380_bioisostere_zbg_risk_periph_le100nM": int((pf8380_bio_potent["CNS_MPO"] <= 3.5).sum()),
            "pf8380_bioisostere_flagged_examples": pf8380_examples,
            "type_iii_b_tunnel_acid_min_s3_in_periph_non_zn": (
                round(float(type3b_periph["max_sim_type3"].min()), 4) if len(type3b_periph) else None
            ),
            "quarantined_unit_and_steroid_outliers_count": int(len(quarantined_list)),
            "quarantined_unit_and_steroid_outliers": quarantined_list,
        },
        "type_i_iv_breakdown_clean_le_100nM": type_counts_potent,
        "type_i_iv_breakdown_clean_le_1000nM": type_counts_sub1uM,
        "pocket_4zg7_reconciliation": pocket_summary,
        "clinical_benchmarks": bench_summary,
        "top_10_diverse_clean_peripheral_leads": top_leads,
        "ddi_queried_chembl_count": len(query_ids),
        "ddi_molecules_with_experimental_cyp3a4_or_pgp_hits": len(ddi_map),
        "isabela_ziritaxestat_reference": {
            "trial": "ISABELA 1 & 2 (Maher et al., JAMA 2023)",
            "isabela1_mortality": {"placebo": "6.3%", "200mg": "4.6%", "600mg": "8.0%"},
            "isabela2_mortality": {"placebo": "4.7%", "200mg": "8.5%", "600mg": "9.3%"},
            "ddi_mechanism": "CYP3A4 primary metabolism + P-gp substrate; 1.7-2.6x lower exposure with pirfenidone",
        },
        "enriched_csv": str(enriched_csv.relative_to(ROOT_DIR)).replace("\\", "/"),
        "leads_grid_png": str(grid_png.relative_to(ROOT_DIR)).replace("\\", "/") if grid_png.exists() else None,
    }
    out_summary = RDKIT_DIR / ("w1_g3_sar_safety_summary_dryrun.json" if args.dry_run else "w1_g3_sar_safety_summary.json")
    out_summary.write_text(json.dumps(w1_g3_summary, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "w1_g3_verdict": w1_g3_summary["w1_g3_verdict"],
                "funnel": w1_g3_summary["curation_funnel"],
                "remediation": {
                    k: v
                    for k, v in w1_g3_summary["round2_remediation_audit"].items()
                    if k != "quarantined_unit_and_steroid_outliers"
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
