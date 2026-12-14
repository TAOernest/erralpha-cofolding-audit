#!/usr/bin/env python3
"""Wave 2B Sub-Stage A1 (W2-S1b / Gate W2-G1b): Compact <=3-Ring Zero-Alert Peripheral ESRRA Bioisostere Enumeration.

Directly addresses the two HND-015 findings:
  (a) 4-ring steric pocket oversizing (362-417 Da, 15.2-19.2 A -> 35% ternary orthosteric & 4/5 binary AF-2 ejection);
  (b) n_lig = 2 vs 2 ligand-level inverse-agonist statistical ceiling.

Enumerates ~300 compact <=3-ring candidates (MW 280-350 Da, ETKDGv3/MMFF94s ensemble 3D span <=15.5 A) across 6 diverse
chemotype families (including direct compact 3-ring descendants of ESRRA_W2_03's 2-F-5-CONH2 motif and 7E2E-inspired
2-ring/3-ring scaffolds), executes official offline descriptors.py, filter_catalogs.py, standardize_physiological_ionization.py
(--ph 7.4), w2_s1b_rdkit_scorer.py (PAINS=Brenk=NIH=ZINC=0, 10-conformer ETKDGv3, stereochemistry, ECFP4 diversity),
selects 7 Tier 1 peripheral leads + 1 explicitly quarantined Tier 2 diagnostic size control, and renders
workspace/03_chem_metabolomics/w2_s1b_compact_3ring_grid.png via draw_molecules.py.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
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
CM_DIR: Path = ROOT_DIR / "workspace" / "03_chem_metabolomics"
OUT_BASE: Path = CM_DIR / "raw_audit" / "wave2_s1b"
ENUM_DIR: Path = OUT_BASE / "enumeration"
LOCK_DIR: Path = OUT_BASE / "_locks"
GRID_PNG: Path = CM_DIR / "w2_s1b_compact_3ring_grid.png"
INV_GRID_PNG: Path = OUT_BASE / "w2_s1b_controls_panel_grid.png"
SURVEY_JSON: Path = OUT_BASE / "w2_s1b_inverse_agonist_survey.json"

DESCRIPTORS_SCRIPT: Path = Path(os.environ.get("SCIENTIFIC_PLUGINS_DIR", str(Path.home() / ".gemini" / "config" / "plugins"))) / "chemistry/skills/cheminformatics_core/scripts/descriptors.py"
FILTER_CATALOGS: Path = Path(os.environ.get("SCIENTIFIC_PLUGINS_DIR", str(Path.home() / ".gemini" / "config" / "plugins"))) / "chemistry/skills/cheminformatics_core/scripts/filter_catalogs.py"
PH74_SCRIPT: Path = Path(os.environ.get("SCIENTIFIC_PLUGINS_DIR", str(Path.home() / ".gemini" / "config" / "plugins"))) / "chemistry/skills/cheminformatics_core/scripts/standardize_physiological_ionization.py"
DRAW_MOLECULES: Path = Path(os.environ.get("SCIENTIFIC_PLUGINS_DIR", str(Path.home() / ".gemini" / "config" / "plugins"))) / "chemistry/skills/rdkit_general/scripts/draw_molecules.py"
RDKIT_SCORER: Path = CM_DIR / "w2_s1b_rdkit_scorer.py"


def run_uv_offline(cmd_args: list[str], timeout_s: int = 180, log_path: Path | None = None) -> subprocess.CompletedProcess[str]:
    """Execute an official skill script offline with isolated POLITE_HTTP_LOCK_DIR."""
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


def verified_benchmark_and_negative_controls() -> list[dict[str, Any]]:
    """Return the verified 3 positive benchmarks + 5 crystal/literature ERRalpha inverse-agonist controls."""
    return [
        {
            "compound_id": "REF_SLU_PP_332",
            "display_name": "(E)-SLU-PP-332",
            "bioisostere_family": "POSITIVE_BENCHMARK_AGONIST_1",
            "control_group": "agonist_positive_reference",
            "reused_from_hnd015": True,
            "pubchem_cid": 5338394,
            "mislabeled_z_isomer_cid_excluded": 5404083,
            "chembl_id": None,
            "pdb_id": None,
            "rcsb_ccd_id": None,
            "expected_stereochemistry": "(E)-acylhydrazone (RDKit STEREOE; excl. folded (Z) CID 5404083)",
            "provenance_pmid": "36988910",
            "citations": ["Billon C et al., ACS Chem Biol 2023 (PMID: 36988910)"],
            "design_rationale": "Active extended (E)-SLU-PP-332 positive benchmark agonist (ERRa EC50 ~98 nM, acylhydrazone Brenk=1, CNS_MPO=4.69).",
            "smiles": "O=C(N/N=C/c1ccc2ccccc2c1)c1ccc(O)cc1",
        },
        {
            "compound_id": "REF_SLU_PP_915",
            "display_name": "SLU-PP-915",
            "bioisostere_family": "POSITIVE_BENCHMARK_AGONIST_2_2026_ANTICOLLISION",
            "control_group": "agonist_positive_reference",
            "reused_from_hnd015": True,
            "pubchem_cid": 142532359,
            "mislabeled_z_isomer_cid_excluded": None,
            "chembl_id": None,
            "pdb_id": None,
            "rcsb_ccd_id": None,
            "expected_stereochemistry": "Achiral / no E/Z double bonds",
            "provenance_pmid": "37421886; 41421047",
            "citations": [
                "Hampton CS et al., Eur J Med Chem 2023 (PMID: 37421886)",
                "Billon C et al., J Pharmacol Exp Ther Jan 2026 (PMID: 41421047)",
            ],
            "design_rationale": "Orally active non-hydrazone pan-ERR agonist (ERRa 414 nM / ERRg 378 nM; phenylboronic acid Brenk=1, CNS_MPO=4.92).",
            "smiles": "O=C(Nc1ccccc1F)c1ccc(-c2cccc(B(O)O)c2)s1",
        },
        {
            "compound_id": "REF_DS45500853_7E2E",
            "display_name": "DS45500853 (7E2E Crystal Agonist)",
            "bioisostere_family": "POSITIVE_BENCHMARK_AGONIST_3_CRYSTAL_7E2E",
            "control_group": "agonist_positive_reference",
            "reused_from_hnd015": False,
            "pubchem_cid": 155926635,
            "mislabeled_z_isomer_cid_excluded": None,
            "chembl_id": "CHEMBL4798460_deschloro_7E2E_HVO",
            "pdb_id": "7E2E",
            "rcsb_ccd_id": "HVO",
            "expected_stereochemistry": "Achiral / no E/Z double bonds",
            "provenance_pmid": "34055231",
            "citations": ["Shinozuka T et al., ACS Med Chem Lett 2021 (PMID: 34055231; PDB 7E2E, 2.70 A)"],
            "design_rationale": "Sole human ESRRA LBD + PGC-1a X-ray agonist co-crystal in RCSB PDB (7E2E, 2.70 A; Phe328 chi1=-177.99 deg trans-open, Phe495-Phe510=3.624 A active docked H12; crystal span 11.19 A, MW 284.35 Da).",
            "smiles": "CC(=O)c1ccc(Oc2ccc(O)c(C(C)(C)C)c2)cc1",
        },
        {
            "compound_id": "NEG_5FB_3K6P",
            "display_name": "5FB (3K6P Inverse Agonist)",
            "bioisostere_family": "NEGATIVE_CONTROL_INVERSE_AGONIST_1_CRYSTAL_3K6P",
            "control_group": "inverse_agonist_negative_control",
            "reused_from_hnd015": True,
            "pubchem_cid": None,
            "mislabeled_z_isomer_cid_excluded": None,
            "chembl_id": None,
            "pdb_id": "3K6P",
            "rcsb_ccd_id": "5FB",
            "expected_stereochemistry": "(5R)-thiazolidinedione (crystal 3K6P)",
            "provenance_pmid": "21218783",
            "citations": ["Patch RJ et al., J Med Chem 2011 (PMID: 21218783; PDB 3K6P, 1.996 A)"],
            "design_rationale": "Crystal 3K6P (1.996 A) diaryl-ether (5R)-TZD inverse agonist (Phe328 chi1=-162.87 deg, Phe495-Phe510=10.991 A H12 unfolded, crystal span 15.16 A).",
            "smiles": "COc1cc(C[C@H]2SC(=O)NC2=O)ccc1Oc1ccc(C#N)cc1C(F)(F)F",
        },
        {
            "compound_id": "NEG_XCT790",
            "display_name": "XCT790",
            "bioisostere_family": "NEGATIVE_CONTROL_INVERSE_AGONIST_2_CANONICAL",
            "control_group": "inverse_agonist_negative_control",
            "reused_from_hnd015": True,
            "pubchem_cid": 6918788,
            "mislabeled_z_isomer_cid_excluded": None,
            "chembl_id": "CHEMBL189753",
            "pdb_id": None,
            "rcsb_ccd_id": None,
            "expected_stereochemistry": "(E)-cyanoacrylamide",
            "provenance_pmid": "15509154",
            "citations": ["Busch BB et al., J Med Chem 2004 (PMID: 15509154; IC50 270-370 nM)"],
            "design_rationale": "Canonical thiadiazole-cyanoacrylamide ERRalpha inverse agonist (5/5 unfolded H12 in HND-015 binary ablation).",
            "smiles": "COc1cc(/C=C(\\C#N)C(=O)Nc2nnc(C(F)(F)F)s2)ccc1OCc1ccc(C(F)(F)F)cc1C(F)(F)F",
        },
        {
            "compound_id": "NEG_2PJL_047",
            "display_name": "Cmpd 1a (2PJL Crystal Inverse Agonist)",
            "bioisostere_family": "NEGATIVE_CONTROL_INVERSE_AGONIST_3_CRYSTAL_2PJL",
            "control_group": "inverse_agonist_negative_control",
            "reused_from_hnd015": False,
            "pubchem_cid": 16122612,
            "mislabeled_z_isomer_cid_excluded": None,
            "chembl_id": "CHEMBL478524",
            "pdb_id": "2PJL",
            "rcsb_ccd_id": "047",
            "expected_stereochemistry": "Achiral / no E/Z double bonds (crystal 2PJL)",
            "provenance_pmid": "17556356",
            "citations": ["Kallen J et al., J Biol Chem 2007 (PMID: 17556356; PDB 2PJL, 2.30 A; FRET IC50=190 nM)"],
            "design_rationale": "Crystal 2PJL (2.30 A) cyclohexylmethyl-(1-p-tolyl-1H-indol-3-ylmethyl)-amine inverse agonist (Phe328 chi1=-168.14 deg, Phe495-Phe510=13.299 A H12 unfolded; compact MW 332.48 Da, crystal span 13.01 A eliminating size confounding).",
            "smiles": "Cc1ccc(-n2cc(CNCC3CCCCC3)c3ccccc32)cc1",
        },
        {
            "compound_id": "NEG_C29_PATCH2011",
            "display_name": "Compound 29 / C29 (Patch 2011)",
            "bioisostere_family": "NEGATIVE_CONTROL_INVERSE_AGONIST_4_DIARYLETHER_TZD",
            "control_group": "inverse_agonist_negative_control",
            "reused_from_hnd015": False,
            "pubchem_cid": 46916268,
            "mislabeled_z_isomer_cid_excluded": None,
            "chembl_id": "CHEMBL1671971",
            "pdb_id": "3K6P_parent_C29",
            "rcsb_ccd_id": None,
            "expected_stereochemistry": "(5Z)-benzylidene-2,4-thiazolidinedione",
            "provenance_pmid": "21218783",
            "citations": ["Patch RJ et al., J Med Chem 2011 (PMID: 21218783; TR-FRET LBD IC50=40 nM, Compound 29)"],
            "design_rationale": "Canonical diaryl-ether (5Z)-TZD ERRalpha inverse agonist Compound 29 (IC50=40 nM recombinant His6-ERRalpha LBD TR-FRET; reversible-covalent Cys325 parent of 5FB).",
            "smiles": "COc1cc(/C=C2\\SC(=O)NC2=O)ccc1Oc1ccc(C#N)cc1C(F)(F)F",
        },
        {
            "compound_id": "NEG_PATCH2017_39",
            "display_name": "Indazole-TZD Cmpd 39 (Patch 2017)",
            "bioisostere_family": "NEGATIVE_CONTROL_INVERSE_AGONIST_5_INDAZOLE_TZD",
            "control_group": "inverse_agonist_negative_control",
            "reused_from_hnd015": False,
            "pubchem_cid": 58530436,
            "mislabeled_z_isomer_cid_excluded": None,
            "chembl_id": "CHEMBL4170306",
            "pdb_id": None,
            "rcsb_ccd_id": None,
            "expected_stereochemistry": "(5Z, 2S)-indazole N-alkyl-thiazolidinedione",
            "provenance_pmid": "28735214",
            "citations": ["Patch RJ et al., Eur J Med Chem 2017 (PMID: 28735214; TR-FRET LBD IC50=5.0 nM, Compound 39)"],
            "design_rationale": "Highest-potency cell-free recombinant His6-ERRalpha LBD TR-FRET inverse agonist in ChEMBL3429 indazole series (IC50=5.0 nM SRC-2 displacement; distinct indazole-benzyl scaffold from diaryl ethers & XCT790).",
            "smiles": "CN1CCC[C@H]1CN1C(=O)S/C(=C\\c2ccc3c(cnn3Cc3ccc(Cl)cc3C(F)(F)F)c2)C1=O",
        },
    ]


def build_compact_3ring_library() -> list[dict[str, Any]]:
    """Enumerate ~310 strictly <=3-ring compact (MW 280-350 Da, <=15.5 A) zero-alert ESRRA bioisostere candidates."""
    rows: list[dict[str, Any]] = []
    for c in verified_benchmark_and_negative_controls():
        rows.append(
            {
                "compound_id": c["compound_id"],
                "display_name": c["display_name"],
                "bioisostere_family": c["bioisostere_family"],
                "ar1_core": "CONTROL",
                "polar_anchor": "CONTROL",
                "w2_03_descendant": False,
                "design_rationale": c["design_rationale"],
                "smiles": c["smiles"],
                "is_control": True,
                "control_group": c["control_group"],
            }
        )

    idx = 0

    def _add(
        fam: str,
        disp: str,
        ar1: str,
        anchor: str,
        smi: str,
        rat: str,
        is_w203_desc: bool = False,
    ) -> None:
        nonlocal idx
        idx += 1
        rows.append(
            {
                "compound_id": f"W2B_{fam.split('_')[0]}_{idx:03d}",
                "display_name": disp,
                "bioisostere_family": fam,
                "ar1_core": ar1,
                "polar_anchor": anchor,
                "w2_03_descendant": is_w203_desc,
                "design_rationale": rat,
                "smiles": smi,
                "is_control": False,
                "control_group": "in_silico_compact_3ring_candidate",
            }
        )

    # =========================================================================
    # FAMILY C1: Direct Compact 3-Ring Descendants of ESRRA_W2_03 (2-F-5-CONH2 motif) & SLU-PP-915
    # Engineered specifically for MW 280-350 Da, <=3 rings, HBD 3-4, TPSA 95-130 A^2 -> CNS_MPO <= 3.5
    # =========================================================================
    c1_w203_direct: list[tuple[str, str, str, str]] = [
        # (name, ar1_core, anchor, smiles)
        ("2F5CONH2_5HO_6Cl_indole_2_amide", "5HO_6Cl_indole_2_amide", "2F_5CONH2_anilide", "NC(=O)c1ccc(F)c(NC(=O)c2cc3cc(O)c(Cl)cc3[nH]2)c1"),
        ("2F5CONH2_5HO_4Cl_indole_2_amide", "5HO_4Cl_indole_2_amide", "2F_5CONH2_anilide", "NC(=O)c1ccc(F)c(NC(=O)c2cc3c(Cl)c(O)ccc3[nH]2)c1"),
        ("2F5CONH2_5HO_3Me_indole_2_amide", "5HO_3Me_indole_2_amide", "2F_5CONH2_anilide", "Cc2c(C(=O)Nc1cc(C(N)=O)ccc1F)[nH]c3ccc(O)cc23"),
        ("2F5CONH2_4Cl_5HO_indole_2_amide", "5HO_indole_2_amide", "2F_4Cl_5CONH2_anilide", "NC(=O)c1cc(NC(=O)c2cc3cc(O)ccc3[nH]2)c(F)cc1Cl"),
        ("2F5CONH2_6HO_2naphthyl_urea", "6HO_2naphthyl_urea", "2F_5CONH2_anilide", "NC(=O)c1ccc(F)c(NC(=O)Nc2ccc3cc(O)ccc3c2)c1"),
        ("2F5CONH2_6F_2naphthyl_urea", "6F_2naphthyl_urea", "2F_5CONH2_anilide", "NC(=O)c1ccc(F)c(NC(=O)Nc2ccc3cc(F)ccc3c2)c1"),
        ("2F5CONH2_5F_benzothiophen_2_urea", "5F_benzothiophen_2_urea", "2F_5CONH2_anilide", "NC(=O)c1ccc(F)c(NC(=O)Nc2cc3cc(F)ccc3s2)c1"),
        ("2F5CONH2_5HO_benzothiophen_2_urea", "5HO_benzothiophen_2_urea", "2F_5CONH2_anilide", "NC(=O)c1ccc(F)c(NC(=O)Nc2cc3cc(O)ccc3s2)c1"),
        ("2F5CONH2_pyrrole_2_amide_3HO_Ph", "pyrrole_2_amide_3HO_Ph", "2F_5CONH2_anilide", "NC(=O)c1ccc(F)c(NC(=O)c2ccc(-c3cccc(O)c3)[nH]2)c1"),
        ("2F5CONH2_pyrrole_2_amide_4HO_Ph", "pyrrole_2_amide_4HO_Ph", "2F_5CONH2_anilide", "NC(=O)c1ccc(F)c(NC(=O)c2ccc(-c3ccc(O)cc3)[nH]2)c1"),
        ("2F5CONH2_pyrrole_2_amide_3F_Ph", "pyrrole_2_amide_3F_Ph", "2F_5CONH2_anilide", "NC(=O)c1ccc(F)c(NC(=O)c2ccc(-c3cccc(F)c3)[nH]2)c1"),
        ("2F5CONH2_pyrrole_2_amide_4Me_Ph", "pyrrole_2_amide_4Me_Ph", "2F_5CONH2_anilide", "Cc3ccc(-c2ccc(C(=O)Nc1cc(C(N)=O)ccc1F)[nH]2)cc3"),
        ("2F5CONH2_thiophene_2_amide_5Me_pyrazol4", "thiophene_2_amide_5Me_pyrazol4", "2F_5CONH2_anilide", "Cc3n[nH]cc3-c2ccc(C(=O)Nc1cc(C(N)=O)ccc1F)s2"),
        ("2F5CONH2_thiophene_2_amide_3HO_Ph_desF", "thiophene_2_amide_3HO_Ph", "3CONH2_anilide", "NC(=O)c1cccc(NC(=O)c2ccc(-c3cccc(O)c3)s2)c1"),
        ("2F5CONH2_furan_2_amide_3Me_Ph", "furan_2_amide_3Me_Ph", "2F_5CONH2_anilide", "Cc3cccc(-c2ccc(C(=O)Nc1cc(C(N)=O)ccc1F)o2)c3"),
        ("2F5CONH2_furan_2_amide_3F_Ph", "furan_2_amide_3F_Ph", "2F_5CONH2_anilide", "Fc3cccc(-c2ccc(C(=O)Nc1cc(C(N)=O)ccc1F)o2)c3"),
        ("2F5CONH2_furan_2_amide_3HO_Ph", "furan_2_amide_3HO_Ph", "2F_5CONH2_anilide", "NC(=O)c1ccc(F)c(NC(=O)c2ccc(-c3cccc(O)c3)o2)c1"),
        ("2F5CONH2_6HO_1Cl_2naphthamide", "6HO_1Cl_2naphthamide", "2F_5CONH2_anilide", "NC(=O)c1ccc(F)c(NC(=O)c2ccc3cc(O)ccc3c2Cl)c1"),
        ("2F5COOH_5HO_6Cl_indole_2_amide", "5HO_6Cl_indole_2_amide", "2F_5COOH_anilide", "O=C(O)c1ccc(F)c(NC(=O)c2cc3cc(O)c(Cl)cc3[nH]2)c1"),
        ("2F5COOH_6HO_2naphthyl_urea", "6HO_2naphthyl_urea", "2F_5COOH_anilide", "O=C(O)c1ccc(F)c(NC(=O)Nc2ccc3cc(O)ccc3c2)c1"),
        ("2F5COOH_thiophene_2_amide_3HO_Ph_furan", "furan_2_amide_3HO_4Me_Ph", "2F_5COOH_anilide", "Cc3cc(-c2ccc(C(=O)Nc1cc(C(=O)O)ccc1F)o2)ccc3O"),
        ("2F5CONH2_5SO2NH2_indole_2_amide", "5SO2NH2_indole_2_amide", "2F_anilide", "NS(=O)(=O)c2ccc3[nH]c(C(=O)Nc1ccccc1F)cc3c2"),
        ("2F5CONH2_3tBu_4OH_phenoxy_direct", "3tBu_4OH_phenoxy", "2F_5CONH2_phenyl", "CC(C)(C)c1cc(Oc2cc(C(N)=O)ccc2F)ccc1O"),
        ("2F5CONH2_3tBu_4OH_phenyl_urea", "3tBu_4OH_phenyl_urea", "2F_5CONH2_anilide", "CC(C)(C)c1cc(NC(=O)Nc2cc(C(N)=O)ccc2F)ccc1O"),
        ("2F5CONH2_3OH_4tBu_phenyl_urea", "3OH_4tBu_phenyl_urea", "2F_5CONH2_anilide", "CC(C)(C)c1ccc(NC(=O)Nc2cc(C(N)=O)ccc2F)cc1O"),
        ("2F5CONH2_3OH_5tBu_phenyl_urea", "3OH_5tBu_phenyl_urea", "2F_5CONH2_anilide", "CC(C)(C)c1cc(O)cc(NC(=O)Nc2cc(C(N)=O)ccc2F)c1"),
        # High-TPSA neutral 2-F-5-CONH2 compact 3-ring pyrazole / oxadiazole / isoxazole / urea descendants (TPSA>=92, CNS_MPO<=3.45!)
        ("2F5CONH2_pyrazole_3Cl_4OH_Ph", "1H_pyrazole_3Cl_4OH_Ph", "2F_5CONH2_phenyl", "NC(=O)c1ccc(F)c(-c2cc(-c3ccc(O)c(Cl)c3)[nH]n2)c1"),
        ("2F5CONH2_pyrazole_3Cl_24diOH_Ph", "1H_pyrazole_5Cl_24diOH_Ph", "2F_5CONH2_phenyl", "NC(=O)c1ccc(F)c(-c2cc(-c3cc(Cl)c(O)cc3O)[nH]n2)c1"),
        ("2F5CONH2_pyrazole_4iPr_2OH_Ph", "1H_pyrazole_4iPr_Ph", "2F_4HO_5CONH2_phenyl", "CC(C)c3ccc(-c2cc(-c1cc(C(N)=O)c(O)cc1F)[nH]n2)cc3"),
        ("2F5CONH2_isoxazole_5Cl_24diOH_Ph", "isoxazole_5Cl_24diOH_Ph", "2F_5CONH2_phenyl", "NC(=O)c1ccc(F)c(-c2cc(-c3cc(Cl)c(O)cc3O)on2)c1"),
        ("2F5CONH2_134oxad_3Cl_4OH_Ph", "134_oxadiazole_3Cl_4OH_Ph", "2F_5CONH2_phenyl", "NC(=O)c1ccc(F)c(-c2nnc(-c3ccc(O)c(Cl)c3)o2)c1"),
        ("2F5CONH2_124oxad_5Cl_24diOH_Ph", "124_oxadiazole_5Cl_24diOH_Ph", "2F_5CONH2_phenyl", "NC(=O)c1ccc(F)c(-c2noc(-c3cc(Cl)c(O)cc3O)n2)c1"),
        ("2F5CONH2_urea_3Cl_5Me_4OH_Ph", "3Cl_5Me_4OH_phenyl_urea", "2F_5CONH2_anilide", "Cc1cc(NC(=O)Nc2cc(C(N)=O)ccc2F)cc(Cl)c1O"),
        ("2F5CONH2_urea_3iPr_4OH_Ph", "3iPr_4OH_phenyl_urea", "2F_5CONH2_anilide", "CC(C)c1cc(NC(=O)Nc2cc(C(N)=O)ccc2F)ccc1O"),
        ("2F5CONH2_5F_benzothiophen_4HO_amide", "5F_benzothiophen_2_amide", "2F_4HO_5CONH2_anilide", "NC(=O)c1cc(NC(=O)c2cc3cc(F)ccc3s2)c(F)cc1O"),
        ("2F5CONH2_benzothiophen_4HO_amide", "benzothiophen_2_amide", "2F_4HO_5CONH2_anilide", "NC(=O)c1cc(NC(=O)c2cc3ccccc3s2)c(F)cc1O"),
        ("2F5CONH2_6F_2naphthyl_4HO_amide", "6F_2naphthyl_amide", "2F_4HO_5CONH2_anilide", "NC(=O)c1cc(NC(=O)c2ccc3cc(F)ccc3c2)c(F)cc1O"),
        # Exact 2-F-5-CONH2 compact 3-ring neutral high-TPSA (110-122 A^2, CNS_MPO ~3.1-3.35, MW 341-343 Da) leads
        ("2F5CONH2_pyrazole_35diMe_24diOH_Ph", "1H_pyrazole_35diMe_24diOH_Ph", "2F_5CONH2_phenyl", "Cc3c(O)c(C)c(O)c(-c2cc(-c1cc(C(N)=O)ccc1F)[nH]n2)c3"),
        ("2F5CONH2_isoxazole_35diMe_24diOH_Ph", "isoxazole_35diMe_24diOH_Ph", "2F_5CONH2_phenyl", "Cc3c(O)c(C)c(O)c(-c2cc(-c1cc(C(N)=O)ccc1F)on2)c3"),
        ("2F5CONH2_134oxad_35diMe_24diOH_Ph", "134_oxadiazole_35diMe_24diOH_Ph", "2F_5CONH2_phenyl", "Cc3c(O)c(C)c(O)c(-c2nnc(-c1cc(C(N)=O)ccc1F)o2)c3"),
        ("2F5CONH2_124oxad_35diMe_24diOH_Ph", "124_oxadiazole_35diMe_24diOH_Ph", "2F_5CONH2_phenyl", "Cc3c(O)c(C)c(O)c(-c2noc(-c1cc(C(N)=O)ccc1F)n2)c3"),
        ("2F5CONH2_pyrazole_4Et_24diOH_Ph", "1H_pyrazole_5Et_24diOH_Ph", "2F_5CONH2_phenyl", "CCc3cc(-c2cc(-c1cc(C(N)=O)ccc1F)[nH]n2)c(O)cc3O"),
        ("2F5CONH2_isoxazole_4Et_24diOH_Ph", "isoxazole_5Et_24diOH_Ph", "2F_5CONH2_phenyl", "CCc3cc(-c2cc(-c1cc(C(N)=O)ccc1F)on2)c(O)cc3O"),
        ("2F5CONH2_pyrrole_5Cl_24diOH_Ph", "1H_pyrrole_5Cl_24diOH_Ph", "2F_5CONH2_phenyl", "NC(=O)c1ccc(F)c(-c2ccc(-c3cc(Cl)c(O)cc3O)[nH]2)c1"),
        ("2F5CONH2_pyrrole_35diMe_24diOH_Ph", "1H_pyrrole_35diMe_24diOH_Ph", "2F_5CONH2_phenyl", "Cc3c(O)c(C)c(O)c(-c2ccc(-c1cc(C(N)=O)ccc1F)[nH]2)c3"),
        ("2F5CONH2_pyrrole_5Et_24diOH_Ph", "1H_pyrrole_5Et_24diOH_Ph", "2F_5CONH2_phenyl", "CCc3cc(-c2ccc(-c1cc(C(N)=O)ccc1F)[nH]2)c(O)cc3O"),
    ]
    for nm, a1, anch, smi in c1_w203_direct:
        _add(
            "C1_W203_2F5CONH2_DESCENDANT",
            f"C1_{nm}",
            a1,
            anch,
            smi,
            "Compact <=3-ring miniaturized descendant of ESRRA_W2_03 retaining the 2-F-5-CONH2/COOH selectivity motif while compressing MW to <=350 Da and 3D span to <=15.5 A",
            is_w203_desc=True,
        )

    # C1b: Compact 3-ring SLU-PP-915 non-boronic thiophene/furan/pyrrole carboxamides (for Tier 1 AND Tier 2 diagnostic size control)
    c1_slu915_compact: list[tuple[str, str, str, str]] = [
        ("2F4HO_thiophene_3F4HO_Ph", "thiophene_2F_4HO_anilide", "3F_4HO_phenyl", "Oc1ccc(F)c(NC(=O)c2ccc(-c3ccc(O)c(F)c3)s2)c1"),
        ("2F4HO_thiophene_3Cl4HO_Ph", "thiophene_2F_4HO_anilide", "3Cl_4HO_phenyl", "Oc1ccc(F)c(NC(=O)c2ccc(-c3ccc(O)c(Cl)c3)s2)c1"),
        ("2F4HO_thiophene_3HO4Me_Ph", "thiophene_2F_4HO_anilide", "3HO_4Me_phenyl", "Cc3ccc(O)cc3-c2ccc(C(=O)Nc1cc(O)ccc1F)s2"),
        ("2F4HO_thiophene_3HO_Ph", "thiophene_2F_4HO_anilide", "3HO_phenyl", "Oc1ccc(F)c(NC(=O)c2ccc(-c3cccc(O)c3)s2)c1"),
        ("2F_thiophene_3COOH_Ph", "thiophene_2F_anilide", "3COOH_phenyl", "O=C(O)c3cccc(-c2ccc(C(=O)Nc1ccccc1F)s2)c3"),
        ("2F_thiophene_3CONH2_Ph", "thiophene_2F_anilide", "3CONH2_phenyl", "NC(=O)c3cccc(-c2ccc(C(=O)Nc1ccccc1F)s2)c3"),
        ("2F_thiophene_3HO_Ph", "thiophene_2F_anilide", "3HO_phenyl_size_ctrl", "Oc3cccc(-c2ccc(C(=O)Nc1ccccc1F)s2)c3"),
        ("2F_furan_3F4HO_Ph", "furan_2F_anilide", "3F_4HO_phenyl_size_ctrl", "Oc3ccc(-c2ccc(C(=O)Nc1ccccc1F)o2)cc3F"),
        ("2F_pyrrole_3COOH_4HO_Ph", "pyrrole_2F_anilide", "p_salicylic_acid", "O=C(O)c3cc(-c2ccc(C(=O)Nc1ccccc1F)[nH]2)ccc3O"),
        ("2F_pyrrole_3CONH2_4HO_Ph", "pyrrole_2F_anilide", "p_salicylamide", "NC(=O)c3cc(-c2ccc(C(=O)Nc1ccccc1F)[nH]2)ccc3O"),
        ("2F_pyrrole_3SO2NH2_Ph", "pyrrole_2F_anilide", "3_sulfamoylphenyl", "NS(=O)(=O)c3cccc(-c2ccc(C(=O)Nc1ccccc1F)[nH]2)c3"),
        ("2F4Me_pyrrole_3COOH_4HO_Ph", "pyrrole_2F_4Me_anilide", "p_salicylic_acid", "Cc1ccc(F)c(NC(=O)c2ccc(-c3ccc(O)c(C(=O)O)c3)[nH]2)c1"),
        ("2F4Me_pyrrole_3CONH2_4HO_Ph", "pyrrole_2F_4Me_anilide", "p_salicylamide", "Cc1ccc(F)c(NC(=O)c2ccc(-c3ccc(O)c(C(N)=O)c3)[nH]2)c1"),
        ("2F4Cl_furan_3COOH_4HO_Ph", "furan_2F_4Cl_anilide", "p_salicylic_acid", "O=C(O)c3cc(-c2ccc(C(=O)Nc1cc(Cl)ccc1F)o2)ccc3O"),
        ("2F4HO_pyrrole_3Cl4HO_Ph", "pyrrole_2F_4HO_anilide", "3Cl_4HO_phenyl", "Oc1ccc(F)c(NC(=O)c2ccc(-c3ccc(O)c(Cl)c3)[nH]2)c1"),
    ]
    for nm, a1, anch, smi in c1_slu915_compact:
        _add(
            "C1_SLU915_COMPACT_AMIDE",
            f"C1S_{nm}",
            a1,
            anch,
            smi,
            "Compact 3-ring non-boronic SLU-PP-915 bioisostere replacing phenylboronic acid with zero-alert peripheral anchor",
            is_w203_desc=False,
        )

    # =========================================================================
    # FAMILY C2: Compact Bicyclic Amide / Urea / Sulfonamide (2 + 1 = 3 rings, direct SLU-PP-332 replacements)
    # =========================================================================
    c2_bicycles: list[tuple[str, str]] = [
        ("2_naphthyl", "c1ccc2cc({L})ccc2c1"),
        ("6F_2_naphthyl", "Fc1ccc2cc({L})ccc2c1"),
        ("6Cl_2_naphthyl", "Clc1ccc2cc({L})ccc2c1"),
        ("benzothiophen_2yl", "c1ccc2sc({L})cc2c1"),
        ("5F_benzothiophen_2yl", "Fc1ccc2sc({L})cc2c1"),
        ("5Cl_1H_indol_2yl", "Clc1ccc2[nH]c({L})cc2c1"),
        ("5F_1H_indol_2yl", "Fc1ccc2[nH]c({L})cc2c1"),
        ("5Me_1H_indol_2yl", "Cc1ccc2[nH]c({L})cc2c1"),
    ]
    c2_linkers_and_tails: list[tuple[str, str, str]] = [
        ("amide_p_salicylic_acid", "C(=O)Nc3ccc(O)c(C(=O)O)c3", "p_salicylic_acid"),
        ("amide_m_hydroxy_benzoic", "C(=O)Nc3cc(O)cc(C(=O)O)c3", "m_hydroxy_benzoic_acid"),
        ("amide_p_salicylamide", "C(=O)Nc3ccc(O)c(C(N)=O)c3", "p_salicylamide"),
        ("amide_35diOH_4CONH2", "C(=O)Nc3cc(O)c(C(N)=O)c(O)c3", "35_diOH_4CONH2_Ph"),
        ("amide_35diOH_4COOH", "C(=O)Nc3cc(O)c(C(=O)O)c(O)c3", "35_diOH_4COOH_Ph"),
        ("amide_p_sulfamoyl_phenol", "C(=O)Nc3ccc(O)c(S(N)(=O)=O)c3", "p_sulfamoyl_phenol"),
        ("amide_p_sulfamoyl_phenyl", "C(=O)Nc3ccc(S(N)(=O)=O)cc3", "p_sulfamoyl_phenyl"),
        ("amide_35_diOH_benzamide", "C(=O)Nc3cc(O)cc(O)c3", "35_diOH_phenyl"),
        ("urea_p_salicylic_acid", "NC(=O)Nc3ccc(O)c(C(=O)O)c3", "p_salicylic_acid"),
        ("urea_p_salicylamide", "NC(=O)Nc3ccc(O)c(C(N)=O)c3", "p_salicylamide"),
        ("urea_35diOH_4COOH", "NC(=O)Nc3cc(O)c(C(=O)O)c(O)c3", "35_diOH_4COOH_Ph"),
        ("urea_35diOH_4CONH2", "NC(=O)Nc3cc(O)c(C(N)=O)c(O)c3", "35_diOH_4CONH2_Ph"),
        ("urea_m_OH_phenyl", "NC(=O)Nc3cccc(O)c3", "m_OH_phenyl"),
        ("urea_3F_4OH_phenyl", "NC(=O)Nc3ccc(O)c(F)c3", "3F_4OH_phenyl"),
        ("urea_p_sulfamoyl_phenyl", "NC(=O)Nc3ccc(S(N)(=O)=O)cc3", "p_sulfamoyl_phenyl"),
        ("sulfonamide_p_salicylic_acid", "S(=O)(=O)Nc3ccc(O)c(C(=O)O)c3", "p_salicylic_acid"),
        ("sulfonamide_p_salicylamide", "S(=O)(=O)Nc3ccc(O)c(C(N)=O)c3", "p_salicylamide"),
        ("amide_p_OH_size_ctrl", "C(=O)Nc3ccc(O)cc3", "p_OH_size_ctrl"),
    ]
    for b_name, b_tpl in c2_bicycles:
        for lt_name, lt_smi, anch_name in c2_linkers_and_tails:
            if ("urea" in lt_name or "sulfonamide" in lt_name) and "indol" in b_name:
                continue
            smi = b_tpl.replace("{L}", lt_smi)
            _add(
                "C2_BICYCLIC_AMIDE_UREA",
                f"C2_{b_name}_{lt_name}",
                b_name,
                anch_name,
                smi,
                "Compact 3-ring (2+1) bicyclic amide/urea/sulfonamide acylhydrazone bioisostere matching (E)-SLU-PP-332 (<=15.0 A)",
                is_w203_desc=False,
            )

    # =========================================================================
    # FAMILY C3: Monocyclic Hydrophobic Head + 1,3,4- or 1,2,4-Oxadiazole + High-TPSA/HBD Polar Anchor (1+1+1 = 3 rings!)
    # =========================================================================
    mono_heads: list[tuple[str, str]] = [
        ("4tBu_Ph", "CC(C)(C)c1ccc(-{M})cc1"),
        ("4iPr_Ph", "CC(C)c1ccc(-{M})cc1"),
        ("4Cl_3Me_Ph", "Cc1cc(-{M})ccc1Cl"),
        ("34_diCl_Ph", "Clc1ccc(-{M})cc1Cl"),
        ("4Cl_3F_Ph", "Fc1cc(-{M})ccc1Cl"),
        ("4CF3_Ph", "FC(F)(F)c1ccc(-{M})cc1"),
    ]
    clean_mono_anchors: list[tuple[str, str]] = [
        ("p_salicylic_acid", "c4ccc(O)c(C(=O)O)c4"),
        ("m_hydroxy_benzoic", "c4cc(O)cc(C(=O)O)c4"),
        ("p_sulfamoyl_phenol", "c4ccc(O)c(S(N)(=O)=O)c4"),
        ("m_sulfamoyl_phenol", "c4cc(O)cc(S(N)(=O)=O)c4"),
        ("24_diOH_5COOH_Ph", "c4cc(C(=O)O)c(O)cc4O"),
        ("24_diOH_5CONH2_Ph", "c4cc(C(N)=O)c(O)cc4O"),
        ("p_salicylamide", "c4ccc(O)c(C(N)=O)c4"),
        ("35_diOH_Ph", "c4cc(O)cc(O)c4"),
        ("p_OH_size_ctrl", "c4ccc(O)cc4"),
    ]
    for ox_name, ox_tpl in [
        ("134_oxadiazole", "c3nnc(-{A})o3"),
        ("124_oxadiazole", "c3noc(-{A})n3"),
    ]:
        for h_name, h_tpl in mono_heads:
            for a_name, a_smi in clean_mono_anchors[:7]:
                mid = ox_tpl.replace("{A}", a_smi)
                smi = h_tpl.replace("-{M}", f"-{mid}")
                _add(
                    "C3_MONOCYCLIC_OXADIAZOLE",
                    f"C3_{ox_name}_{h_name}_{a_name}",
                    f"{ox_name}_{h_name}",
                    a_name,
                    smi,
                    "Compact 3-ring (1+1+1) monocyclic-oxadiazole acylhydrazone bioisostere engineered for CNS_MPO<=3.5 & <=15.0 A",
                    is_w203_desc=False,
                )

    # =========================================================================
    # FAMILY C4: Monocyclic Hydrophobic Head + 1H-Pyrazole / Isoxazole / Thiazole (1+1+1 = 3 rings!)
    # =========================================================================
    for het_name, het_tpl in [
        ("1H_pyrazole", "c3cc(-{A})[nH]n3"),
        ("isoxazole", "c3cc(-{A})on3"),
        ("thiazole_2_4", "c3nc(-{A})cs3"),
    ]:
        for h_name, h_tpl in mono_heads:
            for a_name, a_smi in clean_mono_anchors:
                mid = het_tpl.replace("{A}", a_smi)
                smi = h_tpl.replace("-{M}", f"-{mid}")
                _add(
                    "C4_MONOCYCLIC_PYRAZOLE_ISOXAZOLE",
                    f"C4_{het_name}_{h_name}_{a_name}",
                    f"{het_name}_{h_name}",
                    a_name,
                    smi,
                    "Compact 3-ring (1+1+1) planar pyrazole/isoxazole/thiazole bioisostere keeping total rings<=3 and 3D span<=15.0 A",
                    is_w203_desc=False,
                )

    # =========================================================================
    # FAMILY C5: Compact Fused Indazole / Indole / Benzimidazole + Substituted Phenol/Aryl (2 + 1 = 3 rings!)
    # =========================================================================
    c5_templates: list[tuple[str, str]] = [
        ("5_SO2NH2_1H_indazol_3yl", "NS(=O)(=O)c1ccc2[nH]nc(-{P})c2c1"),
        ("5_SO2NH2_1H_indol_2yl", "NS(=O)(=O)c1ccc2[nH]c(-{P})cc2c1"),
        ("5_SO2NH2_1H_benzimid_2yl", "NS(=O)(=O)c1ccc2[nH]c(-{P})nc2c1"),
        ("5_COOH_6OH_1H_indol_2yl", "O=C(O)c1cc2cc(-{P})[nH]c2cc1O"),
        ("5_CONH2_6OH_1H_indol_2yl", "NC(=O)c1cc2cc(-{P})[nH]c2cc1O"),
        ("5_COOH_1H_indol_2yl", "O=C(O)c1ccc2[nH]c(-{P})cc2c1"),
        ("5_CONH2_1H_indazol_3yl", "NC(=O)c1ccc2[nH]nc(-{P})c2c1"),
    ]
    c5_phenyls: list[tuple[str, str]] = [
        ("3tBu_4OH_Ph", "c3ccc(O)c(C(C)(C)C)c3"),
        ("3iPr_4OH_Ph", "c3ccc(O)c(C(C)C)c3"),
        ("3Cl_4OH_Ph", "c3ccc(O)c(Cl)c3"),
        ("3Cl_5F_4OH_Ph", "c3cc(Cl)c(O)c(F)c3"),
        ("3CF3_4OH_Ph", "c3ccc(O)c(C(F)(F)F)c3"),
        ("4tBu_Ph", "c3ccc(C(C)(C)C)cc3"),
        ("34_diCl_Ph", "c3ccc(Cl)c(Cl)c3"),
    ]
    for c5_name, c5_tpl in c5_templates:
        for p_name, p_smi in c5_phenyls:
            smi = c5_tpl.replace("-{P}", f"-{p_smi}")
            _add(
                "C5_FUSED_INDAZOLE_BENZIMIDAZOLE",
                f"C5_{c5_name}_{p_name}",
                c5_name,
                p_name,
                smi,
                "Compact rigid 3-ring (2+1) fused indazole/indole/benzimidazole directly coupled to hydrophobic phenol/aryl head (span ~12-14 A)",
                is_w203_desc=False,
            )

    # =========================================================================
    # FAMILY C6: 7E2E Crystal-Agonist-Inspired Compact 2-Ring / 3-Ring Peripheral Diaryl Ethers, Ureas & Sulfonamides
    # =========================================================================
    c6_heads: list[tuple[str, str]] = [
        ("3tBu_4OH_phenoxy", "CC(C)(C)c1cc(O{R})ccc1O"),
        ("3tBu_5F_4OH_phenoxy", "CC(C)(C)c1cc(O{R})cc(F)c1O"),
        ("3iPr_5Cl_4OH_phenoxy", "CC(C)c1cc(O{R})cc(Cl)c1O"),
        ("3tBu_4OH_phenyl_urea", "CC(C)(C)c1cc(NC(=O)N{R})ccc1O"),
        ("3tBu_4OH_phenyl_SO2NH", "CC(C)(C)c1cc(S(=O)(=O)N{R})ccc1O"),
    ]
    c6_tails: list[tuple[str, str]] = [
        ("3_sulfamoyl_4OH_Ph", "c2ccc(O)c(S(N)(=O)=O)c2"),
        ("4_sulfamoyl_Ph", "c2ccc(S(N)(=O)=O)cc2"),
        ("3_carboxy_4OH_Ph", "c2ccc(O)c(C(=O)O)c2"),
        ("3_CONH2_4OH_Ph", "c2ccc(O)c(C(N)=O)c2"),
        ("24_diOH_5CONH2_Ph", "c2cc(C(N)=O)c(O)cc2O"),
        ("24_diOH_5COOH_Ph", "c2cc(C(=O)O)c(O)cc2O"),
        ("35_diOH_4CONH2_Ph", "c2cc(O)c(C(N)=O)c(O)c2"),
        ("35_diOH_4COOH_Ph", "c2cc(O)c(C(=O)O)c(O)c2"),
        ("35_diOH_Ph", "c2cc(O)cc(O)c2"),
        ("4_CONHCH2CH2OH_Ph", "c2ccc(C(=O)NCCO)cc2"),
        ("3_F_4_CONH2_Ph", "c2ccc(C(N)=O)c(F)c2"),
        ("4_NHSO2Me_Ph", "c2ccc(NS(C)(=O)=O)cc2"),
    ]
    for h_name, h_tpl in c6_heads:
        for t_name, t_smi in c6_tails:
            if "SO2NH" in h_name and ("sulfamoyl" in t_name or "SO2" in t_name):
                continue
            smi = h_tpl.replace("{R}", t_smi)
            _add(
                "C6_7E2E_DIARYLETHER_PERIPHERAL",
                f"C6_{h_name}_{t_name}",
                h_name,
                t_name,
                smi,
                "Compact 2-ring peripheralized analog inspired directly by sole crystal-resolved ESRRA agonist 7E2E (DS45500853, 284 Da, 11.19 A)",
                is_w203_desc=False,
            )

    return rows


def score_geriatric_ddi(row: pd.Series) -> tuple[str, list[str]]:
    """Rule-based CYP3A4 & P-gp DDI triage enforcing zero HIGH alerts on all nominated leads."""
    flags: list[str] = []
    high = False
    mod = False
    clogp = float(row.get("cLogP") or 0.0)
    mw = float(row.get("MW") or 0.0)
    tpsa = float(row.get("TPSA") or 0.0)
    hbd = int(row.get("HBD") or 0)
    n_plus_o = int(row.get("n_plus_o") or 0)

    if bool(row.get("has_cyp_heme_azole")) and clogp > 4.0:
        high = True
        flags.append("HIGH_CYP3A4_heme_azole_lipophilic")
    elif bool(row.get("has_cyp_heme_azole")) or bool(row.get("has_unhindered_pyridine")):
        mod = True
        flags.append("Aromatic_N_CYP3A4_check")
    if bool(row.get("has_basic_amine")) and clogp > 4.5:
        high = True
        flags.append("HIGH_Lipophilic_basic_amine_CYP3A4_hERG")
    elif bool(row.get("has_basic_amine")) and clogp > 3.5:
        mod = True
        flags.append("Basic_amine_CYP_check")
    if mw > 500.0 and tpsa > 120.0 and n_plus_o >= 8:
        high = True
        flags.append("HIGH_Pgp_efflux_MW_gt500_TPSA_gt120")
    elif (mw > 500.0 and tpsa > 90.0 and hbd >= 2) or n_plus_o >= 8:
        mod = True
        flags.append("MODERATE_Pgp_efflux_polarity_watch")
    if clogp > 5.0:
        high = True
        flags.append(f"HIGH_CLOGP_METAB_RISK(cLogP={clogp:.2f}>5.0)")
    elif clogp > 4.5:
        mod = True
        flags.append(f"Elevated_cLogP({clogp:.2f}>4.5)")

    if high:
        return "HIGH", flags
    if mod:
        return "MODERATE", flags
    return "LOW_RULE_BASED_NO_EXP_DATA", ["None_flagged_rule_based_untested"]


def format_analog_record(
    r: pd.Series,
    analog_id: str,
    tier_label: str,
    hypothesis_status: str,
    max_tan_others: float,
) -> dict[str, Any]:
    """Build clean JSON record for a Tier 1 peripheral lead or Tier 2 diagnostic size control."""
    return {
        "analog_id": analog_id,
        "source_enum_id": str(r["compound_id"]),
        "tier": tier_label,
        "counted_toward_w2_g1b_peripheral_leads": (tier_label == "TIER1_COMPACT_3RING_PERIPHERAL_LEAD"),
        "display_name": str(r["display_name"]),
        "bioisostere_family": str(r["bioisostere_family"]),
        "ar1_core": str(r["ar1_core"]),
        "polar_anchor": str(r["polar_anchor"]),
        "w2_03_2F5CONH2_descendant": bool(r.get("w2_03_descendant", False)),
        "hypothesis_status": hypothesis_status,
        "design_rationale": str(r["design_rationale"]),
        "canonical_smiles": str(r["canonical_smiles"]),
        "canonical_smiles_ph74": str(r["canonical_smiles_ph74"]),
        "net_formal_charge_ph74": int(r["net_formal_charge_ph74"]),
        "inchi_key": str(r["inchi_key"]),
        "formula": str(r["formula"]),
        "MW": round(float(r["MW"]), 2),
        "total_rings": int(r["total_rings"]),
        "aromatic_rings": int(r["aromatic_rings"]),
        "aromatic_carbocycles": int(r["aromatic_carbocycles"]),
        "aromatic_heterocycles": int(r["aromatic_heterocycles"]),
        "aliphatic_rings": int(r["aliphatic_rings"]),
        "cLogP": round(float(r["cLogP"]), 2),
        "TPSA": round(float(r["TPSA"]), 2),
        "HBD": int(r["HBD"]),
        "HBA": int(r["HBA"]),
        "RotB": int(r["RotB"]),
        "Fsp3": round(float(r["Fsp3"]), 3),
        "QED": round(float(r["QED"]), 3),
        "SA_Score": round(float(r["SA_Score"]), 2),
        "CNS_MPO": round(float(r["CNS_MPO"]), 2),
        "Ro5_Violations": int(r["Ro5_Violations"]),
        "Veber_Pass": bool(r["Veber_Pass"]),
        "PAINS_Status": str(r["PAINS_Status_4cat"]),
        "Brenk_Status": str(r["Brenk_Status_4cat"]),
        "NIH_Status": str(r["NIH_Status_4cat"]),
        "ZINC_Status": str(r["ZINC_Status_4cat"]),
        "total_4catalog_alerts": int(r["total_4catalog_alerts"]),
        "pains_brenk_alerts": int(r["pains_brenk_alerts"]),
        "has_hydrazone": bool(r["has_hydrazone"]),
        "has_boron_or_boronic": bool(r["has_boron_or_boronic"]),
        "ddi_risk_level": str(r["ddi_risk_level"]),
        "ddi_flags": str(r["ddi_flags"]),
        "double_bond_stereo": str(r["double_bond_stereo"]),
        "chiral_centers_rs": str(r["chiral_centers_rs"]),
        "unassigned_stereo_count": int(r["unassigned_stereo_count"]),
        "conformer_3d_ok": bool(r["conformer_3d_ok"]),
        "mmff94s_energy_kcal": float(r["mmff94s_energy_kcal"]) if pd.notna(r["mmff94s_energy_kcal"]) else None,
        "max_3d_span_A": float(r["max_3d_span_A"]) if pd.notna(r["max_3d_span_A"]) else None,
        "ensemble_max_3d_span_A": float(r["ensemble_max_3d_span_A"]) if pd.notna(r["ensemble_max_3d_span_A"]) else None,
        "sim_slupp332": round(float(r["sim_slupp332"]), 4),
        "sim_slupp915": round(float(r["sim_slupp915"]), 4),
        "sim_w2_03_parent": round(float(r["sim_w2_03_parent"]), 4),
        "max_tanimoto_to_other_selected": round(max_tan_others, 4),
        "murcko_scaffold": str(r["murcko_scaffold"]),
    }


def select_tier1_and_tier2(
    tier1_df: pd.DataFrame,
    tier2_df: pd.DataFrame,
    pair_mat: dict[str, dict[str, float]],
    target_tier1: int = 7,
    max_tanimoto: float = 0.65,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select 7 maximally diverse compact <=3-ring Tier 1 peripheral leads + 1 Tier 2 diagnostic size control."""
    ddi_rank = {"LOW_RULE_BASED_NO_EXP_DATA": 0, "MODERATE": 1, "HIGH": 2}
    df = tier1_df.copy()
    df["ddi_ord"] = df["ddi_risk_level"].map(ddi_rank).fillna(9)
    # Prefer LOW DDI, genuine polar peripheral restriction (TPSA >= 85 A^2, avoiding lipophilic low-TPSA CNS_MPO gaming),
    # neutral q=0 (lower desolvation cost in hydrophobic ERRalpha pocket), compact 3D span, low SA, high QED
    df["charge_pen"] = np.where(df["net_formal_charge_ph74"] == 0, 0.0, 0.45)
    df["low_tpsa_pen"] = np.where(df["TPSA"] >= 85.0, 0.0, 3.5)
    df["true_conh2_bonus"] = np.where(df["display_name"].str.contains("2F5CONH2", na=False), -1.2, 0.0)
    df["rank_score"] = (
        df["ddi_ord"] * 2.5
        + df["low_tpsa_pen"]
        + df["charge_pen"]
        + df["true_conh2_bonus"]
        + df["SA_Score"] * 0.65
        - df["QED"] * 2.4
        + np.abs(df["CNS_MPO"] - 3.15) * 0.45
        + np.abs(df["max_3d_span_A"] - 13.6) * 0.18
        + np.abs(df["cLogP"] - 3.3) * 0.25
    )
    df = df.sort_values(["rank_score", "SA_Score", "max_3d_span_A"])

    selected_rows: list[pd.Series] = []
    seen_scaf: set[str] = set()
    used_fams: dict[str, int] = {}
    used_anchors: dict[str, int] = {}

    def _can_pick(r: pd.Series, max_per_fam: int = 2, max_per_anchor: int = 2) -> bool:
        cid = str(r["compound_id"])
        fam = str(r["bioisostere_family"])
        scaf = str(r["murcko_scaffold"])
        anch = str(r["polar_anchor"])
        if any(str(s["compound_id"]) == cid for s in selected_rows):
            return False
        if used_fams.get(fam, 0) >= max_per_fam:
            return False
        if used_anchors.get(anch, 0) >= max_per_anchor:
            return False
        if scaf and scaf in seen_scaf:
            return False
        if any(pair_mat.get(cid, {}).get(str(s["compound_id"]), 0.0) >= max_tanimoto for s in selected_rows):
            return False
        return True

    def _commit(r: pd.Series) -> None:
        selected_rows.append(r)
        scaf = str(r["murcko_scaffold"])
        fam = str(r["bioisostere_family"])
        anch = str(r["polar_anchor"])
        if scaf:
            seen_scaf.add(scaf)
        used_fams[fam] = used_fams.get(fam, 0) + 1
        used_anchors[anch] = used_anchors.get(anch, 0) + 1

    # Pass 1: Guarantee 2 distinct compact 3-ring descendants of ESRRA_W2_03 (2-F-5-CONH2 motif) — one 5-ring-2-amide & one bicyclic/other
    w203_sub = df[df["w2_03_descendant"] == True]
    for _, r in w203_sub.iterrows():
        if sum(1 for s in selected_rows if bool(s.get("w2_03_descendant", False))) >= 2:
            break
        if _can_pick(r, max_per_fam=2):
            _commit(r)

    # Pass 2: Guarantee 1 top lead from every other distinct bioisostere family (C6 7E2E-inspired first, then C2, C3, C4, C5)
    fam_order = [
        "C6_7E2E_DIARYLETHER_PERIPHERAL",
        "C2_BICYCLIC_AMIDE_UREA",
        "C3_MONOCYCLIC_OXADIAZOLE",
        "C4_MONOCYCLIC_PYRAZOLE_ISOXAZOLE",
        "C5_FUSED_INDAZOLE_BENZIMIDAZOLE",
        "C1_SLU915_COMPACT_AMIDE",
        "C1_W203_2F5CONH2_DESCENDANT",
    ]
    for fam in fam_order:
        if len(selected_rows) >= target_tier1:
            break
        if used_fams.get(fam, 0) >= 1:
            continue
        sub = df[df["bioisostere_family"] == fam]
        for _, r in sub.iterrows():
            if _can_pick(r, max_per_fam=2):
                _commit(r)
                break

    # Pass 3: Guarantee at least 1 anionic (q=-1) peripheral lead if all picked so far are neutral (tests neutral vs anionic directly)
    if len(selected_rows) < target_tier1 and all(int(s["net_formal_charge_ph74"]) == 0 for s in selected_rows):
        an_sub = df[df["net_formal_charge_ph74"] < 0]
        for _, r in an_sub.iterrows():
            if _can_pick(r, max_per_fam=2):
                _commit(r)
                break

    # Pass 4: Fill remaining up to target_tier1
    for _, r in df.iterrows():
        if len(selected_rows) >= target_tier1:
            break
        if _can_pick(r, max_per_fam=2):
            _commit(r)

    sel_ids = [str(s["compound_id"]) for s in selected_rows]
    tier1_out: list[dict[str, Any]] = []
    for idx_i, r in enumerate(selected_rows, start=1):
        cid = str(r["compound_id"])
        others = [pair_mat.get(cid, {}).get(o, 0.0) for o in sel_ids if o != cid]
        tier1_out.append(
            format_analog_record(
                r=r,
                analog_id=f"ESRRA_W2B_{idx_i:02d}",
                tier_label="TIER1_COMPACT_3RING_PERIPHERAL_LEAD",
                hypothesis_status="in_silico_nominated_hypothesis_lead_pending_wet_lab_tr_fret",
                max_tan_others=max(others) if others else 0.0,
            )
        )

    # Select 1 optional Tier 2 Diagnostic Size Control (MW<=340, MPO 3.5-4.2, neutral q=0, LOW DDI, zero alerts)
    tier2_out: list[dict[str, Any]] = []
    if len(tier2_df) > 0:
        t2 = tier2_df.copy()
        t2["ddi_ord"] = t2["ddi_risk_level"].map(ddi_rank).fillna(9)
        # Prefer direct compact SLU-PP-332/915 neutral analog with MPO ~3.75-4.05, span 13.0-14.6 A, LOW DDI
        t2["t2_score"] = (
            t2["ddi_ord"] * 3.0
            + np.abs(t2["CNS_MPO"] - 3.90) * 1.5
            + np.abs(t2["max_3d_span_A"] - 14.0) * 0.4
            + t2["SA_Score"] * 0.5
            - t2["QED"] * 2.0
        )
        t2 = t2.sort_values(["t2_score", "SA_Score"])
        for _, r in t2.iterrows():
            cid = str(r["compound_id"])
            if any(pair_mat.get(cid, {}).get(o, 0.0) >= max_tanimoto for o in sel_ids):
                continue
            others = [pair_mat.get(cid, {}).get(o, 0.0) for o in sel_ids]
            tier2_out.append(
                format_analog_record(
                    r=r,
                    analog_id="DIAG_3RING_01",
                    tier_label="DIAGNOSTIC_SIZE_CONTROL_NOT_PERIPHERAL_LEAD",
                    hypothesis_status="DIAGNOSTIC_SIZE_CONTROL_NOT_PERIPHERAL_LEAD",
                    max_tan_others=max(others) if others else 0.0,
                )
            )
            break

    return tier1_out, tier2_out


def main() -> None:
    """CLI entrypoint for Step 2 compact 3-ring bioisostere enumeration & Gate W2-G1b screening."""
    parser = argparse.ArgumentParser(description="Enumerate & screen compact <=3-ring peripheral ESRRA bioisosteres (Gate W2-G1b).")
    parser.add_argument("--dry-run", action="store_true", help="Cap library to 30 rows into *_dryrun outputs without mutating final PNG/JSON.")
    args = parser.parse_args()

    ENUM_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[W2-S1b Step2] DEVICE={DEVICE} IS_LOCAL={IS_LOCAL} BATCH_SIZE={BATCH_SIZE} DATA_LIMIT={DATA_LIMIT} dry_run={args.dry_run}")

    raw_rows = build_compact_3ring_library()
    if args.dry_run:
        ctrl_r = [r for r in raw_rows if r["is_control"]]
        cand_r = [r for r in raw_rows if not r["is_control"]][:22]
        raw_rows = ctrl_r + cand_r

    sfx = "_dryrun" if args.dry_run else ""
    in_csv = ENUM_DIR / f"w2_s1b_enumerated_raw{sfx}.csv"
    pd.DataFrame(raw_rows).to_csv(in_csv, index=False)

    desc_csv = ENUM_DIR / f"w2_s1b_descriptors{sfx}.csv"
    alerts_csv = ENUM_DIR / f"w2_s1b_alerts{sfx}.csv"
    ph74_csv = ENUM_DIR / f"w2_s1b_ph74{sfx}.csv"
    scored_csv = ENUM_DIR / f"w2_s1b_rdkit_scored{sfx}.csv"
    div_json = ENUM_DIR / f"w2_s1b_pairwise_tanimoto{sfx}.json"

    # 1. Official RDKit descriptors (MW, cLogP, TPSA, CNS_MPO, SA_Score, QED, etc.)
    p1 = run_uv_offline(
        [str(DESCRIPTORS_SCRIPT), "--input", str(in_csv), "--smiles-col", "smiles", "--style", "short", "--output", str(desc_csv)],
        timeout_s=240,
        log_path=ENUM_DIR / f"descriptors{sfx}.log",
    )
    if p1.returncode != 0:
        raise RuntimeError(f"descriptors.py failed: {p1.stderr}")

    # 2. Official PAINS / Brenk / NIH / Ro5 / Veber filter catalogs
    p2 = run_uv_offline(
        [str(FILTER_CATALOGS), "--input", str(in_csv), "--smiles_col", "smiles", "--output", str(alerts_csv)],
        timeout_s=240,
        log_path=ENUM_DIR / f"filter_catalogs{sfx}.log",
    )
    if p2.returncode != 0:
        raise RuntimeError(f"filter_catalogs.py failed: {p2.stderr}")

    # 3. Official pH 7.4 physiological ionization standardization
    p3 = run_uv_offline(
        [str(PH74_SCRIPT), "--input-csv", str(in_csv), "--smiles-col", "smiles", "--id-col", "compound_id", "--ph", "7.4", "--output-csv", str(ph74_csv)],
        timeout_s=240,
        log_path=ENUM_DIR / f"ph74{sfx}.log",
    )
    if p3.returncode != 0:
        raise RuntimeError(f"standardize_physiological_ionization.py failed: {p3.stderr}")

    df_raw = pd.read_csv(in_csv)
    df_d = pd.read_csv(desc_csv)
    df_a = pd.read_csv(alerts_csv)
    df_p = pd.read_csv(ph74_csv)
    df_raw["SMILES_pH74"] = df_p["SMILES_pH74"].values if "SMILES_pH74" in df_p.columns else df_raw["smiles"].values
    for pre_col in ("CNS_MPO", "cLogP"):
        if pre_col in df_d.columns:
            df_raw[pre_col] = df_d[pre_col].values

    merged_for_rdkit = ENUM_DIR / f"w2_s1b_for_rdkit{sfx}.csv"
    df_raw.to_csv(merged_for_rdkit, index=False)

    # 4. Run PEP-723 RDKit 3-ring, 4-catalog (PAINS/BRENK/NIH/ZINC), stereochemistry & 10-conf ETKDGv3 scorer
    rdkit_cmd = [str(RDKIT_SCORER), "--input", str(merged_for_rdkit), "--output", str(scored_csv), "--diversity-json", str(div_json)]
    if args.dry_run:
        rdkit_cmd.append("--dry-run")
    p4 = run_uv_offline(rdkit_cmd, timeout_s=300, log_path=ENUM_DIR / f"rdkit_scorer{sfx}.log")
    if p4.returncode != 0:
        raise RuntimeError(f"w2_s1b_rdkit_scorer.py failed: {p4.stderr}")

    df_s = pd.read_csv(scored_csv)
    for col in ("MW", "cLogP", "TPSA", "HBD", "HBA", "RotB", "Fsp3", "HeavyAtoms", "Rings", "AromaticRings", "QED", "SA_Score", "CNS_MPO"):
        if col in df_d.columns:
            df_raw[col] = df_d[col].values
    for col in ("PAINS_Status", "Brenk_Status", "NIH_Status", "Ro5_Violations", "Veber_Pass"):
        if col in df_a.columns:
            df_raw[col] = df_a[col].values
    for col in df_s.columns:
        if col != "compound_id":
            df_raw[col] = df_s[col].values

    # Unified zero-alert flag combining all 4 RDKit FilterCatalogs (PAINS, BRENK, NIH, ZINC) + hydrazone/boron/catechol SMARTS
    df_raw["pains_brenk_alerts"] = np.where(
        (df_raw["PAINS_Status"].astype(str) == "Clean")
        & (df_raw["Brenk_Status"].astype(str) == "Clean")
        & (df_raw["NIH_Status"].astype(str) == "Clean")
        & (df_raw["total_4catalog_alerts"].astype(int) == 0)
        & (~df_raw["has_hydrazone"].astype(bool))
        & (~df_raw["has_boron_or_boronic"].astype(bool))
        & (~df_raw["has_catechol"].astype(bool)),
        0,
        1,
    )

    ddi_res = [score_geriatric_ddi(r) for _, r in df_raw.iterrows()]
    df_raw["ddi_risk_level"] = [x[0] for x in ddi_res]
    df_raw["ddi_flags"] = ["; ".join(x[1]) for x in ddi_res]

    ctrl_df = df_raw[df_raw["is_control"] == True].copy()
    cand_df = df_raw[(df_raw["is_control"] == False) & (df_raw["rdkit_valid"] == True)].copy()
    cand_df = cand_df.drop_duplicates(subset=["canonical_smiles"]).copy()

    # Common compact 3-ring zero-alert physicochemical base filter
    compact_zero_alert_base = (
        (cand_df["total_rings"] <= 3)
        & (cand_df["aromatic_rings"] <= 3)
        & (cand_df["MW"] >= 280.0)
        & (cand_df["MW"] <= 350.0)
        & (cand_df["conformer_3d_ok"].astype(bool))
        & (cand_df["max_3d_span_A"] <= 15.5)
        & (cand_df["ensemble_max_3d_span_A"] <= 15.5)
        & (cand_df["pains_brenk_alerts"] == 0)
        & (cand_df["total_4catalog_alerts"] == 0)
        & (~cand_df["has_hydrazone"].astype(bool))
        & (~cand_df["has_boron_or_boronic"].astype(bool))
        & (~cand_df["has_thiazolidinedione"].astype(bool))
        & (~cand_df["has_acrylamide_or_enone"].astype(bool))
        & (cand_df["unassigned_stereo_count"] == 0)
        & (cand_df["SA_Score"] <= 4.0)
        & (cand_df["cLogP"] <= 4.5)
        & (cand_df["ddi_risk_level"] != "HIGH")
        & (cand_df["Ro5_Violations"] == 0)
        & (cand_df["Veber_Pass"].astype(bool))
    )

    tier1_pool = cand_df[compact_zero_alert_base & (cand_df["CNS_MPO"] <= 3.5)].copy()
    tier2_pool = cand_df[
        compact_zero_alert_base
        & (cand_df["MW"] <= 340.0)
        & (cand_df["ensemble_max_3d_span_A"] <= 15.0)
        & (cand_df["CNS_MPO"] > 3.5)
        & (cand_df["CNS_MPO"] <= 4.2)
        & (cand_df["net_formal_charge_ph74"] == 0)
    ].copy()

    pair_mat = json.loads(div_json.read_text(encoding="utf-8")).get("pairwise_tanimoto") or {}
    tier1_leads, tier2_probes = select_tier1_and_tier2(
        tier1_df=tier1_pool,
        tier2_df=tier2_pool,
        pair_mat=pair_mat,
        target_tier1=7,
        max_tanimoto=0.65,
    )

    # Enrich control summaries with static provenance metadata
    ctrl_meta = {c["compound_id"]: c for c in verified_benchmark_and_negative_controls()}
    control_summaries: list[dict[str, Any]] = []
    for _, r in ctrl_df.iterrows():
        cid_k = str(r["compound_id"])
        meta = ctrl_meta.get(cid_k, {})
        control_summaries.append(
            {
                "compound_id": cid_k,
                "display_name": str(r["display_name"]),
                "role": str(r["bioisostere_family"]),
                "control_group": str(r["control_group"]),
                "reused_from_hnd015": bool(meta.get("reused_from_hnd015", False)),
                "pubchem_cid": meta.get("pubchem_cid"),
                "mislabeled_z_isomer_cid_excluded": meta.get("mislabeled_z_isomer_cid_excluded"),
                "chembl_id": meta.get("chembl_id"),
                "pdb_id": meta.get("pdb_id"),
                "rcsb_ccd_id": meta.get("rcsb_ccd_id"),
                "provenance_pmid": meta.get("provenance_pmid"),
                "citations": meta.get("citations", []),
                "expected_stereochemistry": meta.get("expected_stereochemistry"),
                "canonical_smiles": str(r["canonical_smiles"]),
                "canonical_smiles_ph74": str(r["canonical_smiles_ph74"]),
                "net_formal_charge_ph74": int(r["net_formal_charge_ph74"]),
                "inchi_key": str(r["inchi_key"]),
                "formula": str(r["formula"]),
                "MW": round(float(r["MW"]), 2),
                "total_rings": int(r["total_rings"]),
                "aromatic_rings": int(r["aromatic_rings"]),
                "cLogP": round(float(r["cLogP"]), 2),
                "TPSA": round(float(r["TPSA"]), 2),
                "HBD": int(r["HBD"]),
                "HBA": int(r["HBA"]),
                "QED": round(float(r["QED"]), 3),
                "SA_Score": round(float(r["SA_Score"]), 2),
                "CNS_MPO": round(float(r["CNS_MPO"]), 2),
                "PAINS_Status": str(r["PAINS_Status_4cat"]),
                "Brenk_Status": str(r["Brenk_Status_4cat"]),
                "NIH_Status": str(r["NIH_Status_4cat"]),
                "ZINC_Status": str(r["ZINC_Status_4cat"]),
                "total_4catalog_alerts": int(r["total_4catalog_alerts"]),
                "pains_brenk_alerts": int(r["pains_brenk_alerts"]),
                "has_hydrazone": bool(r["has_hydrazone"]),
                "has_boron_or_boronic": bool(r["has_boron_or_boronic"]),
                "ddi_risk_level": str(r["ddi_risk_level"]),
                "ddi_flags": str(r["ddi_flags"]),
                "cn_double_bond_stereo": str(r["cn_double_bond_stereo"]),
                "double_bond_stereo": str(r["double_bond_stereo"]),
                "chiral_centers_rs": str(r["chiral_centers_rs"]),
                "unassigned_stereo_count": int(r["unassigned_stereo_count"]),
                "conformer_3d_ok": bool(r["conformer_3d_ok"]),
                "max_3d_span_A": float(r["max_3d_span_A"]) if pd.notna(r["max_3d_span_A"]) else None,
                "ensemble_max_3d_span_A": float(r["ensemble_max_3d_span_A"]) if pd.notna(r["ensemble_max_3d_span_A"]) else None,
                "reported_activity_note": meta.get("design_rationale"),
            }
        )

    # Render main publication 2D structure grid: dual agonist benchmarks + 7 Tier 1 compact 3-ring leads + 1 Tier 2 diagnostic control
    grid_rows: list[dict[str, Any]] = []
    for cs in control_summaries:
        if cs["compound_id"] in ("REF_SLU_PP_332", "REF_SLU_PP_915"):
            tag = "HYDRAZONE(Brenk=1)" if cs["has_hydrazone"] else "BORONIC(Brenk=1)"
            grid_rows.append(
                {
                    "name": cs["display_name"],
                    "smiles": cs["canonical_smiles"],
                    "legend": f"{cs['display_name']} (BENCH) | MW={cs['MW']:.0f} | {cs['max_3d_span_A']:.1f}A | MPO={cs['CNS_MPO']:.2f} | {tag}",
                }
            )
    fam_short_map = {
        "C1_W203_2F5CONH2_DESCENDANT": "W2_03-Desc",
        "C1_SLU915_COMPACT_AMIDE": "SLU915-3Ring",
        "C2_BICYCLIC_AMIDE_UREA": "Bicyc-Amide",
        "C3_MONOCYCLIC_OXADIAZOLE": "3Ring-Oxad",
        "C4_MONOCYCLIC_PYRAZOLE_ISOXAZOLE": "3Ring-Pyraz/Isox",
        "C5_FUSED_INDAZOLE_BENZIMIDAZOLE": "Fused-3Ring",
        "C6_7E2E_DIARYLETHER_PERIPHERAL": "7E2E-Periph",
    }
    for ld in tier1_leads:
        fs = fam_short_map.get(ld["bioisostere_family"], ld["bioisostere_family"])
        chg = f"q={ld['net_formal_charge_ph74']:+d}" if ld["net_formal_charge_ph74"] != 0 else "q=0"
        grid_rows.append(
            {
                "name": f"{ld['analog_id']} ({fs})",
                "smiles": ld["canonical_smiles"],
                "legend": (
                    f"{ld['analog_id']} [T1:{fs}] | MW={ld['MW']:.0f} | {ld['aromatic_rings']}R | {ld['max_3d_span_A']:.1f}A | "
                    f"MPO={ld['CNS_MPO']:.2f} | {chg} | 4Cat=0"
                ),
            }
        )
    for pr in tier2_probes:
        grid_rows.append(
            {
                "name": pr["analog_id"],
                "smiles": pr["canonical_smiles"],
                "legend": (
                    f"{pr['analog_id']} [TIER2 SIZE CTRL - NOT PERIPH LEAD] | MW={pr['MW']:.0f} | "
                    f"{pr['aromatic_rings']}R | {pr['max_3d_span_A']:.1f}A | MPO={pr['CNS_MPO']:.2f} | 4Cat=0"
                ),
            }
        )

    grid_csv = ENUM_DIR / f"w2_s1b_grid_input{sfx}.csv"
    pd.DataFrame(grid_rows).to_csv(grid_csv, index=False)

    # Also render companion 2D grid of all 5 inverse agonists + 7E2E crystal agonist into raw_audit/wave2_s1b/
    ctrl_grid_rows = [
        {
            "name": cs["compound_id"],
            "smiles": cs["canonical_smiles"],
            "legend": (
                f"{cs['compound_id']} | MW={cs['MW']:.0f} | {cs['max_3d_span_A']:.1f}A | "
                f"PMID:{cs['provenance_pmid']} | {cs['double_bond_stereo']}/{cs['chiral_centers_rs']}"
            ),
        }
        for cs in control_summaries
        if cs["control_group"] == "inverse_agonist_negative_control" or cs["compound_id"] == "REF_DS45500853_7E2E"
    ]
    ctrl_grid_csv = ENUM_DIR / f"w2_s1b_controls_grid_input{sfx}.csv"
    pd.DataFrame(ctrl_grid_rows).to_csv(ctrl_grid_csv, index=False)

    if not args.dry_run and grid_rows:
        p_draw = run_uv_offline(
            [
                str(DRAW_MOLECULES),
                "--input_csv", str(grid_csv),
                "--smiles_col", "smiles",
                "--name_col", "name",
                "--legend_cols", "legend",
                "--mols_per_row", "2",
                "--top_n", "12",
                "--output", str(GRID_PNG),
            ],
            timeout_s=120,
            log_path=ENUM_DIR / "draw_molecules.log",
        )
        if p_draw.returncode != 0:
            raise RuntimeError(f"draw_molecules.py (main grid) failed: {p_draw.stderr}")

        p_draw2 = run_uv_offline(
            [
                str(DRAW_MOLECULES),
                "--input_csv", str(ctrl_grid_csv),
                "--smiles_col", "smiles",
                "--name_col", "name",
                "--legend_cols", "legend",
                "--mols_per_row", "2",
                "--top_n", "8",
                "--output", str(INV_GRID_PNG),
            ],
            timeout_s=120,
            log_path=ENUM_DIR / "draw_controls.log",
        )
        if p_draw2.returncode != 0:
            raise RuntimeError(f"draw_molecules.py (controls grid) failed: {p_draw2.stderr}")

    enriched_csv = ENUM_DIR / f"w2_s1b_all_evaluated{sfx}.csv"
    df_raw.to_csv(enriched_csv, index=False)

    funnel: dict[str, Any] = {
        "total_enumerated_candidates": int(len(df_raw[df_raw["is_control"] == False])),
        "valid_unique_canonical_candidates": int(len(cand_df)),
        "strictly_le_3_rings_total_and_aromatic": int(((cand_df["total_rings"] <= 3) & (cand_df["aromatic_rings"] <= 3)).sum()),
        "mw_280_to_350_and_le_3_rings": int(((cand_df["total_rings"] <= 3) & (cand_df["aromatic_rings"] <= 3) & (cand_df["MW"] >= 280.0) & (cand_df["MW"] <= 350.0)).sum()),
        "span_le_15_5A_ensemble_and_mw_and_le_3_rings": int(
            ((cand_df["total_rings"] <= 3) & (cand_df["aromatic_rings"] <= 3) & (cand_df["MW"] >= 280.0) & (cand_df["MW"] <= 350.0) & (cand_df["ensemble_max_3d_span_A"] <= 15.5)).sum()
        ),
        "zero_4catalog_alerts_non_hydrazone_non_boron_compact": int(compact_zero_alert_base.sum()),
        "passing_all_tier1_peripheral_w2_g1b_gates": int(len(tier1_pool)),
        "passing_tier2_diagnostic_size_control_pool": int(len(tier2_pool)),
        "nominated_tier1_peripheral_leads_count": len(tier1_leads),
        "nominated_tier1_w2_03_descendants_count": sum(1 for x in tier1_leads if x["w2_03_2F5CONH2_descendant"]),
        "nominated_tier1_neutral_q0_count": sum(1 for x in tier1_leads if x["net_formal_charge_ph74"] == 0),
        "nominated_tier1_anionic_qneg1_count": sum(1 for x in tier1_leads if x["net_formal_charge_ph74"] < 0),
        "nominated_tier1_distinct_families": sorted({x["bioisostere_family"] for x in tier1_leads}),
        "nominated_tier1_distinct_murcko_scaffolds": len({x["murcko_scaffold"] for x in tier1_leads}),
        "nominated_tier1_max_pairwise_tanimoto": round(max((x["max_tanimoto_to_other_selected"] for x in tier1_leads), default=0.0), 4),
        "nominated_tier2_diagnostic_controls_count_excluded_from_peripheral": len(tier2_probes),
        "w2_g1b_tier1_gate_verdict": "PASS" if len(tier1_leads) >= 4 else "FAIL",
    }

    sum_out = ENUM_DIR / f"w2_s1b_enumeration_summary{sfx}.json"
    sum_out.write_text(
        json.dumps(
            {
                "dry_run": bool(args.dry_run),
                "funnel": funnel,
                "benchmarks_and_controls": control_summaries,
                "nominated_tier1_compact_3ring_leads": tier1_leads,
                "optional_tier2_diagnostic_size_controls": tier2_probes,
                "leads_grid_png": str(GRID_PNG.relative_to(ROOT_DIR)).replace("\\", "/") if (not args.dry_run and GRID_PNG.exists()) else None,
                "controls_grid_png": str(INV_GRID_PNG.relative_to(ROOT_DIR)).replace("\\", "/") if (not args.dry_run and INV_GRID_PNG.exists()) else None,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"written": str(sum_out), "funnel": funnel}, indent=2))
    print("\n=== TIER 1 NOMINATED COMPACT 3-RING PERIPHERAL LEADS ===")
    for x in tier1_leads:
        print(
            f"{x['analog_id']} | {x['bioisostere_family']:30s} | MW={x['MW']:6.2f} | R={x['total_rings']}/{x['aromatic_rings']} | "
            f"span={x['max_3d_span_A']:5.2f}/{x['ensemble_max_3d_span_A']:5.2f}A | MPO={x['CNS_MPO']:4.2f} | "
            f"TPSA={x['TPSA']:5.1f} | cLogP={x['cLogP']:4.2f} | SA={x['SA_Score']:4.2f} | q={x['net_formal_charge_ph74']:+d} | "
            f"DDI={x['ddi_risk_level'][:4]} | W203={x['w2_03_2F5CONH2_descendant']} | {x['display_name']}"
        )
    print("\n=== TIER 2 DIAGNOSTIC SIZE CONTROL (EXCLUDED FROM PERIPHERAL COUNT) ===")
    for x in tier2_probes:
        print(
            f"{x['analog_id']} | {x['bioisostere_family']:30s} | MW={x['MW']:6.2f} | R={x['total_rings']}/{x['aromatic_rings']} | "
            f"span={x['max_3d_span_A']:5.2f}/{x['ensemble_max_3d_span_A']:5.2f}A | MPO={x['CNS_MPO']:4.2f} | "
            f"TPSA={x['TPSA']:5.1f} | cLogP={x['cLogP']:4.2f} | SA={x['SA_Score']:4.2f} | q={x['net_formal_charge_ph74']:+d} | {x['display_name']}"
        )
    print("\n=== VERIFIED BENCHMARKS & INVERSE AGONISTS ===")
    for c in control_summaries:
        print(
            f"{c['compound_id']:20s} | {c['control_group']:32s} | MW={c['MW']:6.2f} | R={c['total_rings']}/{c['aromatic_rings']} | "
            f"span={c['max_3d_span_A']:5.2f}/{c['ensemble_max_3d_span_A']:5.2f}A | q={c['net_formal_charge_ph74']:+d} | "
            f"db={c['double_bond_stereo']} | ch={c['chiral_centers_rs']} | unass={c['unassigned_stereo_count']}"
        )


if __name__ == "__main__":
    main()
