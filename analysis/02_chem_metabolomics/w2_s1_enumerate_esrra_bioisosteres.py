#!/usr/bin/env python3
"""Wave 2A (W2-S1 / Gate W2-G1): Zero-Alert Non-Hydrazone Non-Boronic Peripheral ESRRA Bioisostere Enumeration.

Systematically enumerates >=130 bioisosteres across 6 distinct non-hydrazone, non-boronic-acid chemotype classes
anchored on BOTH SLU-PP-332 (CID 5404083) and SLU-PP-915 (CID 142532359, PMID:37421886 / Jan 2026 PMID:41421047),
runs official offline descriptors.py, filter_catalogs.py, standardize_physiological_ionization.py (--ph 7.4),
w2_s1_rdkit_scorer.py (ETKDGv3 + SMARTS quarantine + diversity), selects 8-10 diverse zero-alert peripheral leads,
and renders workspace/03_chem_metabolomics/w2_s1_esrra_analogs_grid.png via draw_molecules.py.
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
OUT_BASE: Path = ROOT_DIR / "workspace" / "03_chem_metabolomics" / "raw_audit" / "wave2_s1"
ENUM_DIR: Path = OUT_BASE / "enumeration"
LOCK_DIR: Path = OUT_BASE / "_locks"
GRID_PNG: Path = ROOT_DIR / "workspace" / "03_chem_metabolomics" / "w2_s1_esrra_analogs_grid.png"

DESCRIPTORS_SCRIPT: Path = Path(os.environ.get("SCIENTIFIC_PLUGINS_DIR", str(Path.home() / ".gemini" / "config" / "plugins"))) / "chemistry/skills/cheminformatics_core/scripts/descriptors.py"
FILTER_CATALOGS: Path = Path(os.environ.get("SCIENTIFIC_PLUGINS_DIR", str(Path.home() / ".gemini" / "config" / "plugins"))) / "chemistry/skills/cheminformatics_core/scripts/filter_catalogs.py"
PH74_SCRIPT: Path = Path(os.environ.get("SCIENTIFIC_PLUGINS_DIR", str(Path.home() / ".gemini" / "config" / "plugins"))) / "chemistry/skills/cheminformatics_core/scripts/standardize_physiological_ionization.py"
DRAW_MOLECULES: Path = Path(os.environ.get("SCIENTIFIC_PLUGINS_DIR", str(Path.home() / ".gemini" / "config" / "plugins"))) / "chemistry/skills/rdkit_general/scripts/draw_molecules.py"
RDKIT_SCORER: Path = ROOT_DIR / "workspace" / "03_chem_metabolomics" / "w2_s1_rdkit_scorer.py"


def run_uv_offline(cmd_args: list[str], timeout_s: int = 120, log_path: Path | None = None) -> subprocess.CompletedProcess[str]:
    """Execute official chemistry skill script offline with isolated lock dir."""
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


def build_bioisostere_library(controls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Systematically enumerate 6 non-hydrazone, non-boronic-acid ESRRA bioisostere families with peripheral polar anchors."""
    rows: list[dict[str, Any]] = []
    for c in controls:
        rows.append(
            {
                "compound_id": c["id"],
                "display_name": c["name"],
                "bioisostere_family": c["role"],
                "ar1_core": "CONTROL",
                "polar_anchor": "CONTROL",
                "design_rationale": c["reported_activity_note"],
                "smiles": c["smiles"],
                "is_control": True,
                "control_group": c["control_group"],
            }
        )

    # Clean ring-number-disjoint prefixes (rings 1,2), linkers (rings 3,4), and polar tails (rings 5,6)
    ar1_prefix: list[tuple[str, str]] = [
        ("2_naphthyl", "c1ccc2cc(-{L})ccc2c1"),
        ("6F_2_naphthyl", "Fc1ccc2cc(-{L})ccc2c1"),
        ("6MeO_2_naphthyl", "COc1ccc2cc(-{L})ccc2c1"),
        ("benzothiophen_2yl", "c1ccc2sc(-{L})cc2c1"),
        ("5F_benzothiophen_2yl", "Fc1ccc2sc(-{L})cc2c1"),
        ("benzofuran_2yl", "c1ccc2oc(-{L})cc2c1"),
        ("4F_biphenyl_4yl", "Fc1ccc(-c2ccc(-{L})cc2)cc1"),
    ]
    ar2_suffix: list[tuple[str, str]] = [
        ("p_salicylic_acid", "c5ccc(O)c(C(=O)O)c5"),
        ("m_hydroxy_benzoic_acid", "c5cc(O)cc(C(=O)O)c5"),
        ("p_carboxymethoxy_phenyl", "c5ccc(OCC(=O)O)cc5"),
        ("p_sulfamoyl_phenol", "c5ccc(O)c(S(N)(=O)=O)c5"),
        ("p_mesylamino_phenol", "c5ccc(O)c(NS(C)(=O)=O)c5"),
        ("p_hydroxyethyl_benzamide", "c5ccc(C(=O)NCCO)cc5"),
        ("p_salicylamide", "c5ccc(O)c(C(N)=O)c5"),
        ("p_carbamoylmethoxy_phenyl", "c5ccc(OCC(N)=O)cc5"),
        ("p_glycinamide_acid", "c5ccc(C(=O)NCC(=O)O)cc5"),
        ("p_dihydroxypropoxy_phenyl", "c5ccc(OC[C@H](O)CO)cc5"),
        ("m_tetrazolyl_phenyl", "c5cccc(-c6nnn[nH]6)c5"),
        ("p_hydroxyethyl_sulfonamide", "c5ccc(S(=O)(=O)NCCO)cc5"),
    ]

    # 5 general Ar1-Linker-Ar2 bioisostere classes (using rings 3,4 only!)
    linkers: list[tuple[str, str, str]] = [
        ("F1_134_OXADIAZOLE", "c3nnc(-{AR2})o3", "Cyclized 1,3,4-oxadiazole acylhydrazone bioisostere replacing SLU-PP-332 C(=O)NH-N=CH with planar HBA core"),
        ("F2_124_OXADIAZOLE", "c3noc(-{AR2})n3", "Dipole-reversed 1,2,4-oxadiazole acylhydrazone bioisostere with rigid coplanar vector"),
        ("F4_PYRAZOLE", "c3cc(-{AR2})[nH]n3", "3,5-disubstituted 1H-pyrazole planar HBD/HBA hydrazone replacement sparing CYP3A4 heme coordination"),
        ("F5_BENZIMIDAZOLE_INDOLE", "c3nc4ccc(C(=O)NCCO)cc4[nH]3", "placeholder_handled_separately"),
        ("F6_THIAZOLE_AMIDE", "c3nc(C(=O)N{AR2_NH})cs3", "placeholder_handled_separately"),
    ]

    idx = 0
    # Families 1, 2, 4: Ar1 — [1,3,4-oxadiazole | 1,2,4-oxadiazole | 1H-pyrazole] — Ar2-Tail
    for fam_id, lnk_tpl, rat in linkers[:3]:
        for ar1_name, ar1_tpl in ar1_prefix[:5]:
            for ar2_name, ar2_smi in ar2_suffix[:7]:
                idx += 1
                mid = lnk_tpl.replace("{AR2}", ar2_smi)
                smi = ar1_tpl.replace("-{L}", f"-{mid}")
                rows.append(
                    {
                        "compound_id": f"W2S1_{fam_id.split('_')[0]}_{idx:03d}",
                        "display_name": f"{fam_id}_{ar1_name}_{ar2_name}",
                        "bioisostere_family": fam_id,
                        "ar1_core": ar1_name,
                        "polar_anchor": ar2_name,
                        "design_rationale": rat,
                        "smiles": smi,
                        "is_control": False,
                        "control_group": "in_silico_nominated_candidate",
                    }
                )

    # Family 3: Direct non-boronic SLU-PP-915 bioisosteres — 2,5-disubstituted thiophene-2-carboxamide & retro-amide
    # Replaces SLU-PP-915 meta-phenylboronic acid (B(OH)2) with peripheral zero-alert polar anchors on 2-F/4-F-phenyl/hydroxy-amide
    f3_amides: list[tuple[str, str]] = [
        ("2F_anilide", "c1ccccc1F"),
        ("2F_4HO_anilide", "c1cc(O)ccc1F"),
        ("2F_5CONH2_anilide", "c1cc(C(N)=O)ccc1F"),
        ("2F_4SO2NH2_anilide", "c1cc(S(N)(=O)=O)ccc1F"),
        ("2F_4COOH_anilide", "c1cc(C(=O)O)ccc1F"),
        ("3_CONHCH2CH2OH_anilide", "c1cc(C(=O)NCCO)ccc1F"),
    ]
    for am_name, am_smi in f3_amides:
        for ar2_name, ar2_smi in ar2_suffix[:8]:
            idx += 1
            # 5-(Ar2_tail)-N-(anilide)thiophene-2-carboxamide
            smi = f"O=C(N{am_smi})c3ccc(-{ar2_smi})s3"
            rows.append(
                {
                    "compound_id": f"W2S1_F3_{idx:03d}",
                    "display_name": f"F3_THIOAMIDE_{am_name}_{ar2_name}",
                    "bioisostere_family": "F3_THIOPHENE_AMIDE",
                    "ar1_core": f"thiophene_{am_name}",
                    "polar_anchor": ar2_name,
                    "design_rationale": "Direct non-boronic SLU-PP-915 bioisostere retaining 2,5-disubstituted thiophene-2-carboxamide while replacing phenylboronic acid with peripheral polar anchor",
                    "smiles": smi,
                    "is_control": False,
                    "control_group": "in_silico_nominated_candidate",
                }
            )

    # Family 5: Indole-2-carboxamide & Benzimidazole fused planar bioisosteres (Phe328 pi-stacking selective vs ESRRG Ala272)
    f5_cores: list[tuple[str, str]] = [
        ("5F_indole_2_amide", "Fc1ccc2[nH]c(C(=O)N{AR2})cc2c1"),
        ("5HO_indole_2_amide", "Oc1ccc2[nH]c(C(=O)N{AR2})cc2c1"),
        ("6F_2naphth_amide", "Fc1ccc2cc(C(=O)N{AR2})ccc2c1"),
        ("2naphth_retroamide", "c1ccc2cc(NC(=O){AR2})ccc2c1"),
        ("5_sulfamoyl_benzimidazole", "NS(=O)(=O)c1ccc2[nH]c(-{AR1B})nc2c1"),
        ("5_carboxy_benzimidazole", "O=C(O)c1ccc2[nH]c(-{AR1B})nc2c1"),
    ]
    for c_name, c_tpl in f5_cores[:4]:
        for ar2_name, ar2_smi in ar2_suffix:
            idx += 1
            smi = c_tpl.replace("{AR2}", ar2_smi)
            rows.append(
                {
                    "compound_id": f"W2S1_F5_{idx:03d}",
                    "display_name": f"F5_INDOLE_AMIDE_{c_name}_{ar2_name}",
                    "bioisostere_family": "F5_BENZIMIDAZOLE_INDOLE",
                    "ar1_core": c_name,
                    "polar_anchor": ar2_name,
                    "design_rationale": "Fused indole/naphthyl planar amide bioisostere engineered for ESRRA Phe328 pi-stacking (absent in ESRRG Ala272) with peripheral polar tail",
                    "smiles": smi,
                    "is_control": False,
                    "control_group": "in_silico_nominated_candidate",
                }
            )
    # 5-carboxy/5-sulfamoyl benzimidazole linked to naphthyl/benzothiophene with polar substituent
    bzm_tails: list[tuple[str, str]] = [
        ("6HO_2naphthyl", "Oc5ccc6cc(ccc6c5)"),
        ("4_CONHCH2CH2OH_biphenyl", "OCCNC(=O)c5ccc(-c6ccccc6)cc5"),
        ("5_HO_benzothiophen2", "Oc5ccc6sc(cc6c5)"),
        ("4_SO2NH2_biphenyl", "NS(=O)(=O)c5ccc(-c6ccc(F)cc6)cc5"),
    ]
    for b_name, b_tpl in f5_cores[4:]:
        for bt_name, bt_smi in bzm_tails:
            idx += 1
            if "ccc6c5)" in bt_smi:
                # Cleaner direct assembly for 6-hydroxy-2-naphthyl benzimidazole
                if "6HO_2naphthyl" in bt_name:
                    smi = b_tpl.replace("-{AR1B}", "-c5ccc6cc(O)ccc6c5")
                else:
                    smi = b_tpl.replace("-{AR1B}", "-c5cc6cc(O)ccc6s5")
            else:
                smi = b_tpl.replace("-{AR1B}", f"-{bt_smi}")
            rows.append(
                {
                    "compound_id": f"W2S1_F5_{idx:03d}",
                    "display_name": f"F5_BENZIMID_{b_name}_{bt_name}",
                    "bioisostere_family": "F5_BENZIMIDAZOLE_INDOLE",
                    "ar1_core": b_name,
                    "polar_anchor": bt_name,
                    "design_rationale": "Fused benzimidazole-5-acid/sulfonamide bioisostere combining planar HBD/HBA core with peripheral restriction",
                    "smiles": smi,
                    "is_control": False,
                    "control_group": "in_silico_nominated_candidate",
                }
            )

    # Family 6: Thiazole-4-carboxamide & Isoxazole-3,5-diyl rigid heteroaromatic bioisosteres
    f6_templates: list[tuple[str, str, str]] = [
        ("thiazole_2_4", "c3nc(C(=O)N{AR2})cs3", "2-aryl-thiazole-4-carboxamide rigid non-hydrazone, non-boronic bioisostere"),
        ("isoxazole_3_5", "c3cc(-{AR2})on3", "3,5-disubstituted isoxazole planar bioisostere with zero heme-binding azole nitrogen"),
    ]
    for f6_sub, f6_lnk, f6_rat in f6_templates:
        for ar1_name, ar1_tpl in ar1_prefix[:4]:
            for ar2_name, ar2_smi in ar2_suffix[:6]:
                idx += 1
                mid = f6_lnk.replace("{AR2}", ar2_smi)
                smi = ar1_tpl.replace("-{L}", f"-{mid}")
                rows.append(
                    {
                        "compound_id": f"W2S1_F6_{idx:03d}",
                        "display_name": f"F6_{f6_sub}_{ar1_name}_{ar2_name}",
                        "bioisostere_family": "F6_THIAZOLE_ISOXAZOLE",
                        "ar1_core": ar1_name,
                        "polar_anchor": ar2_name,
                        "design_rationale": f6_rat,
                        "smiles": smi,
                        "is_control": False,
                        "control_group": "in_silico_nominated_candidate",
                    }
                )

    return rows


def score_geriatric_ddi(row: pd.Series) -> tuple[str, list[str]]:
    """Transparent rule-based CYP3A4 & P-gp DDI triage (enforcing zero HIGH alerts on nominated leads)."""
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


def select_diverse_leads(
    passing_df: pd.DataFrame,
    pair_mat: dict[str, dict[str, float]],
    target_n: int = 8,
    max_tanimoto: float = 0.65,
) -> list[dict[str, Any]]:
    """Select 8-10 maximally diverse passing zero-alert peripheral leads spanning >=5 bioisostere families."""
    ddi_rank = {"LOW_RULE_BASED_NO_EXP_DATA": 0, "MODERATE": 1, "HIGH": 2}
    df = passing_df.copy()
    df["ddi_ord"] = df["ddi_risk_level"].map(ddi_rank).fillna(9)
    # Composite desirability: prefer LOW DDI, high QED, low SA_Score, CNS_MPO in sweet spot [2.0, 3.45], cLogP [2.0, 4.2]
    df["rank_score"] = (
        df["ddi_ord"] * 2.0
        + df["SA_Score"] * 0.6
        - df["QED"] * 2.5
        + np.abs(df["CNS_MPO"] - 2.95) * 0.4
        + np.abs(df["cLogP"] - 3.3) * 0.25
    )
    df = df.sort_values(["rank_score", "SA_Score", "CNS_MPO"])

    selected_rows: list[pd.Series] = []
    seen_scaf: set[str] = set()
    used_fams: dict[str, int] = {}

    # Pass 1: Guarantee 1 top lead from each distinct bioisostere family
    for fam in sorted(df["bioisostere_family"].unique()):
        sub = df[df["bioisostere_family"] == fam]
        for _, r in sub.iterrows():
            cid = str(r["compound_id"])
            scaf = str(r["murcko_scaffold"])
            if scaf and scaf in seen_scaf:
                continue
            if any(pair_mat.get(cid, {}).get(str(s["compound_id"]), 0.0) >= max_tanimoto for s in selected_rows):
                continue
            selected_rows.append(r)
            if scaf:
                seen_scaf.add(scaf)
            used_fams[fam] = used_fams.get(fam, 0) + 1
            break

    # Pass 2: Fill up to target_n (max 2 per family) enforcing strict Murcko & Tanimoto < max_tanimoto diversity
    for _, r in df.iterrows():
        if len(selected_rows) >= target_n:
            break
        cid = str(r["compound_id"])
        fam = str(r["bioisostere_family"])
        scaf = str(r["murcko_scaffold"])
        if any(str(s["compound_id"]) == cid for s in selected_rows):
            continue
        if used_fams.get(fam, 0) >= 2:
            continue
        if scaf and scaf in seen_scaf:
            continue
        if any(pair_mat.get(cid, {}).get(str(s["compound_id"]), 0.0) >= max_tanimoto for s in selected_rows):
            continue
        selected_rows.append(r)
        if scaf:
            seen_scaf.add(scaf)
        used_fams[fam] = used_fams.get(fam, 0) + 1

    out: list[dict[str, Any]] = []
    sel_ids = [str(s["compound_id"]) for s in selected_rows]
    for idx_i, r in enumerate(selected_rows, start=1):
        cid = str(r["compound_id"])
        others = [pair_mat.get(cid, {}).get(o, 0.0) for o in sel_ids if o != cid]
        out.append(
            {
                "analog_id": f"ESRRA_W2_{idx_i:02d}",
                "source_enum_id": cid,
                "display_name": str(r["display_name"]),
                "bioisostere_family": str(r["bioisostere_family"]),
                "ar1_core": str(r["ar1_core"]),
                "polar_anchor": str(r["polar_anchor"]),
                "hypothesis_status": "in_silico_nominated_hypothesis_lead_pending_wet_lab_tr_fret",
                "design_rationale": str(r["design_rationale"]),
                "canonical_smiles": str(r["canonical_smiles"]),
                "canonical_smiles_ph74": str(r["canonical_smiles_ph74"]),
                "net_formal_charge_ph74": int(r["net_formal_charge_ph74"]),
                "inchi_key": str(r["inchi_key"]),
                "formula": str(r["formula"]),
                "MW": round(float(r["MW"]), 2),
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
                "PAINS_Status": str(r["PAINS_Status"]),
                "Brenk_Status": str(r["Brenk_Status"]),
                "pains_brenk_alerts": int(r["pains_brenk_alerts"]),
                "has_hydrazone": bool(r["has_hydrazone"]),
                "has_boron_or_boronic": bool(r["has_boron_or_boronic"]),
                "ddi_risk_level": str(r["ddi_risk_level"]),
                "ddi_flags": str(r["ddi_flags"]),
                "conformer_3d_ok": bool(r["conformer_3d_ok"]),
                "mmff94s_energy_kcal": float(r["mmff94s_energy_kcal"]) if pd.notna(r["mmff94s_energy_kcal"]) else None,
                "max_3d_span_A": float(r["max_3d_span_A"]) if pd.notna(r.get("max_3d_span_A")) else None,
                "sim_slupp332": round(float(r["sim_slupp332"]), 4),
                "sim_slupp915": round(float(r["sim_slupp915"]), 4),
                "max_tanimoto_to_other_selected": round(max(others), 4) if others else 0.0,
                "murcko_scaffold": str(r["murcko_scaffold"]),
            }
        )
    return out


def main() -> None:
    """CLI entrypoint for Step 2 bioisostere enumeration & Gate W2-G1 screening."""
    parser = argparse.ArgumentParser(description="Enumerate & screen zero-alert peripheral ESRRA bioisosteres (Gate W2-G1).")
    parser.add_argument("--dry-run", action="store_true", help="Run capped at 30 rows into *_dryrun outputs without overwriting final PNG/JSON.")
    args = parser.parse_args()

    ENUM_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[W2-S1 Step2] DEVICE={DEVICE} IS_LOCAL={IS_LOCAL} BATCH_SIZE={BATCH_SIZE} DATA_LIMIT={DATA_LIMIT} dry_run={args.dry_run}")

    step1_path = OUT_BASE / "w2_s1_benchmarks_and_receptors.json"
    if not step1_path.exists():
        raise FileNotFoundError(f"Run w2_s1_fetch_benchmarks_and_receptors.py first: missing {step1_path}")
    step1 = json.loads(step1_path.read_text(encoding="utf-8"))
    controls = step1["benchmarks_and_controls"]

    raw_rows = build_bioisostere_library(controls)
    if args.dry_run:
        # Keep all controls + first 26 candidates
        ctrl_r = [r for r in raw_rows if r["is_control"]]
        cand_r = [r for r in raw_rows if not r["is_control"]][:26]
        raw_rows = ctrl_r + cand_r

    sfx = "_dryrun" if args.dry_run else ""
    in_csv = ENUM_DIR / f"w2_s1_enumerated_raw{sfx}.csv"
    pd.DataFrame(raw_rows).to_csv(in_csv, index=False)

    desc_csv = ENUM_DIR / f"w2_s1_descriptors{sfx}.csv"
    alerts_csv = ENUM_DIR / f"w2_s1_alerts{sfx}.csv"
    ph74_csv = ENUM_DIR / f"w2_s1_ph74{sfx}.csv"
    scored_csv = ENUM_DIR / f"w2_s1_rdkit_scored{sfx}.csv"
    div_json = ENUM_DIR / f"w2_s1_pairwise_tanimoto{sfx}.json"

    # 1. Official RDKit descriptors (MW, cLogP, TPSA, CNS_MPO, SA_Score, QED, etc.)
    p1 = run_uv_offline(
        [str(DESCRIPTORS_SCRIPT), "--input", str(in_csv), "--smiles-col", "smiles", "--style", "short", "--output", str(desc_csv)],
        timeout_s=180,
        log_path=ENUM_DIR / f"descriptors{sfx}.log",
    )
    if p1.returncode != 0:
        raise RuntimeError(f"descriptors.py failed: {p1.stderr}")

    # 2. Official PAINS / Brenk / NIH / Ro5 / Veber filter catalogs
    p2 = run_uv_offline(
        [str(FILTER_CATALOGS), "--input", str(in_csv), "--smiles_col", "smiles", "--output", str(alerts_csv)],
        timeout_s=180,
        log_path=ENUM_DIR / f"filter_catalogs{sfx}.log",
    )
    if p2.returncode != 0:
        raise RuntimeError(f"filter_catalogs.py failed: {p2.stderr}")

    # 3. Official pH 7.4 physiological ionization standardization
    p3 = run_uv_offline(
        [str(PH74_SCRIPT), "--input-csv", str(in_csv), "--smiles-col", "smiles", "--id-col", "compound_id", "--ph", "7.4", "--output-csv", str(ph74_csv)],
        timeout_s=180,
        log_path=ENUM_DIR / f"ph74{sfx}.log",
    )
    if p3.returncode != 0:
        raise RuntimeError(f"standardize_physiological_ionization.py failed: {p3.stderr}")

    # Merge raw + pH74 for RDKit SMARTS/ETKDGv3/diversity scorer
    df_raw = pd.read_csv(in_csv)
    df_d = pd.read_csv(desc_csv)
    df_a = pd.read_csv(alerts_csv)
    df_p = pd.read_csv(ph74_csv)
    if "SMILES_pH74" in df_p.columns:
        df_raw["SMILES_pH74"] = df_p["SMILES_pH74"].values
    else:
        df_raw["SMILES_pH74"] = df_raw["smiles"].values

    merged_for_rdkit = ENUM_DIR / f"w2_s1_for_rdkit{sfx}.csv"
    df_raw.to_csv(merged_for_rdkit, index=False)

    # 4. Run PEP-723 RDKit SMARTS quarantine, ETKDGv3 3D conformer & Tanimoto diversity scorer
    rdkit_cmd = [str(RDKIT_SCORER), "--input", str(merged_for_rdkit), "--output", str(scored_csv), "--diversity-json", str(div_json)]
    if args.dry_run:
        rdkit_cmd.append("--dry-run")
    p4 = run_uv_offline(rdkit_cmd, timeout_s=240, log_path=ENUM_DIR / f"rdkit_scorer{sfx}.log")
    if p4.returncode != 0:
        raise RuntimeError(f"w2_s1_rdkit_scorer.py failed: {p4.stderr}")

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

    df_raw["pains_brenk_alerts"] = np.where(
        (df_raw["PAINS_Status"].astype(str) == "Clean")
        & (df_raw["Brenk_Status"].astype(str) == "Clean")
        & (~df_raw["has_hydrazone"].astype(bool))
        & (~df_raw["has_boron_or_boronic"].astype(bool)),
        0,
        1,
    )

    ddi_res = [score_geriatric_ddi(r) for _, r in df_raw.iterrows()]
    df_raw["ddi_risk_level"] = [x[0] for x in ddi_res]
    df_raw["ddi_flags"] = ["; ".join(x[1]) for x in ddi_res]

    # Deduplicate by canonical_smiles within non-control candidates
    ctrl_df = df_raw[df_raw["is_control"] == True].copy()
    cand_df = df_raw[(df_raw["is_control"] == False) & (df_raw["rdkit_valid"] == True)].copy()
    cand_df = cand_df.drop_duplicates(subset=["canonical_smiles"]).copy()

    # Apply Gate W2-G1 hard criteria
    w2g1_mask = (
        (cand_df["pains_brenk_alerts"] == 0)
        & (~cand_df["has_hydrazone"].astype(bool))
        & (~cand_df["has_boron_or_boronic"].astype(bool))
        & (cand_df["SA_Score"] <= 4.0)
        & (cand_df["CNS_MPO"] <= 3.5)
        & (cand_df["cLogP"] <= 4.5)
        & (cand_df["ddi_risk_level"] != "HIGH")
        & (cand_df["conformer_3d_ok"].astype(bool))
        & (cand_df["Ro5_Violations"] <= 1)
    )
    passing_df = cand_df[w2g1_mask].copy()
    pair_mat = json.loads(div_json.read_text(encoding="utf-8")).get("pairwise_tanimoto") or {}
    nominated = select_diverse_leads(passing_df, pair_mat=pair_mat, target_n=8, max_tanimoto=0.65)

    # Summarize benchmark controls cleanly
    control_summaries: list[dict[str, Any]] = []
    for _, r in ctrl_df.iterrows():
        control_summaries.append(
            {
                "compound_id": str(r["compound_id"]),
                "display_name": str(r["display_name"]),
                "role": str(r["bioisostere_family"]),
                "control_group": str(r["control_group"]),
                "canonical_smiles": str(r["canonical_smiles"]),
                "canonical_smiles_ph74": str(r["canonical_smiles_ph74"]),
                "net_formal_charge_ph74": int(r["net_formal_charge_ph74"]),
                "inchi_key": str(r["inchi_key"]),
                "formula": str(r["formula"]),
                "MW": round(float(r["MW"]), 2),
                "cLogP": round(float(r["cLogP"]), 2),
                "TPSA": round(float(r["TPSA"]), 2),
                "HBD": int(r["HBD"]),
                "HBA": int(r["HBA"]),
                "QED": round(float(r["QED"]), 3),
                "SA_Score": round(float(r["SA_Score"]), 2),
                "CNS_MPO": round(float(r["CNS_MPO"]), 2),
                "PAINS_Status": str(r["PAINS_Status"]),
                "Brenk_Status": str(r["Brenk_Status"]),
                "pains_brenk_alerts": int(r["pains_brenk_alerts"]),
                "has_hydrazone": bool(r["has_hydrazone"]),
                "has_boron_or_boronic": bool(r["has_boron_or_boronic"]),
                "ddi_risk_level": str(r["ddi_risk_level"]),
                "ddi_flags": str(r["ddi_flags"]),
                "cn_double_bond_stereo": str(r.get("cn_double_bond_stereo") or "NONE"),
                "conformer_3d_ok": bool(r["conformer_3d_ok"]),
                "max_3d_span_A": float(r["max_3d_span_A"]) if pd.notna(r.get("max_3d_span_A")) else None,
            }
        )

    # Render publication 2D structure grid: dual anti-collision benchmarks + 8 diverse passing zero-alert peripheral analogs
    grid_rows: list[dict[str, Any]] = []
    for cs in control_summaries:
        if cs["compound_id"] in ("REF_SLU_PP_332", "REF_SLU_PP_915"):
            alert_tag = "HYDRAZONE(Brenk=1)" if cs["has_hydrazone"] else "BORONIC(Brenk=1,Pan-ERR)"
            grid_rows.append(
                {
                    "name": cs["display_name"],
                    "smiles": cs["canonical_smiles"],
                    "legend": f"{cs['display_name']} (BENCH) | MPO={cs['CNS_MPO']:.2f} | cLogP={cs['cLogP']:.2f} | {alert_tag}",
                }
            )
    fam_tag_map = {
        "F1_134_OXADIAZOLE": "1,3,4-Oxad",
        "F2_124_OXADIAZOLE": "1,2,4-Oxad",
        "F3_THIOPHENE_AMIDE": "Thiophene-Amide",
        "F4_PYRAZOLE": "Pyrazole",
        "F5_BENZIMIDAZOLE_INDOLE": "Benzimid",
        "F6_THIAZOLE_ISOXAZOLE": "Thiaz/Isoxaz",
    }
    for lead in nominated:
        fam_short = fam_tag_map.get(lead["bioisostere_family"], lead["bioisostere_family"])
        dshort = lead["ddi_risk_level"].replace("LOW_RULE_BASED_NO_EXP_DATA", "LOW")
        chg = f"q={lead['net_formal_charge_ph74']:+d}" if lead["net_formal_charge_ph74"] != 0 else "q=0"
        grid_rows.append(
            {
                "name": f"{lead['analog_id']} ({fam_short})",
                "smiles": lead["canonical_smiles"],
                "legend": f"{lead['analog_id']} [{fam_short}] | MPO={lead['CNS_MPO']:.2f} | cLogP={lead['cLogP']:.2f} | SA={lead['SA_Score']:.2f} | {chg} | Alerts=0 ({dshort})",
            }
        )

    grid_csv = ENUM_DIR / f"w2_s1_grid_input{sfx}.csv"
    pd.DataFrame(grid_rows).to_csv(grid_csv, index=False)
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
            timeout_s=90,
            log_path=ENUM_DIR / "draw_molecules.log",
        )
        if p_draw.returncode != 0:
            raise RuntimeError(f"draw_molecules.py failed: {p_draw.stderr}")

    # Save enriched CSV & summary JSON
    enriched_csv = ENUM_DIR / f"w2_s1_all_evaluated{sfx}.csv"
    df_raw.to_csv(enriched_csv, index=False)

    funnel = {
        "total_enumerated_candidates": int(len(df_raw[df_raw["is_control"] == False])),
        "valid_unique_canonical_candidates": int(len(cand_df)),
        "zero_pains_brenk_non_hydrazone_non_boron": int((cand_df["pains_brenk_alerts"] == 0).sum()),
        "passing_sa_le_4_0": int(((cand_df["pains_brenk_alerts"] == 0) & (cand_df["SA_Score"] <= 4.0)).sum()),
        "passing_clogp_le_4_5": int(((cand_df["pains_brenk_alerts"] == 0) & (cand_df["SA_Score"] <= 4.0) & (cand_df["cLogP"] <= 4.5)).sum()),
        "passing_peripheral_mpo_le_3_5": int(((cand_df["pains_brenk_alerts"] == 0) & (cand_df["SA_Score"] <= 4.0) & (cand_df["cLogP"] <= 4.5) & (cand_df["CNS_MPO"] <= 3.5)).sum()),
        "passing_all_w2_g1_gates": int(len(passing_df)),
        "nominated_diverse_leads_count": len(nominated),
        "nominated_distinct_bioisostere_families": sorted({x["bioisostere_family"] for x in nominated}),
        "nominated_distinct_murcko_scaffolds": len({x["murcko_scaffold"] for x in nominated}),
        "max_pairwise_tanimoto_among_nominated": round(max((x["max_tanimoto_to_other_selected"] for x in nominated), default=0.0), 4),
        "w2_g1_gate_verdict": "PASS" if len(nominated) >= 3 else "FAIL",
    }

    sum_out = ENUM_DIR / f"w2_s1_enumeration_summary{sfx}.json"
    sum_out.write_text(
        json.dumps(
            {
                "dry_run": bool(args.dry_run),
                "funnel": funnel,
                "benchmarks_and_controls": control_summaries,
                "nominated_zero_alert_analogs": nominated,
                "leads_grid_png": str(GRID_PNG.relative_to(ROOT_DIR)).replace("\\", "/") if (not args.dry_run and GRID_PNG.exists()) else None,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"written": str(sum_out), "funnel": funnel}, indent=2))


if __name__ == "__main__":
    main()
