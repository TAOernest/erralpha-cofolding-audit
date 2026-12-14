# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "rdkit",
#     "pandas",
#     "numpy",
# ]
# ///
"""Wave 2A (W2-S1 / HND-013) RDKit Structural Quarantine, pH 7.4 Verification, 3D ETKDGv3 & Diversity Scorer.

Executes offline via `uv run --offline` with local Ultrabook guards, full Type Hints, and --dry-run mode.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

# 1. Environment Detection (Windows = Local Laptop)
IS_LOCAL: bool = os.name == "nt"

# 2. Device Selection (CPU-only RDKit graph & 3D ETKDGv3 preflight)
if IS_LOCAL:
    DEVICE: str = "cpu"
else:
    DEVICE = "cpu"

# 3. Data Loading Safeguards (Prevent RAM Explosion)
if IS_LOCAL:
    BATCH_SIZE: int = 4
    NUM_WORKERS: int = 0
    DATA_LIMIT: int | None = 1000
else:
    BATCH_SIZE = 64
    NUM_WORKERS = 4
    DATA_LIMIT = None

SMARTS_QUERIES: dict[str, str] = {
    "has_hydrazone": "[#7]-[#7]=[#6]",
    "has_acylhydrazone": "[CX3](=[OX1])[NX3][NX2]=[CX3]",
    "has_boron_or_boronic": "[#5]",
    "has_thiazolidinedione": "O=C1[NH,N]C(=O)CS1",
    "has_acrylamide_or_enone": "[CX3]=[CX3][CX3](=[OX1])[#7,#8,#6]",
    "has_cyp_heme_azole": "[nX2]1[cX3][nX3][cX3][cX3]1",
    "has_triazole_ring": "[nX2]1[nX2][nX3,cX3][cX3,nX3][cX3]1",
    "has_unhindered_pyridine": "[nX2]1[cX3H1][cX3][cX3][cX3][cX3H1]1",
    "has_basic_amine": "[NX3;H2,H1,H0;!$(NC=[O,S]);!$(NS=O);!$(Nc);!$(N#*)]",
    "has_carboxylic_acid": "[CX3](=[OX1])[OX2H1,OX1-]",
    "has_sulfonamide": "[SX4](=[OX1])(=[OX1])[NX3]",
    "has_tetrazole": "c1nnn[nH,n-]1",
}


def embed_3d_preflight(smiles: str) -> tuple[bool, float | None, float | None]:
    """Validate ETKDGv3 3D conformer generation, MMFF94s/UFF relaxation, and heavy-atom 3D max span (A)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False, None, None
    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    params.maxIterations = 200
    cid = AllChem.EmbedMolecule(mol_h, params)
    if cid < 0:
        cid = AllChem.EmbedMolecule(mol_h, randomSeed=42, useRandomCoords=True)
    if cid < 0:
        return False, None, None
    energy: float | None = None
    if AllChem.MMFFHasAllMoleculeParams(mol_h):
        props = AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94s")
        if props is not None:
            ff = AllChem.MMFFGetMoleculeForceField(mol_h, props, confId=cid)
            if ff is not None:
                ff.Minimize(maxIts=300)
                energy = round(float(ff.CalcEnergy()), 2)
    if energy is None:
        ff_u = AllChem.UFFGetMoleculeForceField(mol_h, confId=cid)
        if ff_u is not None:
            ff_u.Minimize(maxIts=300)
            energy = round(float(ff_u.CalcEnergy()), 2)
    conf = mol_h.GetConformer(cid)
    heavy_pts = np.array(
        [list(conf.GetAtomPosition(a.GetIdx())) for a in mol_h.GetAtoms() if a.GetAtomicNum() > 1],
        dtype=float,
    )
    max_span: float | None = None
    if len(heavy_pts) >= 2:
        dmat = np.linalg.norm(heavy_pts[:, None, :] - heavy_pts[None, :, :], axis=-1)
        max_span = round(float(np.max(dmat)), 2)
    return True, energy, max_span


def detect_cn_double_bond_stereo(mol: Chem.Mol) -> str:
    """Detect E/Z stereochemistry on C=N double bonds (locking (E)-SLU-PP-332 vs folded (Z)-isomer)."""
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    for b in mol.GetBonds():
        if b.GetBondType() == Chem.BondType.DOUBLE:
            nums = {b.GetBeginAtom().GetAtomicNum(), b.GetEndAtom().GetAtomicNum()}
            if nums == {6, 7}:
                st = str(b.GetStereo())
                if "STEREOE" in st:
                    return "STEREOE"
                if "STEREOZ" in st:
                    return "STEREOZ"
                return st
    return "NONE"


def score_library(
    input_csv: Path,
    output_csv: Path,
    diversity_json: Path,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Score SMARTS quarantine, pH 7.4 properties, ECFP4 similarity, and ETKDGv3 conformers."""
    df = pd.read_csv(input_csv)
    if dry_run and DATA_LIMIT is not None and len(df) > min(DATA_LIMIT, 30):
        df = df.head(30).copy()

    compiled = {k: Chem.MolFromSmarts(v) for k, v in SMARTS_QUERIES.items()}
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    # Extract reference fingerprints from control rows present in CSV
    ref_fps: dict[str, Any] = {}
    for _, row in df[df["is_control"] == True].iterrows():
        rid = str(row["compound_id"])
        m = Chem.MolFromSmiles(str(row["smiles"]))
        if m is not None:
            ref_fps[rid] = mfpgen.GetFingerprint(m)

    records: list[dict[str, Any]] = []
    fp_map: dict[str, Any] = {}
    for _, row in df.iterrows():
        cid_lbl = str(row["compound_id"])
        smi = str(row["smiles"] or "")
        smi_ph74 = str(row.get("SMILES_pH74") or smi)
        mol = Chem.MolFromSmiles(smi)
        mol74 = Chem.MolFromSmiles(smi_ph74) if smi_ph74 else mol
        if mol is None:
            records.append({"compound_id": cid_lbl, "rdkit_valid": False})
            continue
        if mol74 is None:
            mol74 = mol
            smi_ph74 = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)

        can_smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        can_smi74 = Chem.MolToSmiles(mol74, canonical=True, isomericSmiles=True)
        ik = Chem.MolToInchiKey(mol)
        formula = rdMolDescriptors.CalcMolFormula(mol)
        net_chg74 = int(Chem.GetFormalCharge(mol74))
        n_plus_o = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() in (7, 8))
        scaf_mol = MurckoScaffold.GetScaffoldForMol(mol)
        scaf_smi = Chem.MolToSmiles(scaf_mol, canonical=True) if scaf_mol is not None else ""
        fp = mfpgen.GetFingerprint(mol)
        fp_map[cid_lbl] = fp

        rec: dict[str, Any] = {
            "compound_id": cid_lbl,
            "rdkit_valid": True,
            "canonical_smiles": can_smi,
            "canonical_smiles_ph74": can_smi74,
            "inchi_key": ik,
            "formula": formula,
            "net_formal_charge_ph74": net_chg74,
            "n_plus_o": n_plus_o,
            "murcko_scaffold": scaf_smi,
        }
        for k, pat in compiled.items():
            rec[k] = bool(mol.HasSubstructMatch(pat)) if pat is not None else False
        rec["sim_slupp332"] = round(float(DataStructs.TanimotoSimilarity(fp, ref_fps["REF_SLU_PP_332"])), 4) if "REF_SLU_PP_332" in ref_fps else 0.0
        rec["sim_slupp915"] = round(float(DataStructs.TanimotoSimilarity(fp, ref_fps["REF_SLU_PP_915"])), 4) if "REF_SLU_PP_915" in ref_fps else 0.0
        rec["sim_5fb"] = round(float(DataStructs.TanimotoSimilarity(fp, ref_fps["NEG_5FB_3K6P"])), 4) if "NEG_5FB_3K6P" in ref_fps else 0.0
        rec["sim_xct790"] = round(float(DataStructs.TanimotoSimilarity(fp, ref_fps["NEG_XCT790"])), 4) if "NEG_XCT790" in ref_fps else 0.0

        ok_3d, e_mmff, max_span_a = embed_3d_preflight(can_smi74)
        cn_stereo = detect_cn_double_bond_stereo(mol)
        if cid_lbl == "REF_SLU_PP_332":
            if cn_stereo != "STEREOE" or ik != "RNZIMBFHRXYRLL-XDHOZWIPSA-N" or (max_span_a or 0.0) < 13.5:
                raise ValueError(
                    f"REF_SLU_PP_332 failed (E)-stereoisomer lock: stereo={cn_stereo}, ik={ik}, span={max_span_a}A"
                )
        rec["cn_double_bond_stereo"] = cn_stereo
        rec["conformer_3d_ok"] = ok_3d
        rec["mmff94s_energy_kcal"] = e_mmff
        rec["max_3d_span_A"] = max_span_a
        records.append(rec)

    out_df = pd.DataFrame(records)
    out_df.to_csv(output_csv, index=False)

    # Save pairwise Tanimoto dictionary for non-control valid compounds so selector enforces true diversity
    cand_ids = [cid for cid in fp_map if not cid.startswith("REF_") and not cid.startswith("NEG_")]
    pair_mat: dict[str, dict[str, float]] = {}
    for i, a in enumerate(cand_ids):
        row_d: dict[str, float] = {}
        for j, b in enumerate(cand_ids):
            if i == j:
                row_d[b] = 1.0
            else:
                row_d[b] = round(float(DataStructs.TanimotoSimilarity(fp_map[a], fp_map[b])), 4)
        pair_mat[a] = row_d
    diversity_json.write_text(json.dumps({"pairwise_tanimoto": pair_mat}, indent=2), encoding="utf-8")

    return {
        "input_rows": len(df),
        "valid_rdkit": int(out_df["rdkit_valid"].sum()) if "rdkit_valid" in out_df else 0,
        "conformer_3d_ok_count": int(out_df["conformer_3d_ok"].sum()) if "conformer_3d_ok" in out_df else 0,
        "output_csv": str(output_csv),
    }


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Score W2-S1 ESRRA bioisostere library with RDKit.")
    parser.add_argument("--input", required=True, type=Path, help="Input CSV with smiles and SMILES_pH74.")
    parser.add_argument("--output", required=True, type=Path, help="Output RDKit scored CSV.")
    parser.add_argument("--diversity-json", required=True, type=Path, help="Output pairwise Tanimoto JSON.")
    parser.add_argument("--dry-run", action="store_true", help="Cap input rows for fast local validation.")
    args = parser.parse_args()

    res = score_library(args.input, args.output, args.diversity_json, dry_run=bool(args.dry_run))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
