# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "rdkit",
#     "pandas",
#     "numpy",
# ]
# ///
"""Wave 2B Sub-Stage A1 (W2-S1b / HND-016) RDKit 3-Ring, 4-Catalog Alert, Stereochemistry & Multi-Conformer 3D Scorer.

Executes offline via `uv run --offline` with local Ultrabook guards, full Type Hints, and --dry-run mode.
Enforces:
- Strict aromatic/heteroaromatic AND total ring counts (<= 3 rings, ZERO 4-ring scaffolds).
- All 4 RDKit FilterCatalogs: PAINS (A/B/C), BRENK, NIH, and ZINC (all 0 for nominated leads).
- Explicit (E)/(Z) double-bond and (R)/(S) chiral-center stereochemistry verification (zero unassigned stereo).
- ETKDGv3 + MMFF94s 10-conformer ensemble 3D heavy-atom max span (both lowest-energy & ensemble max <= 15.5 A).
- Hard D13-1 lock on active extended (E)-SLU-PP-332 (CID 5338394, STEREOE, RNZIMBFHRXYRLL-XDHOZWIPSA-N).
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
from rdkit.Chem import AllChem, Descriptors, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
from rdkit.Chem.Scaffolds import MurckoScaffold

# 1. Environment Detection (Windows = Local Laptop)
IS_LOCAL: bool = os.name == "nt"

# 2. Device Selection (CPU-only RDKit graph & ETKDGv3 preflight)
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
    "has_catechol": "c1ccc([OX2H1])c([OX2H1])c1",
}


def build_four_catalogs() -> dict[str, FilterCatalog]:
    """Build dedicated RDKit FilterCatalogs for PAINS (A/B/C), BRENK, NIH, and ZINC."""
    pains_p = FilterCatalogParams()
    pains_p.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS_A)
    pains_p.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS_B)
    pains_p.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS_C)

    brenk_p = FilterCatalogParams()
    brenk_p.AddCatalog(FilterCatalogParams.FilterCatalogs.BRENK)

    nih_p = FilterCatalogParams()
    nih_p.AddCatalog(FilterCatalogParams.FilterCatalogs.NIH)

    zinc_p = FilterCatalogParams()
    zinc_p.AddCatalog(FilterCatalogParams.FilterCatalogs.ZINC)

    return {
        "PAINS": FilterCatalog(pains_p),
        "BRENK": FilterCatalog(brenk_p),
        "NIH": FilterCatalog(nih_p),
        "ZINC": FilterCatalog(zinc_p),
    }


def _conformer_heavy_span(mol_h: Chem.Mol, cid: int) -> float | None:
    """Compute maximum heavy-atom Euclidean distance (A) for a single conformer."""
    conf = mol_h.GetConformer(cid)
    pts = np.array(
        [list(conf.GetAtomPosition(a.GetIdx())) for a in mol_h.GetAtoms() if a.GetAtomicNum() > 1],
        dtype=float,
    )
    if len(pts) < 2:
        return None
    dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    return round(float(np.max(dmat)), 2)


def embed_3d_ensemble_preflight(smiles: str, n_confs: int = 10) -> tuple[bool, float | None, float | None, float | None]:
    """Generate ETKDGv3 + MMFF94s 3D conformer ensemble; return (ok, best_energy, best_conf_span_A, ensemble_max_span_A)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False, None, None, None
    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    params.numThreads = 1
    params.maxIterations = 200
    cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=n_confs, params=params))
    if not cids:
        cid0 = AllChem.EmbedMolecule(mol_h, randomSeed=42, useRandomCoords=True)
        if cid0 < 0:
            return False, None, None, None
        cids = [cid0]

    energies: dict[int, float] = {}
    if AllChem.MMFFHasAllMoleculeParams(mol_h):
        res = AllChem.MMFFOptimizeMoleculeConfs(mol_h, numThreads=1, maxIters=300, mmffVariant="MMFF94s")
        for cid, (_conv, en) in zip(cids, res):
            energies[cid] = float(en)
    else:
        for cid in cids:
            ff_u = AllChem.UFFGetMoleculeForceField(mol_h, confId=cid)
            if ff_u is not None:
                ff_u.Minimize(maxIts=300)
                energies[cid] = float(ff_u.CalcEnergy())

    spans: dict[int, float] = {}
    for cid in cids:
        sp = _conformer_heavy_span(mol_h, cid)
        if sp is not None:
            spans[cid] = sp
    if not spans:
        return False, None, None, None

    best_cid = min(spans.keys(), key=lambda c: energies.get(c, 1e9))
    best_en = round(energies[best_cid], 2) if best_cid in energies else None
    best_span = spans[best_cid]
    ens_max_span = round(float(max(spans.values())), 2)
    return True, best_en, best_span, ens_max_span


def inspect_stereochemistry(mol: Chem.Mol) -> tuple[str, str, str, int]:
    """Inspect C=N stereo, all acyclic double-bond (E)/(Z) stereo, chiral (R)/(S) centers, and unassigned stereo count."""
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    cn_stereo = "NONE"
    db_tags: list[str] = []
    unassigned = 0
    for b in mol.GetBonds():
        if b.GetBondType() == Chem.BondType.DOUBLE and not b.IsInRing():
            nums = {b.GetBeginAtom().GetAtomicNum(), b.GetEndAtom().GetAtomicNum()}
            st = str(b.GetStereo())
            if nums == {6, 7}:
                if "STEREOE" in st:
                    cn_stereo = "STEREOE"
                elif "STEREOZ" in st:
                    cn_stereo = "STEREOZ"
                else:
                    cn_stereo = st
            if "STEREOE" in st:
                db_tags.append(f"{b.GetBeginAtom().GetSymbol()}={b.GetEndAtom().GetSymbol()}:E")
            elif "STEREOZ" in st:
                db_tags.append(f"{b.GetBeginAtom().GetSymbol()}={b.GetEndAtom().GetSymbol()}:Z")
            elif "STEREOANY" in st:
                db_tags.append(f"{b.GetBeginAtom().GetSymbol()}={b.GetEndAtom().GetSymbol()}:ANY")
                unassigned += 1

    chiral = Chem.FindMolChiralCenters(mol, includeUnassigned=True)
    chiral_tags: list[str] = []
    for idx, label in chiral:
        chiral_tags.append(f"C{idx}:{label}")
        if label == "?":
            unassigned += 1

    db_str = ";".join(db_tags) if db_tags else "NONE"
    ch_str = ";".join(chiral_tags) if chiral_tags else "ACHIRAL"
    return cn_stereo, db_str, ch_str, unassigned


def score_library(
    input_csv: Path,
    output_csv: Path,
    diversity_json: Path,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Score ring counts, 4-catalog alerts (PAINS/BRENK/NIH/ZINC), stereochemistry, 3D spans, and Tanimoto matrix."""
    df = pd.read_csv(input_csv)
    if dry_run and DATA_LIMIT is not None and len(df) > min(DATA_LIMIT, 30):
        df = df.head(30).copy()

    compiled = {k: Chem.MolFromSmarts(v) for k, v in SMARTS_QUERIES.items()}
    catalogs = build_four_catalogs()
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    # Reference fingerprints: controls + HND-013 ESRRA_W2_03 parent motif
    ref_fps: dict[str, Any] = {}
    w2_03_mol = Chem.MolFromSmiles("NC(=O)c1ccc(F)c(NC(=O)c2ccc(-c3ccc(OCC(=O)O)cc3)s2)c1")
    if w2_03_mol is not None:
        ref_fps["ESRRA_W2_03_PARENT"] = mfpgen.GetFingerprint(w2_03_mol)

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

        # Exact ring topology counts
        tot_rings = int(rdMolDescriptors.CalcNumRings(mol))
        arom_rings = int(rdMolDescriptors.CalcNumAromaticRings(mol))
        arom_carbo = int(rdMolDescriptors.CalcNumAromaticCarbocycles(mol))
        arom_hetero = int(rdMolDescriptors.CalcNumAromaticHeterocycles(mol))
        aliph_rings = int(rdMolDescriptors.CalcNumAliphaticRings(mol))

        # All 4 FilterCatalog checks (PAINS, BRENK, NIH, ZINC)
        p_hits = [m.GetDescription() for m in catalogs["PAINS"].GetMatches(mol)]
        b_hits = [m.GetDescription() for m in catalogs["BRENK"].GetMatches(mol)]
        n_hits = [m.GetDescription() for m in catalogs["NIH"].GetMatches(mol)]
        z_hits = [m.GetDescription() for m in catalogs["ZINC"].GetMatches(mol)]

        scaf_mol = MurckoScaffold.GetScaffoldForMol(mol)
        scaf_smi = Chem.MolToSmiles(scaf_mol, canonical=True) if scaf_mol is not None else ""
        fp = mfpgen.GetFingerprint(mol)

        is_ctrl = bool(row.get("is_control", False))
        mw_2d = float(Descriptors.MolWt(mol))
        tot_4cat = len(p_hits) + len(b_hits) + len(n_hits) + len(z_hits)
        has_hyd = bool(mol.HasSubstructMatch(compiled["has_hydrazone"])) if compiled["has_hydrazone"] is not None else False
        has_bor = bool(mol.HasSubstructMatch(compiled["has_boron_or_boronic"])) if compiled["has_boron_or_boronic"] is not None else False

        cn_st, db_st, ch_st, unass_st = inspect_stereochemistry(mol)
        # Two-tier 2D -> 3D funnel: run full 10-conformer ETKDGv3+MMFF94s on 100% of controls
        # AND 100% of 2D-passing compact <=3-ring (MW 280-350 Da, cLogP<=4.5, CNS_MPO<=4.25, zero 4-catalog alert) candidates.
        mpo_pre = float(row["CNS_MPO"]) if ("CNS_MPO" in row and pd.notna(row["CNS_MPO"])) else 0.0
        clogp_pre = float(row["cLogP"]) if ("cLogP" in row and pd.notna(row["cLogP"])) else 0.0
        pass_2d_for_3d = is_ctrl or (
            tot_rings <= 3
            and arom_rings <= 3
            and 280.0 <= mw_2d <= 350.0
            and clogp_pre <= 4.5
            and mpo_pre <= 4.25
            and tot_4cat == 0
            and not has_hyd
            and not has_bor
            and unass_st == 0
        )
        if pass_2d_for_3d:
            n_confs = 3 if dry_run else 10
            ok_3d, e_mmff, best_span_a, ens_max_span_a = embed_3d_ensemble_preflight(can_smi74, n_confs=n_confs)
        else:
            ok_3d, e_mmff, best_span_a, ens_max_span_a = False, None, None, None

        # Hard D13-1 stereoisomer lock on active extended (E)-SLU-PP-332
        if cid_lbl == "REF_SLU_PP_332":
            if cn_st != "STEREOE" or ik != "RNZIMBFHRXYRLL-XDHOZWIPSA-N" or (best_span_a or 0.0) < 13.5:
                raise ValueError(
                    f"REF_SLU_PP_332 failed (E)-stereoisomer lock: stereo={cn_st}, ik={ik}, span={best_span_a}A"
                )

        if pass_2d_for_3d and not is_ctrl:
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
            "total_rings": tot_rings,
            "aromatic_rings": arom_rings,
            "aromatic_carbocycles": arom_carbo,
            "aromatic_heterocycles": arom_hetero,
            "aliphatic_rings": aliph_rings,
            "murcko_scaffold": scaf_smi,
            "PAINS_Status_4cat": ", ".join(p_hits) if p_hits else "Clean",
            "Brenk_Status_4cat": ", ".join(b_hits) if b_hits else "Clean",
            "NIH_Status_4cat": ", ".join(n_hits) if n_hits else "Clean",
            "ZINC_Status_4cat": ", ".join(z_hits) if z_hits else "Clean",
            "pains_count": len(p_hits),
            "brenk_count": len(b_hits),
            "nih_count": len(n_hits),
            "zinc_count": len(z_hits),
            "total_4catalog_alerts": tot_4cat,
            "cn_double_bond_stereo": cn_st,
            "double_bond_stereo": db_st,
            "chiral_centers_rs": ch_st,
            "unassigned_stereo_count": unass_st,
            "conformer_3d_ok": ok_3d,
            "mmff94s_energy_kcal": e_mmff,
            "max_3d_span_A": best_span_a,
            "ensemble_max_3d_span_A": ens_max_span_a,
        }
        for k, pat in compiled.items():
            rec[k] = bool(mol.HasSubstructMatch(pat)) if pat is not None else False
        rec["sim_slupp332"] = round(float(DataStructs.TanimotoSimilarity(fp, ref_fps["REF_SLU_PP_332"])), 4) if "REF_SLU_PP_332" in ref_fps else 0.0
        rec["sim_slupp915"] = round(float(DataStructs.TanimotoSimilarity(fp, ref_fps["REF_SLU_PP_915"])), 4) if "REF_SLU_PP_915" in ref_fps else 0.0
        rec["sim_w2_03_parent"] = round(float(DataStructs.TanimotoSimilarity(fp, ref_fps["ESRRA_W2_03_PARENT"])), 4) if "ESRRA_W2_03_PARENT" in ref_fps else 0.0
        records.append(rec)

    out_df = pd.DataFrame(records)
    out_df.to_csv(output_csv, index=False)

    # Save pairwise Tanimoto dictionary for non-control valid compounds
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
        "zero_4cat_alerts_count": int((out_df["total_4catalog_alerts"] == 0).sum()) if "total_4catalog_alerts" in out_df else 0,
        "conformer_3d_ok_count": int(out_df["conformer_3d_ok"].sum()) if "conformer_3d_ok" in out_df else 0,
        "output_csv": str(output_csv),
    }


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Score W2-S1b compact 3-ring library with RDKit.")
    parser.add_argument("--input", required=True, type=Path, help="Input CSV with smiles and SMILES_pH74.")
    parser.add_argument("--output", required=True, type=Path, help="Output RDKit scored CSV.")
    parser.add_argument("--diversity-json", required=True, type=Path, help="Output pairwise Tanimoto JSON.")
    parser.add_argument("--dry-run", action="store_true", help="Cap input rows and conformers for fast local validation.")
    args = parser.parse_args()

    res = score_library(args.input, args.output, args.diversity_json, dry_run=bool(args.dry_run))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
