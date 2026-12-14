# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "rdkit",
#     "pandas",
#     "numpy",
# ]
# ///
"""RDKit SMARTS warhead, Murcko scaffold, ZBG/covalent & inverse-agonist similarity classifier for Wave 1C Branch 2.

Executes via `uv run --offline` with local Ultrabook guards, full Type Hints, and non-destructive --dry-run mode.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

# 1. Environment Detection (Windows = Local Laptop)
IS_LOCAL: bool = os.name == "nt"

# 2. Device Selection (CPU-only RDKit graph hashing)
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

SMARTS_DEFS: dict[str, str] = {
    "has_hydroxamic_acid": "[CX3](=[OX1])[NX3H1][OX2H1]",
    "has_boronic_acid": "[B]([OX2H1,OX1-])[OX2H1,OX1-]",
    "has_phospho_acid": "[PX4](=[OX1])([OX2H1,OX1-])",
    "has_thiol": "[SX2H1]",
    "has_carboxylic_acid": "[CX3](=[OX1])[OX2H1,OX1-]",
    "has_cyanopyrrolidine_nitrile": "N#C[C]1[C,N][C][C][N]1",
    "has_nitrile": "[CX2]#[NX1]",
    "has_acrylamide_warhead": "[CX3]=[CX3][CX3](=[OX1])[NX3]",
    "has_thiazolidinedione": "O=C1[NH,N]C(=O)CS1",
    "has_cyp_azole": "[nX2]1[c,n][c,n][c,n][c,n]1",
    "has_unhindered_pyridine": "[nX2]1[cH]c[cH,n]c[cH]1",
    "has_basic_amine": "[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(N[a]);!$(N=*)]",
    "has_steroid_bile_core": "[#6]12~[#6]~[#6]~[#6]3~[#6](~[#6]1~[#6]~[#6]~[#6]2)~[#6]~[#6]~[#6]4~[#6]~[#6]~[#6]~[#6]~[#6]34",
}

# 5FB diaryl ether inverse agonist from banned PDB 3K6P (reference only for similarity exclusion)
BANNED_5FB_SMILES: str = "COc1cc(Oc2ccc(C#N)cc2C(F)(F)F)ccc1CC1SC(=O)NC1=O"


def compile_smarts() -> dict[str, Chem.Mol]:
    """Compile SMARTS patterns once."""
    out: dict[str, Chem.Mol] = {}
    for k, sma in SMARTS_DEFS.items():
        pat = Chem.MolFromSmarts(sma)
        if pat is None:
            raise ValueError(f"Invalid SMARTS {k}: {sma}")
        out[k] = pat
    return out


def classify_5hub_compounds(
    input_csv: Path,
    benchmarks_json: Path,
    output_csv: Path,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Featurize SMARTS liabilities, Murcko scaffolds, and benchmark Tanimoto similarities."""
    df = pd.read_csv(input_csv)
    if dry_run and DATA_LIMIT is not None and len(df) > DATA_LIMIT:
        df = df.head(DATA_LIMIT).copy()

    patterns = compile_smarts()
    fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    bench_list = json.loads(benchmarks_json.read_text(encoding="utf-8"))
    bench_fps: dict[str, Any] = {}
    for b in bench_list:
        smi = str(b.get("canonical_smiles") or "")
        if smi:
            m = Chem.MolFromSmiles(smi)
            if m is not None:
                bench_fps[str(b["label"])] = fp_gen.GetFingerprint(m)

    m5fb = Chem.MolFromSmiles(BANNED_5FB_SMILES)
    if m5fb is not None:
        bench_fps["5FB_3K6P_BANNED"] = fp_gen.GetFingerprint(m5fb)

    rows_out: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        smi = str(row.get("smiles") or "")
        mol = Chem.MolFromSmiles(smi)
        rec: dict[str, Any] = {"name": str(row.get("name") or "")}
        if mol is None:
            rec["rdkit_valid"] = False
            rec["canonical_smiles_rdkit"] = ""
            rec["murcko_scaffold"] = ""
            rows_out.append(rec)
            continue

        rec["rdkit_valid"] = True
        rec["canonical_smiles_rdkit"] = Chem.MolToSmiles(mol, isomericSmiles=False)
        scaf = MurckoScaffold.GetScaffoldForMol(mol)
        rec["murcko_scaffold"] = Chem.MolToSmiles(scaf, isomericSmiles=False) if scaf is not None else ""
        rec["n_plus_o"] = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() in (7, 8))

        for k, pat in patterns.items():
            rec[k] = bool(mol.HasSubstructMatch(pat))

        rec["is_classical_zbg"] = bool(
            rec["has_hydroxamic_acid"]
            or rec["has_boronic_acid"]
            or rec["has_phospho_acid"]
            or rec["has_thiol"]
        )

        fp = fp_gen.GetFingerprint(mol)

        def sim_to(label: str) -> float:
            bfp = bench_fps.get(label)
            return round(float(DataStructs.TanimotoSimilarity(fp, bfp)), 4) if bfp is not None else 0.0

        rec["sim_slu_pp_332"] = sim_to("SLU-PP-332")
        rec["sim_inv_agonist_xct790_5fb"] = max(sim_to("XCT790"), sim_to("5FB_3K6P_BANNED"))
        rec["sim_uamc_1110"] = sim_to("UAMC-1110")
        rec["sim_talabostat"] = sim_to("Talabostat")
        rec["sim_imatinib"] = sim_to("Imatinib")
        rec["sim_nintedanib"] = sim_to("Nintedanib")
        rec["sim_sis3"] = sim_to("SIS3")
        rec["sim_marimastat"] = sim_to("Marimastat")
        rows_out.append(rec)

    out_df = pd.DataFrame(rows_out)
    out_df.to_csv(output_csv, index=False)
    return {
        "input_rows": len(df),
        "valid_rdkit": int(out_df["rdkit_valid"].sum()) if "rdkit_valid" in out_df else 0,
        "output_csv": str(output_csv),
        "benchmark_refs_loaded": sorted(bench_fps.keys()),
    }


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="RDKit classifier for Wave 1C Branch 2 5-hub compounds.")
    parser.add_argument("--input", required=True, type=Path, help="Input compounds CSV.")
    parser.add_argument("--benchmarks", required=True, type=Path, help="Clinical benchmarks JSON.")
    parser.add_argument("--output", required=True, type=Path, help="Output classification CSV.")
    parser.add_argument("--dry-run", action="store_true", help="Cap input rows at DATA_LIMIT.")
    args = parser.parse_args()

    res = classify_5hub_compounds(
        input_csv=args.input,
        benchmarks_json=args.benchmarks,
        output_csv=args.output,
        dry_run=bool(args.dry_run),
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
