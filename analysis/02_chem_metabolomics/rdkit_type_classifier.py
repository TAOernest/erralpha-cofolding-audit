# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "rdkit",
#     "pandas",
#     "numpy",
# ]
# ///
"""RDKit SMARTS warhead, Murcko scaffold, and Type I-IV Morgan-FP similarity classifier.

Designed to run via `uv run` with cached RDKit/pandas/numpy while respecting
local Ultrabook guards, full type hints, and --dry-run mode.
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
    "has_boronic_acid": "[B]([OX2H1,OX1-])[OX2H1,OX1-]",
    "has_hydroxamic_acid": "[CX3](=[OX1])[NX3H1][OX2H1]",
    "has_phospho_acid": "[PX4](=[OX1])([OX2H1,OX1-])",
    "has_thiol": "[SX2H1]",
    "has_carboxylic_acid": "[CX3](=[OX1])[OX2H1,OX1-]",
    "has_tetrazole": "[c,n]1nnnn1",
    "has_acylsulfonamide": "[CX3](=[OX1])[NX3H1][SX4](=[OX1])(=[OX1])",
    "has_cyp_azole": "[nX2]1[c,n][c,n][c,n][c,n]1",
    "has_unhindered_pyridine": "[nX2]1[cH]c[cH,n]c[cH]1",
    "has_imidazo_pyridine": "c1ccn2ccnc2c1",
    "has_basic_amine": "[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(N[a]);!$(N=*)]",
    "has_pf8380_carbamate_tail": "O=C(OCc1cc(Cl)cc(Cl)c1)N1CCCCC1",
    "has_cyclic_zbg_bioisostere": "[#6]1~[#6]~[#7H1]~[#6](=[#8])~[#16,#8]1",
    "has_benzoxazolone_zbg": "c1ccc2[nH]c(=O)[o,s]c2c1",
    "has_steroid_bile_core": "[#6]12~[#6]~[#6]~[#6]3~[#6](~[#6]1~[#6]~[#6]~[#6]2)~[#6]~[#6]~[#6]4~[#6]~[#6]~[#6]~[#6]~[#6]34",
}


def compile_smarts() -> dict[str, Chem.Mol]:
    """Compile RDKit SMARTS queries once."""
    compiled: dict[str, Chem.Mol] = {}
    for key, sma in SMARTS_DEFS.items():
        pat = Chem.MolFromSmarts(sma)
        if pat is None:
            raise ValueError(f"Invalid SMARTS pattern for {key}: {sma}")
        compiled[key] = pat
    return compiled


def classify_compounds(
    input_csv: Path,
    benchmarks_json: Path,
    output_csv: Path,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Classify all ENPP2 compounds with SMARTS warheads, scaffolds, and exemplar Tanimoto."""
    df = pd.read_csv(input_csv)
    if dry_run and DATA_LIMIT is not None and len(df) > DATA_LIMIT:
        df = df.head(DATA_LIMIT).copy()

    patterns = compile_smarts()
    fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    bench_raw = json.loads(benchmarks_json.read_text(encoding="utf-8"))
    bench_fps: dict[str, Any] = {}
    for b in bench_raw:
        smi = str(b.get("canonical_smiles") or "")
        if smi:
            bmol = Chem.MolFromSmiles(smi)
            if bmol is not None:
                bench_fps[str(b["label"])] = fp_gen.GetFingerprint(bmol)

    type1_refs = [k for k in ("PF-8380", "HA-130", "HA-155") if k in bench_fps]
    type2_refs = [k for k in ("PAT-048",) if k in bench_fps]
    type3_refs = [k for k in ("PAT-347", "Cudetaxestat", "PAT-505") if k in bench_fps]
    ziri_refs = [k for k in ("Ziritaxestat",) if k in bench_fps]
    type4_alt_refs = [k for k in ("IOA-289", "BBT-877") if k in bench_fps]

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
            rec["has_boronic_acid"]
            or rec["has_hydroxamic_acid"]
            or rec["has_phospho_acid"]
            or rec["has_thiol"]
        )
        rec["has_acid_or_isostere"] = bool(
            rec["has_carboxylic_acid"] or rec["has_tetrazole"] or rec["has_acylsulfonamide"]
        )

        fp = fp_gen.GetFingerprint(mol)

        def max_sim(ref_keys: list[str]) -> tuple[float, str]:
            best_s = 0.0
            best_k = ""
            for rk in ref_keys:
                s = float(DataStructs.TanimotoSimilarity(fp, bench_fps[rk]))
                if s > best_s:
                    best_s = s
                    best_k = rk
            return round(best_s, 4), best_k

        s1, r1 = max_sim(type1_refs)
        s2, r2 = max_sim(type2_refs)
        s3, r3 = max_sim(type3_refs)
        sz, rz = max_sim(ziri_refs)
        s4a, r4a = max_sim(type4_alt_refs)

        rec["max_sim_type1"] = s1
        rec["closest_type1_ref"] = r1
        rec["max_sim_type2"] = s2
        rec["closest_type2_ref"] = r2
        rec["max_sim_type3"] = s3
        rec["closest_type3_ref"] = r3
        rec["sim_ziritaxestat"] = sz
        rec["max_sim_type4_alt"] = s4a
        rec["closest_type4_alt_ref"] = r4a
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
    parser = argparse.ArgumentParser(description="RDKit SMARTS & Morgan-FP classifier for ENPP2.")
    parser.add_argument("--input", required=True, type=Path, help="Input CSV with smiles column.")
    parser.add_argument("--benchmarks", required=True, type=Path, help="Clinical benchmarks JSON.")
    parser.add_argument("--output", required=True, type=Path, help="Output classification CSV.")
    parser.add_argument("--dry-run", action="store_true", help="Cap input rows at DATA_LIMIT.")
    args = parser.parse_args()

    summary = classify_compounds(
        input_csv=args.input,
        benchmarks_json=args.benchmarks,
        output_csv=args.output,
        dry_run=bool(args.dry_run),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
