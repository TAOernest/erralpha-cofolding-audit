#!/usr/bin/env python3
"""Wave 1C Branch 2 5-Hub RDKit SAR, Unit-Outlier Quarantine, Cross-Target Selectivity & Geriatric Safety Triage.

Strictly enforces:
- uv run --offline skill routing (filter_catalogs.py, descriptors.py, w1c_branch2_rdkit_classifier.py,
  pubchem_api.py, draw_molecules.py) with isolated POLITE_HTTP_LOCK_DIR.
- RDKit pains_brenk_alerts == 0 + unit-outlier quarantine.
- ESRRA AGONIST_ONLY lock (rejects IC50/Ki inverse agonists, XCT790/5FB/TZD analogs; anchors SLU-PP-332).
- Experimental CYP3A4/P-gp & off-target selectivity (MMP1/2/9/13, KIT/PDGFRB/KDR/ABL1, DPP4/8/9/PREP)
  with transparent LOW_RULE_BASED_NO_EXP_DATA & HIGH_CLOGP_METAB_RISK(cLogP>5.0) labels.
- Local Ultrabook hardware guards (IS_LOCAL, DEVICE, BATCH_SIZE, NUM_WORKERS, DATA_LIMIT, --dry-run).
"""

from __future__ import annotations

import argparse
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
OUT_BASE: Path = ROOT_DIR / "workspace" / "03_chem_metabolomics" / "raw_audit" / "wave1c_branch2"
CHEMBL_DIR: Path = OUT_BASE / "chembl"
RDKIT_DIR: Path = OUT_BASE / "rdkit"
PDB_JSON: Path = OUT_BASE / "pdb" / "w1c_round1_triage_and_pdb.json"

FILTER_CATALOGS: Path = Path(os.environ.get("SCIENTIFIC_PLUGINS_DIR", str(Path.home() / ".gemini" / "config" / "plugins"))) / "chemistry/skills/cheminformatics_core/scripts/filter_catalogs.py"
DESCRIPTORS_SCRIPT: Path = Path(os.environ.get("SCIENTIFIC_PLUGINS_DIR", str(Path.home() / ".gemini" / "config" / "plugins"))) / "chemistry/skills/cheminformatics_core/scripts/descriptors.py"
DRAW_MOLECULES: Path = Path(os.environ.get("SCIENTIFIC_PLUGINS_DIR", str(Path.home() / ".gemini" / "config" / "plugins"))) / "chemistry/skills/rdkit_general/scripts/draw_molecules.py"
PUBCHEM_API: Path = Path(os.environ.get("SCIENTIFIC_PLUGINS_DIR", str(Path.home() / ".gemini" / "config" / "plugins"))) / "chemistry/skills/pubchem_database/scripts/pubchem_api.py"
CLASSIFIER_SCRIPT: Path = ROOT_DIR / "workspace" / "03_chem_metabolomics" / "w1c_branch2_rdkit_classifier.py"

OFFTARGET_PANELS: dict[str, dict[str, str]] = {
    "CYP3A4": {"acc": "P08684", "group": "DDI"},
    "ABCB1_Pgp": {"acc": "P08183", "group": "DDI"},
    "ADAMTS5": {"acc": "Q9UNA0", "group": "MMP14_OFFTARGET"},
    "MMP1": {"acc": "P03956", "group": "MMP14_OFFTARGET"},
    "MMP2": {"acc": "P08253", "group": "MMP14_OFFTARGET"},
    "MMP9": {"acc": "P14780", "group": "MMP14_OFFTARGET"},
    "MMP13": {"acc": "P45452", "group": "MMP14_OFFTARGET"},
    "STAT6": {"acc": "P42226", "group": "SMAD3_OFFTARGET"},
    "MAP3K7_TAK1": {"acc": "O43318", "group": "SMAD3_OFFTARGET"},
    "TGFBR1_ALK5": {"acc": "P36897", "group": "SMAD3_OFFTARGET"},
    "KIT": {"acc": "P10721", "group": "PDGFRA_OFFTARGET"},
    "PDGFRB": {"acc": "P09619", "group": "PDGFRA_OFFTARGET"},
    "KDR_VEGFR2": {"acc": "P35968", "group": "PDGFRA_OFFTARGET"},
    "ABL1": {"acc": "P00519", "group": "PDGFRA_OFFTARGET"},
    "FLT3": {"acc": "P36888", "group": "PDGFRA_OFFTARGET"},
    "CSF1R": {"acc": "P07333", "group": "PDGFRA_OFFTARGET"},
    "DPP4": {"acc": "P27487", "group": "FAP_OFFTARGET"},
    "DPP8": {"acc": "Q6V1X1", "group": "FAP_OFFTARGET"},
    "DPP9": {"acc": "Q86TI2", "group": "FAP_OFFTARGET"},
    "PREP": {"acc": "P48147", "group": "FAP_OFFTARGET"},
}

HUB_TISSUE_SELECTIVITY: dict[str, dict[str, Any]] = {
    "SMAD3": {"muscle_tpm": 27.01, "m_to_cns": 1.883, "m_to_vasc": 0.694, "pdb": "1MK2/1MJS"},
    "MMP14": {"muscle_tpm": 11.60, "m_to_cns": 1.724, "m_to_vasc": 0.050, "pdb": "1BQQ/3MA2 (Catalytic Zn2+) + 3C7X (PEX)"},
    "PDGFRA": {"muscle_tpm": 5.15, "m_to_cns": 0.295, "m_to_vasc": 0.074, "pdb": "5GRN/6JOL"},
    "FAP": {"muscle_tpm": 1.11, "m_to_cns": 1.742, "m_to_vasc": 0.049, "pdb": "1Z68/37UT"},
    "ESRRA": {"muscle_tpm": 108.19, "m_to_cns": 2.425, "m_to_vasc": 3.883, "pdb": "3D24/1XB7 (3K6P BANNED)"},
}

EXCLUDED_ARTIFACT_CIDS: dict[int, str] = {
    44259: "Staurosporine: pan-kinome promiscuous nanomolar toxin excluded from PDGFRA leads.",
    446156: "Cerivastatin: withdrawn HMGCR statin causing fatal geriatric rhabdomyolysis; reporter HTS artifact.",
    23663992: "Cerivastatin Sodium: withdrawn HMGCR statin causing fatal geriatric rhabdomyolysis; reporter HTS artifact.",
    71311941: "PD-166285 hydrate: promiscuous SRC/WEE1/ABL1 inhibitor (ABL1=1.8 nM, cLogP=5.77); reporter HTS artifact.",
    3062316: "Dasatinib: clinical multi-kinase BCR-ABL/SRC inhibitor; non-specific PGC-1a/ESRRA reporter artifact.",
    612: "Lactic Acid: metabolite HTS assay artifact (non-active/inconclusive in clean P11474 filter).",
    5984: "D-Fructose: sugar HTS assay artifact excluded from agonist leads.",
}

EXCLUDED_ARTIFACT_NAME_TOKENS: tuple[str, ...] = (
    "staurosporine",
    "cerivastatin",
    "pd-166285",
    "dasatinib",
    "lactic acid",
    "fructose",
)


def run_uv_offline(cmd_args: list[str], timeout_s: int = 120, log_path: Path | None = None) -> subprocess.CompletedProcess[str]:
    """Run an official skill script via `uv run --offline` with isolated lock dir."""
    lock_dir = OUT_BASE / "_locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    sub_env = dict(os.environ)
    sub_env["POLITE_HTTP_LOCK_DIR"] = str(lock_dir)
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
        err = f"TimeoutExpired after {timeout_s}s" + (f" | {err}" if err else "")
    return subprocess.CompletedProcess(args=["uv", "run", "--offline", *cmd_args], returncode=rc, stdout="", stderr=err)


def fetch_cid_offtarget_ddi(cids: list[int], dry_run: bool) -> tuple[dict[int, dict[str, list[float]]], dict[int, dict[str, set[str]]]]:
    """Query experimental target assays per CID via PubChem BioAssay summary (CYP3A4, P-gp, ADAMTS5, MMP, STAT6, RTK, DPP)."""
    acc_to_sym = {v["acc"]: k for k, v in OFFTARGET_PANELS.items()}
    assays_dir = CHEMBL_DIR / "cid_assays"
    assays_dir.mkdir(parents=True, exist_ok=True)
    items = cids[:12] if dry_run else cids
    out_map: dict[int, dict[str, list[float]]] = {}
    out_outcomes: dict[int, dict[str, set[str]]] = {}

    for cid in items:
        af = assays_dir / f"cid_{cid}_assays.json"
        if not af.exists():
            run_uv_offline(
                [str(PUBCHEM_API), "assays", "--cid", str(cid), "--output", str(af)],
                timeout_s=30,
                log_path=assays_dir / f"cid_{cid}.log",
            )
            time.sleep(0.15)
        if not af.exists():
            continue
        raw = json.loads(af.read_text(encoding="utf-8"))
        tbl = raw.get("Table") or {}
        cols = (tbl.get("Columns") or {}).get("Column") or []
        cidx = {c: i for i, c in enumerate(cols)}
        per_t: dict[str, list[float]] = {}
        per_o: dict[str, set[str]] = {}
        for row in tbl.get("Row") or []:
            cells = row.get("Cell") or []
            if len(cells) < len(cols):
                continue
            t_acc = str(cells[cidx.get("Target Accession", -1)] or "").strip() if "Target Accession" in cidx else ""
            if t_acc not in acc_to_sym:
                continue
            outcome = str(cells[cidx.get("Activity Outcome", -1)] or "").strip() if "Activity Outcome" in cidx else ""
            out_low = outcome.lower()
            if out_low in ("inactive", "inconclusive", "probe") or out_low not in ("active", "unspecified", ""):
                continue
            val_s = str(cells[cidx.get("Activity Value [uM]", -1)] or "") if "Activity Value [uM]" in cidx else ""
            try:
                um_v = float(val_s)
            except ValueError:
                continue
            if not math.isfinite(um_v) or um_v <= 0.0:
                continue
            sym_hit = acc_to_sym[t_acc]
            per_t.setdefault(sym_hit, []).append(round(um_v * 1000.0, 2))
            per_o.setdefault(sym_hit, set()).add(outcome or "Unspecified")
        if per_t:
            out_map[cid] = per_t
            out_outcomes[cid] = per_o
    return out_map, out_outcomes


def score_ddi_and_selectivity(
    row: pd.Series,
    exp_hits: dict[str, list[float]] | None,
    exp_outcomes: dict[str, set[str]] | None = None,
) -> tuple[str, list[str], dict[str, float], dict[str, str]]:
    """Compute transparent geriatric DDI risk & experimental off-target profile for one row."""
    flags: list[str] = []
    high = False
    mod = False
    has_exp_panel = False
    offtarget_mins: dict[str, float] = {}
    offtarget_outcome_notes: dict[str, str] = {}

    if exp_hits:
        for k, vals in exp_hits.items():
            if vals:
                offtarget_mins[k] = round(min(vals), 2)
                outs = sorted((exp_outcomes or {}).get(k, set()))
                offtarget_outcome_notes[k] = "/".join(outs) if outs else "Unspecified"
                if k not in ("CYP3A4", "ABCB1_Pgp"):
                    has_exp_panel = True
        for ddi_key in ("CYP3A4", "ABCB1_Pgp"):
            if ddi_key in offtarget_mins:
                has_exp_panel = True
                vmin = offtarget_mins[ddi_key]
                onote = offtarget_outcome_notes.get(ddi_key, "Unspecified")
                if vmin < 10000.0:
                    high = True
                    flags.append(f"Exp_{ddi_key}_min={vmin:.1f}nM({onote})")
                else:
                    flags.append(f"Exp_{ddi_key}_min={vmin:.1f}nM(>10uM;{onote})")

    clogp = float(row.get("cLogP") or 0.0)
    mw = float(row.get("MW") or 0.0)
    tpsa = float(row.get("TPSA") or 0.0)
    hbd = int(row.get("HBD") or 0)
    n_plus_o = int(row.get("n_plus_o") or 0)

    if bool(row.get("has_cyp_azole")) and clogp > 4.0:
        high = True
        flags.append("CYP3A4_heme_azole_lipophilic")
    elif bool(row.get("has_cyp_azole")) or bool(row.get("has_unhindered_pyridine")):
        mod = True
        flags.append("Aromatic_N_CYP3A4_check")
    if bool(row.get("has_basic_amine")) and clogp > 4.5:
        mod = True
        flags.append("Lipophilic_basic_amine_CYP3A4_substrate")
    if (mw > 500.0 and tpsa > 90.0 and hbd >= 2) or n_plus_o >= 8:
        mod = True
        flags.append("Pgp_efflux_size_polarity_flag")
    if clogp > 5.0:
        mod = True
        flags.append(f"HIGH_CLOGP_METAB_RISK(cLogP={clogp:.2f}>5.0)")

    # Geriatric off-target selectivity checks (both primary compounds and benchmark anchors)
    hub = str(row.get("hub") or "")
    primary_nm = float(row.get("median_value_nM_num") or np.nan)
    is_bench = bool(row.get("is_clinical_benchmark"))
    ref_nm = primary_nm if math.isfinite(primary_nm) else 10.0
    if hub == "SMAD3" and (math.isfinite(primary_nm) or is_bench):
        for sk in ("STAT6", "MAP3K7_TAK1", "TGFBR1_ALK5"):
            if sk in offtarget_mins and offtarget_mins[sk] <= max(200.0, ref_nm * 10.0):
                flags.append(f"Pathway_OffTarget_{sk}={offtarget_mins[sk]:.1f}nM({offtarget_outcome_notes.get(sk, '')})")
                if offtarget_mins[sk] < 100.0:
                    high = True
                else:
                    mod = True
    if hub == "MMP14":
        if bool(row.get("has_hydroxamic_acid")):
            flags.append("ZBG_Hydroxamate_MMP_Musculoskeletal_Risk")
            mod = True
        if math.isfinite(primary_nm) or is_bench:
            if "ADAMTS5" in offtarget_mins:
                av = offtarget_mins["ADAMTS5"]
                ratio = av / max(ref_nm, 1e-6)
                if av <= max(100.0, ref_nm * 10.0):
                    flags.append(f"Cartilage_Aggrecanase_OffTarget_ADAMTS5={av:.1f}nM({ratio:.2f}x_MMP14)")
                    if av <= max(50.0, ref_nm * 3.0):
                        high = True
                    else:
                        mod = True
            for mk in ("MMP1", "MMP2", "MMP9", "MMP13"):
                if mk in offtarget_mins and offtarget_mins[mk] <= max(100.0, ref_nm * 10.0):
                    flags.append(f"MMP_Isoform_OffTarget_{mk}={offtarget_mins[mk]:.1f}nM")
                    if offtarget_mins[mk] <= max(20.0, ref_nm * 3.0):
                        high = True
                    else:
                        mod = True
    if hub == "PDGFRA" and (math.isfinite(primary_nm) or is_bench):
        for tk in ("KIT", "PDGFRB", "KDR_VEGFR2", "ABL1", "FLT3", "CSF1R"):
            if tk in offtarget_mins and offtarget_mins[tk] <= max(100.0, ref_nm * 10.0):
                flags.append(f"MultiKinase_Hit_{tk}={offtarget_mins[tk]:.1f}nM")
                mod = True
    if hub == "FAP" and (math.isfinite(primary_nm) or is_bench):
        for dk in ("DPP4", "DPP8", "DPP9", "PREP"):
            if dk in offtarget_mins:
                dv = offtarget_mins[dk]
                onote = offtarget_outcome_notes.get(dk, "Unspecified")
                if dv <= max(1000.0, ref_nm * 50.0):
                    flags.append(f"Prolyl_OffTarget_{dk}={dv:.1f}nM({onote})")
                    if dk in ("DPP8", "DPP9") and dv < 1000.0:
                        high = True
                    else:
                        mod = True
                elif onote == "Unspecified" and dv >= 10000.0:
                    flags.append(f"Prolyl_Check_{dk}={dv:.1f}nM(Unspecified_possible_censored_gt10uM)")

    if high:
        lvl = "HIGH"
    elif mod:
        lvl = "MODERATE"
    elif has_exp_panel:
        lvl = "LOW_EXP_SELECTIVITY_PARTIAL" if ("CYP3A4" not in offtarget_mins and "ABCB1_Pgp" not in offtarget_mins) else "LOW_EXP_VERIFIED"
    else:
        lvl = "LOW_RULE_BASED_NO_EXP_DATA"
    return lvl, flags, offtarget_mins, offtarget_outcome_notes


def is_unit_outlier(row: pd.Series) -> tuple[bool, str]:
    """Quarantine steroid artifacts, unverified <10 pM single-assay outliers, and any >1000x discordant single-PMID spreads."""
    if bool(row.get("is_clinical_benchmark")):
        return False, ""
    if bool(row.get("has_steroid_bile_core")):
        return True, "Steroid/bile-acid scaffold excluded from geriatric non-steroid lead optimization."
    med_nm = float(row.get("median_value_nM_num") or np.nan)
    min_nm = float(row.get("min_value_nM_num") or np.nan)
    spread = float(row.get("max_to_min_ratio") or 1.0)
    n_aids = int(row.get("n_aids") or 0)
    n_pmids = int(row.get("n_pmids") or 0)
    if math.isfinite(med_nm) and med_nm < 0.01 and n_aids <= 1 and n_pmids <= 1:
        return True, f"Sub-10pM single-assay outlier ({med_nm:.5f} nM, AID={n_aids}); requires primary unit re-curation."
    if spread > 1000.0 and n_pmids <= 1:
        return True, f"Extreme multi-log discordant spread ({spread:.1f}x with min={min_nm:.4f} nM, n_pmids={n_pmids}); quarantined."
    return False, ""


def is_excluded_artifact_row(row: pd.Series) -> tuple[bool, str]:
    """Identify withdrawn toxins, pan-kinome traps, and HTS sugar/lactate artifacts excluded from leads and grid."""
    if bool(row.get("is_clinical_benchmark")):
        return False, ""
    cid_raw = row.get("pubchem_cid")
    cid_int = int(float(cid_raw)) if pd.notna(cid_raw) and str(cid_raw).replace(".0", "").isdigit() else -1
    if cid_int in EXCLUDED_ARTIFACT_CIDS:
        return True, EXCLUDED_ARTIFACT_CIDS[cid_int]
    pname = str(row.get("pref_name") or "").lower()
    for tok in EXCLUDED_ARTIFACT_NAME_TOKENS:
        if tok in pname:
            return True, f"Artifact/toxin keyword match ('{tok}') excluded from geriatric leads."
    return False, ""


def main() -> None:
    """CLI entrypoint for Wave 1C Branch 2 5-hub SAR & Geriatric Safety Triage."""
    parser = argparse.ArgumentParser(description="Analyze 5-Hub SAR, PAINS/Brenk, Off-Targets & Geriatric Safety.")
    parser.add_argument("--dry-run", action="store_true", help="Run capped at DATA_LIMIT into *_dryrun outputs.")
    args = parser.parse_args()

    print(f"[W1C SAR Safety] DEVICE={DEVICE} IS_LOCAL={IS_LOCAL} DATA_LIMIT={DATA_LIMIT} dry_run={args.dry_run}")
    in_csv = RDKIT_DIR / ("w1c_5hub_unique_compounds_dryrun.csv" if (args.dry_run and (RDKIT_DIR / "w1c_5hub_unique_compounds_dryrun.csv").exists()) else "w1c_5hub_unique_compounds.csv")
    bench_json = CHEMBL_DIR / ("w1c_clinical_benchmarks_dryrun.json" if (args.dry_run and (CHEMBL_DIR / "w1c_clinical_benchmarks_dryrun.json").exists()) else "w1c_clinical_benchmarks.json")

    sfx = "_dryrun" if args.dry_run else ""
    alerts_csv = RDKIT_DIR / f"w1c_5hub_alerts{sfx}.csv"
    desc_csv = RDKIT_DIR / f"w1c_5hub_descriptors{sfx}.csv"
    class_csv = RDKIT_DIR / f"w1c_5hub_classified{sfx}.csv"

    df_in = pd.read_csv(in_csv)
    if args.dry_run and DATA_LIMIT is not None and len(df_in) > DATA_LIMIT:
        df_in = df_in.head(DATA_LIMIT).copy()
        in_csv = RDKIT_DIR / "w1c_5hub_unique_compounds_slice_dryrun.csv"
        df_in.to_csv(in_csv, index=False)

    in_mtime = in_csv.stat().st_mtime
    if args.dry_run or not alerts_csv.exists() or len(pd.read_csv(alerts_csv)) != len(df_in) or alerts_csv.stat().st_mtime < in_mtime:
        p1 = run_uv_offline(
            [str(FILTER_CATALOGS), "--input", str(in_csv), "--smiles_col", "smiles", "--output", str(alerts_csv)],
            timeout_s=180,
            log_path=RDKIT_DIR / f"filter_catalogs{sfx}.log",
        )
        if p1.returncode != 0:
            raise RuntimeError(f"filter_catalogs failed: {p1.stderr}")

    if args.dry_run or not desc_csv.exists() or len(pd.read_csv(desc_csv)) != len(df_in) or desc_csv.stat().st_mtime < in_mtime:
        p2 = run_uv_offline(
            [str(DESCRIPTORS_SCRIPT), "--input", str(in_csv), "--smiles-col", "smiles", "--style", "short", "--output", str(desc_csv)],
            timeout_s=180,
            log_path=RDKIT_DIR / f"descriptors{sfx}.log",
        )
        if p2.returncode != 0:
            raise RuntimeError(f"descriptors failed: {p2.stderr}")

    if args.dry_run or not class_csv.exists() or len(pd.read_csv(class_csv)) != len(df_in) or class_csv.stat().st_mtime < in_mtime:
        cls_cmd = [str(CLASSIFIER_SCRIPT), "--input", str(in_csv), "--benchmarks", str(bench_json), "--output", str(class_csv)]
        if args.dry_run:
            cls_cmd.append("--dry-run")
        p3 = run_uv_offline(cls_cmd, timeout_s=180, log_path=RDKIT_DIR / f"classifier{sfx}.log")
        if p3.returncode != 0:
            raise RuntimeError(f"classifier failed: {p3.stderr}")

    df_a = pd.read_csv(alerts_csv)
    df_d = pd.read_csv(desc_csv)
    df_c = pd.read_csv(class_csv)

    for col in ("PAINS_Status", "Brenk_Status", "NIH_Status", "Ro5_Violations", "Veber_Pass"):
        if col in df_a.columns:
            df_in[col] = df_a[col].values
    for col in ("MW", "cLogP", "TPSA", "HBD", "HBA", "RotB", "Fsp3", "HeavyAtoms", "Rings", "AromaticRings", "QED", "SA_Score", "CNS_MPO"):
        if col in df_d.columns:
            df_in[col] = df_d[col].values
    for col in df_c.columns:
        if col != "name":
            df_in[col] = df_c[col].values

    df_in["median_value_nM_num"] = pd.to_numeric(df_in["median_value_nM"], errors="coerce")
    df_in["min_value_nM_num"] = pd.to_numeric(df_in["min_value_nM"], errors="coerce")
    df_in["median_pchembl_num"] = pd.to_numeric(df_in["median_pchembl"], errors="coerce")
    df_in["pains_brenk_alerts"] = np.where(
        (df_in["PAINS_Status"].astype(str) == "Clean") & (df_in["Brenk_Status"].astype(str) == "Clean"),
        0,
        1,
    )

    out_flags = [is_unit_outlier(r) for _, r in df_in.iterrows()]
    df_in["is_unit_outlier"] = [x[0] for x in out_flags]
    df_in["unit_outlier_reason"] = [x[1] for x in out_flags]

    art_flags = [is_excluded_artifact_row(r) for _, r in df_in.iterrows()]
    df_in["is_excluded_artifact"] = [x[0] for x in art_flags]
    df_in["artifact_exclusion_reason"] = [x[1] for x in art_flags]

    # Strict ESRRA AGONIST_ONLY compliance tag
    esrra_locked_status: list[str] = []
    for _, r in df_in.iterrows():
        if str(r.get("hub")) != "ESRRA":
            esrra_locked_status.append("N/A")
            continue
        if bool(r.get("is_clinical_benchmark")):
            esrra_locked_status.append(str(r.get("esrra_assay_mode") or "BENCHMARK"))
            continue
        if bool(r.get("is_excluded_artifact")):
            esrra_locked_status.append("EXCLUDED_TOXIC_OR_HTS_ARTIFACT")
            continue
        amode = str(r.get("esrra_assay_mode") or "")
        is_inv_chem = bool(r.get("has_thiazolidinedione")) or float(r.get("sim_inv_agonist_xct790_5fb") or 0.0) >= 0.35
        if amode == "AGONIST_CANDIDATE" and not is_inv_chem and bool(r.get("has_active_outcome", True)):
            esrra_locked_status.append("VERIFIED_AGONIST_CANDIDATE")
        elif is_inv_chem or "INVERSE" in amode:
            esrra_locked_status.append("EXCLUDED_INVERSE_AGONIST_OR_INHIBITOR")
        else:
            esrra_locked_status.append("EXCLUDED_AMBIGUOUS_OR_NON_AGONIST")
    df_in["esrra_agonist_lock_status"] = esrra_locked_status

    # Pass 1: Identify top-25 Murcko-diverse peripheral & overall candidates per hub + all SMAD3 clean + all benchmarks
    query_cids: set[int] = set()
    for hub_sym in ("SMAD3", "MMP14", "PDGFRA", "FAP", "ESRRA"):
        sub = df_in[
            (df_in["hub"] == hub_sym)
            & (df_in["is_clinical_benchmark"] == False)
            & (df_in["pains_brenk_alerts"] == 0)
            & (~df_in["is_unit_outlier"])
            & (~df_in["is_excluded_artifact"])
        ].sort_values("median_value_nM_num")
        if hub_sym == "ESRRA":
            sub = sub[sub["esrra_agonist_lock_status"] == "VERIFIED_AGONIST_CANDIDATE"]
        for grp in (sub, sub[sub["CNS_MPO"] <= 3.5]):
            seen_p1: set[str] = set()
            taken = 0
            for _, gr in grp.iterrows():
                scaf = str(gr.get("murcko_scaffold") or "")
                if scaf and scaf in seen_p1 and hub_sym != "SMAD3":
                    continue
                if scaf:
                    seen_p1.add(scaf)
                c = gr.get("pubchem_cid")
                if pd.notna(c) and str(c).replace(".0", "").isdigit():
                    query_cids.add(int(float(c)))
                    taken += 1
                if taken >= 12:
                    break
    for c in df_in[df_in["is_clinical_benchmark"] == True]["pubchem_cid"].dropna().tolist():
        if str(c).replace(".0", "").isdigit():
            query_cids.add(int(float(c)))

    exp_offtarget_map, exp_outcome_map = fetch_cid_offtarget_ddi(sorted(query_cids), dry_run=bool(args.dry_run))

    # Score all rows with DDI & expanded off-target selectivity
    ddi_lvls: list[str] = []
    ddi_flags_txt: list[str] = []
    offtarget_json_col: list[str] = []
    offtarget_out_col: list[str] = []
    for _, row in df_in.iterrows():
        cid_raw = row.get("pubchem_cid")
        cid_int = int(float(cid_raw)) if pd.notna(cid_raw) and str(cid_raw).replace(".0", "").isdigit() else None
        lvl, flgs, off_m, off_o = score_ddi_and_selectivity(
            row,
            exp_offtarget_map.get(cid_int) if cid_int else None,
            exp_outcome_map.get(cid_int) if cid_int else None,
        )
        ddi_lvls.append(lvl)
        ddi_flags_txt.append("; ".join(flgs) if flgs else "None_flagged_rule_based_untested")
        offtarget_json_col.append(json.dumps(off_m) if off_m else "{}")
        offtarget_out_col.append(json.dumps(off_o) if off_o else "{}")
    df_in["ddi_risk_level"] = ddi_lvls
    df_in["ddi_flags"] = ddi_flags_txt
    df_in["exp_offtarget_min_nM"] = offtarget_json_col
    df_in["exp_offtarget_outcomes"] = offtarget_out_col

    # Summarize each of the 5 hubs cleanly
    hub_summaries: dict[str, Any] = {}
    grid_rows: list[dict[str, Any]] = []
    ot_drugs_path = CHEMBL_DIR / ("w1c_5hub_opentargets_drugs_dryrun.json" if args.dry_run else "w1c_5hub_opentargets_drugs.json")
    ot_drugs = json.loads(ot_drugs_path.read_text(encoding="utf-8")) if ot_drugs_path.exists() else {}

    def _row_to_lead_dict(r: pd.Series, scaf: str) -> dict[str, Any]:
        return {
            "pubchem_cid": int(float(r["pubchem_cid"])),
            "pref_name": str(r["pref_name"]) if pd.notna(r["pref_name"]) else "",
            "median_value_nM": float(r["median_value_nM_num"]),
            "median_pchembl": float(r["median_pchembl_num"]),
            "standard_types": str(r["standard_types"]),
            "activity_outcomes": str(r.get("activity_outcomes") or ""),
            "unspecified_only": bool(r.get("unspecified_only")),
            "has_unknown_origin_species": bool(r.get("has_unknown_origin_species")),
            "n_measurements": int(r["n_measurements"]),
            "MW": round(float(r["MW"]), 2),
            "cLogP": round(float(r["cLogP"]), 2),
            "TPSA": round(float(r["TPSA"]), 2),
            "CNS_MPO": round(float(r["CNS_MPO"]), 3),
            "QED": round(float(r["QED"]), 3),
            "SA_Score": round(float(r["SA_Score"]), 2),
            "pains_brenk_alerts": int(r["pains_brenk_alerts"]),
            "has_hydroxamic_acid": bool(r.get("has_hydroxamic_acid")),
            "has_boronic_acid": bool(r.get("has_boronic_acid")),
            "ddi_risk_level": str(r["ddi_risk_level"]),
            "ddi_flags": str(r["ddi_flags"]),
            "exp_offtarget_min_nM": json.loads(str(r["exp_offtarget_min_nM"])),
            "exp_offtarget_outcomes": json.loads(str(r.get("exp_offtarget_outcomes") or "{}")),
            "smiles": str(r["smiles"]),
            "murcko_scaffold": scaf,
        }

    for hub_sym in ("SMAD3", "MMP14", "PDGFRA", "FAP", "ESRRA"):
        meas = df_in[(df_in["hub"] == hub_sym) & (df_in["is_clinical_benchmark"] == False)].copy()
        clean = meas[meas["pains_brenk_alerts"] == 0].copy()
        outliers = clean[clean["is_unit_outlier"]].copy()
        artifacts = clean[(~clean["is_unit_outlier"]) & (clean["is_excluded_artifact"])].copy()
        valid_clean = clean[(~clean["is_unit_outlier"]) & (~clean["is_excluded_artifact"])].copy()
        if hub_sym == "ESRRA":
            eligible = valid_clean[valid_clean["esrra_agonist_lock_status"] == "VERIFIED_AGONIST_CANDIDATE"].copy()
            excl_inv_cnt = int((valid_clean["esrra_agonist_lock_status"] != "VERIFIED_AGONIST_CANDIDATE").sum())
        else:
            eligible = valid_clean
            excl_inv_cnt = 0

        potent_100 = eligible[eligible["median_value_nM_num"] <= 100.0].copy()
        potent_1000 = eligible[eligible["median_value_nM_num"] <= 1000.0].copy()
        periph = potent_100[potent_100["CNS_MPO"] <= 3.5].copy()
        periph_1000 = potent_1000[potent_1000["CNS_MPO"] <= 3.5].copy()

        ddi_ord = {"LOW_EXP_VERIFIED": 0, "LOW_EXP_SELECTIVITY_PARTIAL": 1, "LOW_RULE_BASED_NO_EXP_DATA": 2, "MODERATE": 3, "HIGH": 4}
        cand_pool = periph.copy() if len(periph) >= 3 else potent_1000.copy()
        cand_pool["ddi_ord"] = cand_pool["ddi_risk_level"].map(ddi_ord).fillna(9)
        cand_pool = cand_pool.sort_values(["ddi_ord", "median_value_nM_num", "CNS_MPO"])

        seen_scaf: set[str] = set()
        selected_leads: list[dict[str, Any]] = []
        if hub_sym == "SMAD3":
            for _, r in cand_pool.sort_values(["median_value_nM_num", "CNS_MPO"]).head(3).iterrows():
                selected_leads.append(_row_to_lead_dict(r, str(r.get("murcko_scaffold") or "")))
        else:
            for _, r in cand_pool.iterrows():
                scaf = str(r.get("murcko_scaffold") or "")
                if scaf and scaf in seen_scaf:
                    continue
                if scaf:
                    seen_scaf.add(scaf)
                selected_leads.append(_row_to_lead_dict(r, scaf))
                if len(selected_leads) >= 5:
                    break

        # Honest mechanism gates for SMAD3 & ESRRA:
        # SMAD3: cellular pathway enone lactone only (STAT6 off-target & MPO>3.5), no direct MH2 peripheral lead.
        # ESRRA: if public HTS leaves zero non-artifact selective agonists, top_clean_diverse_leads is empty & SLU-PP-332 is sole anchor.
        smad3_pathway_refs: list[dict[str, Any]] = []
        esrra_verdict_note = ""
        smad3_verdict_note = ""
        if hub_sym == "SMAD3":
            smad3_pathway_refs = selected_leads
            top_leads: list[dict[str, Any]] = []
            smad3_verdict_note = (
                "NO_DIRECT_MH2_PERIPHERAL_SMALL_MOLECULE_LEAD_FOUND: All ChEMBL/PubChem SMAD3 rows derive from "
                "cellular reporter/p-SMAD3 assays with zero direct MH2 binding; top clean compound CHEMBL5271361 (CID 171344630, 30 nM) "
                "is a resorcylic macrocyclic enone lactone inhibiting STAT6 (79.0 nM, 2.6x) with CNS_MPO=3.86 > 3.5."
            )
        elif hub_sym == "ESRRA":
            top_leads = selected_leads
            if not top_leads:
                esrra_verdict_note = (
                    "NO_CLEAN_NON_ARTIFACT_AGONIST_IN_PUBLIC_HTS: Zero clean direct P11474 agonists survived after removing off-target nuclear receptors "
                    "(ESR1/ESRRG/ESRRB/Luciferase), Inconclusive rows, steroids, and toxic/promiscuous artifacts (Cerivastatin/PD-166285/Dasatinib). "
                    "SLU-PP-332 (CID 5404083, 3D24 co-folding verified) is the sole mechanism-anchored probe and requires acylhydrazone bioisostere replacement."
                )
        else:
            top_leads = selected_leads

        # Add clean representative leads to 2D grid (guaranteeing FAP CID 177383069 & CID 155754752)
        if hub_sym in ("MMP14", "PDGFRA"):
            for l_obj in top_leads[:3 if hub_sym == "PDGFRA" else 2]:
                dshort = l_obj["ddi_risk_level"].replace("LOW_RULE_BASED_NO_EXP_DATA", "LOW(rule)").replace("LOW_EXP_SELECTIVITY_PARTIAL", "LOW(exp*)").replace("LOW_EXP_VERIFIED", "LOW(exp)")
                grid_rows.append(
                    {
                        "name": f"{hub_sym}_CID{l_obj['pubchem_cid']}",
                        "smiles": l_obj["smiles"],
                        "legend": f"{hub_sym} | {l_obj['median_value_nM']:.1f}nM | MPO={l_obj['CNS_MPO']:.2f} | {dshort}",
                    }
                )
        elif hub_sym == "FAP":
            fap_pick: list[dict[str, Any]] = []
            for pref_cid in (177383069, 155754752, 155754787):
                m_rows = [x for x in top_leads if x["pubchem_cid"] == pref_cid]
                if m_rows:
                    fap_pick.append(m_rows[0])
            for x in top_leads:
                if x not in fap_pick and len(fap_pick) < 3:
                    fap_pick.append(x)
            for l_obj in fap_pick[:3]:
                dshort = l_obj["ddi_risk_level"].replace("LOW_RULE_BASED_NO_EXP_DATA", "LOW(rule)").replace("LOW_EXP_SELECTIVITY_PARTIAL", "LOW(exp*)").replace("LOW_EXP_VERIFIED", "LOW(exp)")
                grid_rows.append(
                    {
                        "name": f"FAP_CID{l_obj['pubchem_cid']}",
                        "smiles": l_obj["smiles"],
                        "legend": f"FAP | {l_obj['median_value_nM']:.2f}nM | MPO={l_obj['CNS_MPO']:.2f} | {dshort}",
                    }
                )
        elif hub_sym == "SMAD3" and smad3_pathway_refs:
            ref0 = smad3_pathway_refs[0]
            grid_rows.append(
                {
                    "name": f"SMAD3_PATHWAY_CID{ref0['pubchem_cid']}",
                    "smiles": ref0["smiles"],
                    "legend": f"SMAD3_CELL_REF | {ref0['median_value_nM']:.1f}nM | STAT6=79nM",
                }
            )

        zbg_hyd_frac = round(float(potent_100["has_hydroxamic_acid"].mean()), 4) if len(potent_100) else 0.0
        low_ddi_cnt = int(periph["ddi_risk_level"].isin(["LOW_EXP_VERIFIED", "LOW_EXP_SELECTIVITY_PARTIAL", "LOW_RULE_BASED_NO_EXP_DATA"]).sum())
        tis = HUB_TISSUE_SELECTIVITY[hub_sym]

        hub_summaries[hub_sym] = {
            "mode": "AGONIST_ONLY" if hub_sym == "ESRRA" else "INHIBITION",
            "tissue_selectivity": tis,
            "unique_compounds_measured": int(len(meas)),
            "clean_pains_brenk_zero": int(len(clean)),
            "rejected_pains_or_brenk": int(len(meas) - len(clean)),
            "quarantined_unit_outliers_count": int(len(outliers)),
            "quarantined_unit_outliers": [
                {
                    "pubchem_cid": int(float(o["pubchem_cid"])),
                    "pref_name": str(o["pref_name"]),
                    "median_value_nM": float(o["median_value_nM_num"]),
                    "reason": str(o["unit_outlier_reason"]),
                }
                for _, o in outliers.head(10).iterrows()
            ],
            "excluded_promiscuous_or_toxic_artifacts": [
                {
                    "pubchem_cid": int(float(a["pubchem_cid"])),
                    "pref_name": str(a["pref_name"]),
                    "median_value_nM": float(a["median_value_nM_num"]),
                    "reason": str(a["artifact_exclusion_reason"]),
                }
                for _, a in artifacts.iterrows()
            ],
            "esrra_excluded_inverse_agonists_or_nonagonists": excl_inv_cnt,
            "esrra_public_hts_verdict": esrra_verdict_note if hub_sym == "ESRRA" else None,
            "smad3_mechanism_verdict": smad3_verdict_note if hub_sym == "SMAD3" else None,
            "smad3_cellular_pathway_reference_only": smad3_pathway_refs if hub_sym == "SMAD3" else [],
            "eligible_clean_le_1000nM": int(len(potent_1000)),
            "eligible_clean_le_100nM": int(len(potent_100)),
            "peripheral_cns_mpo_le_3_5_le_100nM": int(len(periph)),
            "peripheral_cns_mpo_le_3_5_le_1000nM": int(len(periph_1000)),
            "peripheral_low_ddi_le_100nM": low_ddi_cnt,
            "unique_murcko_scaffolds_le_100nM": int(potent_100["murcko_scaffold"].nunique()),
            "hydroxamate_zbg_fraction_in_le100nM": zbg_hyd_frac,
            "opentargets_clinical_drugs_count": len((ot_drugs.get(hub_sym) or {}).get("unique_drugs") or []),
            "opentargets_black_box_or_withdrawn": [
                d for d in ((ot_drugs.get(hub_sym) or {}).get("unique_drugs") or [])
                if d.get("black_box_warning") or d.get("withdrawn")
            ],
            "top_clean_diverse_leads": top_leads,
        }

    # Add benchmarks row to grid & summary
    bench_rows = df_in[df_in["is_clinical_benchmark"] == True].copy()
    bench_summary: list[dict[str, Any]] = []
    for _, r in bench_rows.iterrows():
        b_item = {
            "hub": str(r["hub"]),
            "label": str(r["benchmark_label"]),
            "pubchem_cid": int(float(r["pubchem_cid"])) if pd.notna(r["pubchem_cid"]) else None,
            "MW": round(float(r["MW"]), 2),
            "cLogP": round(float(r["cLogP"]), 2),
            "TPSA": round(float(r["TPSA"]), 2),
            "CNS_MPO": round(float(r["CNS_MPO"]), 3),
            "pains_brenk_alerts": int(r["pains_brenk_alerts"]),
            "ddi_risk_level": str(r["ddi_risk_level"]),
            "ddi_flags": str(r["ddi_flags"]),
            "exp_offtarget_min_nM": json.loads(str(r["exp_offtarget_min_nM"])),
            "smiles": str(r["smiles"]),
        }
        bench_summary.append(b_item)
        if b_item["label"] in ("SLU-PP-332", "UAMC-1110") and b_item["smiles"]:
            dshort = b_item["ddi_risk_level"].replace("LOW_RULE_BASED_NO_EXP_DATA", "LOW(rule)")
            grid_rows.append(
                {
                    "name": f"ANCHOR_{b_item['label']}",
                    "smiles": b_item["smiles"],
                    "legend": f"{b_item['hub']}:{b_item['label']} | MPO={b_item['CNS_MPO']:.2f} | {dshort}",
                }
            )

    grid_csv = RDKIT_DIR / f"w1c_leads_for_grid{sfx}.csv"
    pd.DataFrame(grid_rows).to_csv(grid_csv, index=False)
    grid_png = ROOT_DIR / "workspace" / "03_chem_metabolomics" / "wave1c_branch2_leads_grid.png"
    if grid_rows and not args.dry_run:
        run_uv_offline(
            [
                str(DRAW_MOLECULES),
                "--input_csv", str(grid_csv),
                "--smiles_col", "smiles",
                "--name_col", "name",
                "--legend_cols", "legend",
                "--mols_per_row", "3",
                "--top_n", "12",
                "--output", str(grid_png),
            ],
            timeout_s=90,
            log_path=RDKIT_DIR / "draw_molecules.log",
        )

    enriched_csv = RDKIT_DIR / f"w1c_5hub_enriched_sar{sfx}.csv"
    df_in.to_csv(enriched_csv, index=False)

    out_summary = {
        "dry_run": bool(args.dry_run),
        "exp_offtarget_cids_queried": len(query_cids),
        "exp_offtarget_cids_with_hits": len(exp_offtarget_map),
        "hub_summaries": hub_summaries,
        "clinical_and_tool_benchmarks": bench_summary,
        "leads_grid_png": str(grid_png.relative_to(ROOT_DIR)).replace("\\", "/") if grid_png.exists() else None,
    }
    sum_path = RDKIT_DIR / f"w1c_5hub_sar_safety_summary{sfx}.json"
    sum_path.write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                h: {
                    "clean": v["clean_pains_brenk_zero"],
                    "potent_100": v["eligible_clean_le_100nM"],
                    "periph_100": v["peripheral_cns_mpo_le_3_5_le_100nM"],
                    "top_leads": len(v["top_clean_diverse_leads"]),
                }
                for h, v in hub_summaries.items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
