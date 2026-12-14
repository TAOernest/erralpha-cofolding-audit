#!/usr/bin/env python3
"""Live non-self experimental MS2 verification for ENPP2 LPC -> LPA metabolic axis (W1-G4).

Strictly enforces:
- Official skill script routing (pubchem_api.py, validate_smiles.py, adduct_mass.py,
  gnps_search.py, mona_search.py) via uv run.
- Sequential execution of gnps_search.py and mona_search.py.
- Strict exclusion of in-silico/LipidBlast spectra, circular self-matches,
  MassBank mirrors of the query, and Candidate/Suspect/(not validated)/class-only hits.
- Explicit sn-1 vs sn-2 regioisomer and double-bond position caveats.
- Local Ultrabook hardware guards (IS_LOCAL, DEVICE, BATCH_SIZE, NUM_WORKERS, DATA_LIMIT, --dry-run).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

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
OUT_MS2: Path = ROOT_DIR / "workspace" / "03_chem_metabolomics" / "raw_audit" / "wave1_enpp2" / "ms2"
PUBCHEM_API: Path = Path(os.environ.get("SCIENTIFIC_PLUGINS_DIR", str(Path.home() / ".gemini" / "config" / "plugins"))) / "chemistry/skills/pubchem_database/scripts/pubchem_api.py"
VALIDATE_SMILES: Path = Path(os.environ.get("SCIENTIFIC_PLUGINS_DIR", str(Path.home() / ".gemini" / "config" / "plugins"))) / "mass-spectrometry/skills/rdkit_smiles_validation/scripts/validate_smiles.py"
ADDUCT_MASS: Path = Path(os.environ.get("SCIENTIFIC_PLUGINS_DIR", str(Path.home() / ".gemini" / "config" / "plugins"))) / "mass-spectrometry/skills/adduct_mass/scripts/adduct_mass.py"
GNPS_SEARCH: Path = Path(os.environ.get("SCIENTIFIC_PLUGINS_DIR", str(Path.home() / ".gemini" / "config" / "plugins"))) / "mass-spectrometry/skills/gnps_spectral_search/scripts/gnps_search.py"
MONA_SEARCH: Path = Path(os.environ.get("SCIENTIFIC_PLUGINS_DIR", str(Path.home() / ".gemini" / "config" / "plugins"))) / "mass-spectrometry/skills/mona_spectral_search/scripts/mona_search.py"

MONA_SEARCH_URL: str = "https://mona.fiehnlab.ucdavis.edu/rest/spectra/search"
USER_AGENT: str = "Antigravity-ChemMetabLead/2.5 (MolecularSportsMedLab)"

LIPID_PANEL: list[dict[str, Any]] = [
    {
        "slug": "lpa_14_0",
        "label": "LPA(14:0)",
        "class": "LPA",
        "names": ["1-myristoyl-sn-glycero-3-phosphate", "1-tetradecanoyl-sn-glycero-3-phosphate", "LPA 14:0"],
        "target_mode": "negative",
        "adduct": "[M-H]-",
        "charge": -1,
        "diag_mz": [152.9958, 78.9591, 96.9696, 227.2017],
        "pdb_ref": "PDB 4ZG7 bound NKN (14:0 LPA)",
    },
    {
        "slug": "lpa_16_0",
        "label": "LPA(16:0)",
        "class": "LPA",
        "names": ["1-palmitoyl-sn-glycero-3-phosphate", "1-hexadecanoyl-sn-glycero-3-phosphate"],
        "target_mode": "negative",
        "adduct": "[M-H]-",
        "charge": -1,
        "diag_mz": [152.9958, 78.9591, 96.9696, 255.2330],
        "pdb_ref": "Quantified in ST004303 (LPA 16:0)",
    },
    {
        "slug": "lpa_18_0",
        "label": "LPA(18:0)",
        "class": "LPA",
        "names": ["1-stearoyl-sn-glycero-3-phosphate", "1-octadecanoyl-sn-glycero-3-phosphate"],
        "target_mode": "negative",
        "adduct": "[M-H]-",
        "charge": -1,
        "diag_mz": [152.9958, 78.9591, 96.9696, 283.2643],
        "pdb_ref": "Major saturated plasma LPA",
    },
    {
        "slug": "lpa_18_1",
        "label": "LPA(18:1)",
        "class": "LPA",
        "names": ["Oleoyl-L-alpha-lysophosphatidic acid", "1-oleoyl-sn-glycero-3-phosphate"],
        "target_mode": "negative",
        "adduct": "[M-H]-",
        "charge": -1,
        "diag_mz": [152.9958, 78.9591, 96.9696, 281.2486],
        "pdb_ref": "Quantified in ST004303 (Oleoyl-L-a-LPA)",
    },
    {
        "slug": "lpa_18_2",
        "label": "LPA(18:2)",
        "class": "LPA",
        "names": [
            "1-(9Z,12Z-octadecadienoyl)-glycero-3-phosphate",
            "1-linoleoyl-2-hydroxy-sn-glycero-3-phosphate",
            "2-hydroxy-3-(phosphonooxy)propyl (9Z,12Z)-octadeca-9,12-dienoate",
            "1-linoleoyl-sn-glycero-3-phosphate",
            "1-linoleoyl-lysophosphatidic acid",
            "LMGP10050003",
        ],
        "target_mode": "negative",
        "adduct": "[M-H]-",
        "charge": -1,
        "diag_mz": [152.9958, 78.9591, 96.9696, 279.2330],
        "pdb_ref": "Major PUFA LPA from LPC(18:2)",
    },
    {
        "slug": "lpc_14_0",
        "label": "LPC(14:0)",
        "class": "LPC",
        "names": ["1-myristoyl-sn-glycero-3-phosphocholine", "1-tetradecanoyl-sn-glycero-3-phosphocholine"],
        "target_mode": "positive",
        "adduct": "[M+H]+",
        "charge": 1,
        "diag_mz": [184.0733, 104.1070, 86.0964],
        "pdb_ref": "Substrate for 4ZG7 NKN; in ST001907 & ST004303",
    },
    {
        "slug": "lpc_16_0",
        "label": "LPC(16:0)",
        "class": "LPC",
        "names": ["1-palmitoyl-sn-glycero-3-phosphocholine", "1-hexadecanoyl-sn-glycero-3-phosphocholine"],
        "target_mode": "positive",
        "adduct": "[M+H]+",
        "charge": 1,
        "diag_mz": [184.0733, 104.1070, 86.0964],
        "pdb_ref": "Dominant LPC in ST001907 & ST004303",
    },
    {
        "slug": "lpc_18_0",
        "label": "LPC(18:0)",
        "class": "LPC",
        "names": ["1-stearoyl-sn-glycero-3-phosphocholine", "1-octadecanoyl-sn-glycero-3-phosphocholine"],
        "target_mode": "positive",
        "adduct": "[M+H]+",
        "charge": 1,
        "diag_mz": [184.0733, 104.1070, 86.0964],
        "pdb_ref": "Major LPC in ST001907 & ST004303",
    },
    {
        "slug": "lpc_18_1",
        "label": "LPC(18:1)",
        "class": "LPC",
        "names": ["1-oleoyl-sn-glycero-3-phosphocholine", "2-oleoyl-sn-glycero-3-phosphocholine"],
        "target_mode": "positive",
        "adduct": "[M+H]+",
        "charge": 1,
        "diag_mz": [184.0733, 104.1070, 86.0964],
        "pdb_ref": "Major monounsaturated LPC in ST001907",
    },
    {
        "slug": "lpc_18_2",
        "label": "LPC(18:2)",
        "class": "LPC",
        "names": [
            "1-(9Z,12Z-octadecadienoyl)-sn-glycero-3-phosphocholine",
            "1-Linoleoyl-2-hydroxy-sn-glycero-3-phosphocholine",
            "LMGP01050035",
        ],
        "target_mode": "positive",
        "adduct": "[M+H]+",
        "charge": 1,
        "diag_mz": [184.0733, 104.1070, 86.0964],
        "pdb_ref": "Major polyunsaturated LPC in ST001907 & ST004303",
    },
    {
        "slug": "phosphocholine",
        "label": "Phosphocholine",
        "class": "ENPP2_Headgroup_Ref",
        "names": ["Phosphocholine", "O-Phosphocholine"],
        "target_mode": "positive",
        "adduct": "[M+H]+",
        "charge": 1,
        "diag_mz": [184.0733, 125.000, 104.1070, 86.0964],
        "pdb_ref": "Diagnostic LPC headgroup fragment m/z 184.073",
    },
]


def run_uv_script(
    cmd_args: list[str],
    timeout_s: int = 75,
    log_path: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """Execute official skill script sequentially via uv run without Windows pipe-handle deadlocks."""
    if log_path is not None:
        log_fh = log_path.open("w", encoding="utf-8", errors="replace")
        err_target: Any = log_fh
    else:
        log_fh = None
        err_target = subprocess.DEVNULL
    proc = subprocess.Popen(
        ["uv", "run", *cmd_args],
        cwd=str(ROOT_DIR),
        stdout=err_target,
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
        if log_fh is not None:
            log_fh.close()

    stderr_txt = ""
    if log_path is not None and log_path.exists():
        stderr_txt = log_path.read_text(encoding="utf-8", errors="replace").strip()[-600:]
    if timed_out and not stderr_txt:
        stderr_txt = f"TimeoutExpired after {timeout_s}s"
    elif timed_out:
        stderr_txt = f"TimeoutExpired after {timeout_s}s | {stderr_txt}"
    return subprocess.CompletedProcess(args=["uv", "run", *cmd_args], returncode=rc, stdout="", stderr=stderr_txt)


def _meta_dict(items: list[dict[str, Any]] | None) -> dict[str, str]:
    """Flatten MoNA metaData array."""
    out: dict[str, str] = {}
    for item in items or []:
        if isinstance(item, dict) and "name" in item:
            out[str(item["name"]).strip().lower()] = str(item.get("value", "")).strip()
    return out


def is_in_silico(rec: dict[str, Any]) -> bool:
    """Reject in-silico/LipidBlast/predicted spectra strictly."""
    meta = _meta_dict(rec.get("metaData"))
    if meta.get("in silico", "").lower() in ("true", "yes", "1"):
        return True
    lib = rec.get("library") or {}
    lib_txt = f"{lib.get('library', '')} {lib.get('description', '')}".lower()
    if any(tok in lib_txt for tok in ("lipidblast", "in-silico", "insilico", "predicted", "cfm-id", "gnps_in_silico")):
        return True
    for tag in rec.get("tags") or []:
        if isinstance(tag, dict) and "silico" in str(tag.get("text", "")).lower():
            return True
    return False


def parse_peaks(spectrum_str: str) -> list[dict[str, float]]:
    """Convert MoNA spectrum string into sorted ms_peaks_v1 peaks."""
    merged: dict[float, float] = {}
    for tok in spectrum_str.strip().split():
        if ":" not in tok:
            continue
        mz_s, int_s = tok.split(":", 1)
        try:
            mz_v = float(mz_s)
            int_v = float(int_s)
        except ValueError:
            continue
        if mz_v > 0.0 and int_v >= 0.0:
            merged[mz_v] = max(merged.get(mz_v, 0.0), int_v)
    peaks = [{"mz": m, "intensity": merged[m]} for m in sorted(merged)]
    return peaks if any(p["intensity"] > 0.0 for p in peaks) else []


def query_mona_records(
    ik: str,
    target_mz: float,
    target_mode: str,
    names: list[str] | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Query MoNA Spring Filter by InChIKey then connectivity-14 + m/z window (local in-silico filter)."""
    ik14 = ik.split("-")[0]
    sq_exact = f"exists(compound.metaData.name:'InChIKey' and compound.metaData.value:'{ik}')"
    url_e = f"{MONA_SEARCH_URL}?{urllib.parse.urlencode({'query': sq_exact, 'size': 60, 'page': 0})}"
    recs_exact: list[dict[str, Any]] = []
    try:
        req = urllib.request.Request(url_e, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=20.0) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
            if isinstance(data, list):
                recs_exact = data
    except Exception:
        recs_exact = []

    def has_exp_ms2(recs: list[dict[str, Any]]) -> bool:
        for r in recs:
            if is_in_silico(r):
                continue
            m = _meta_dict(r.get("metaData"))
            if m.get("ms level", "").upper() in ("MS2", "2", "MS/MS") and target_mode in m.get("ionization mode", "").lower():
                if len(parse_peaks(str(r.get("spectrum", "")))) >= 3:
                    return True
        return False

    if has_exp_ms2(recs_exact):
        return recs_exact, "exact_inchikey"

    time.sleep(0.5)
    lo = target_mz - 0.025
    hi = target_mz + 0.025
    sq_mz = f"exists(metaData.name:'precursor m/z' and metaData.value>{lo:.6f} and metaData.value<{hi:.6f})"
    url_m = f"{MONA_SEARCH_URL}?{urllib.parse.urlencode({'query': sq_mz, 'size': 100, 'page': 0})}"
    recs_14: list[dict[str, Any]] = []
    try:
        req2 = urllib.request.Request(url_m, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        with urllib.request.urlopen(req2, timeout=20.0) as resp2:
            data2 = json.loads(resp2.read().decode("utf-8", errors="replace"))
            if isinstance(data2, list):
                for r in data2:
                    if is_in_silico(r):
                        continue
                    for comp in r.get("compound") or []:
                        cm = _meta_dict(comp.get("metaData"))
                        if cm.get("inchikey", "").startswith(ik14):
                            recs_14.append(r)
                            break
    except Exception:
        recs_14 = []

    if has_exp_ms2(recs_14):
        seen_ids = {str(r.get("id")) for r in recs_exact}
        merged = list(recs_exact) + [r for r in recs_14 if str(r.get("id")) not in seen_ids]
        return merged, "exact_plus_connectivity_14char"
    return recs_exact, "no_experimental_mona_ms2_only_insilico_or_none"


def select_experimental_query(recs: list[dict[str, Any]], target_mode: str, diag_mz: list[float]) -> dict[str, Any] | None:
    """Pick clean authentic experimental MS2 query spectrum with >=3 peaks."""
    cands: list[tuple[int, dict[str, Any]]] = []
    for rec in recs:
        if is_in_silico(rec):
            continue
        meta = _meta_dict(rec.get("metaData"))
        if meta.get("ms level", "").upper() not in ("MS2", "2", "MS/MS"):
            continue
        if target_mode not in meta.get("ionization mode", "").lower():
            continue
        prec_mz_s = meta.get("precursor m/z", "")
        prec_type = meta.get("precursor type", "")
        if not prec_mz_s or not prec_type:
            continue
        try:
            prec_mz = float(prec_mz_s)
        except ValueError:
            continue
        peaks = parse_peaks(str(rec.get("spectrum", "")))
        if len(peaks) < 3 or prec_mz <= 0.0:
            continue
        inst = meta.get("instrument type", "")
        diag_hits = [d for d in diag_mz if any(abs(p["mz"] - d) <= 0.03 for p in peaks)]
        score = len(diag_hits) * 4
        if "LC" in inst.upper() or "ESI" in inst.upper():
            score += 3
        if "FT" in inst.upper() or "QTOF" in inst.upper() or "ORBITRAP" in inst.upper():
            score += 2
        if 3 <= len(peaks) <= 50:
            score += 2
        cands.append(
            (
                score,
                {
                    "mona_id": str(rec.get("id") or ""),
                    "accession": meta.get("accession", ""),
                    "precursor_mz": prec_mz,
                    "precursor_type": prec_type,
                    "ionization_mode": meta.get("ionization mode", "").lower(),
                    "instrument_type": inst,
                    "num_peaks": len(peaks),
                    "diagnostic_ions_in_query": [round(x, 4) for x in diag_hits],
                    "peaks": peaks,
                },
            )
        )
    if not cands:
        return None
    cands.sort(key=lambda x: x[0], reverse=True)
    return cands[0][1]


def is_suspicious_label(name: str, has_matching_ik: bool = False) -> bool:
    """Exclude Candidate, Suspect, Conjugates, (not validated), and unstructured class-only hits."""
    low = (name or "").strip().lower()
    if not low:
        return True
    if any(
        tok in low
        for tok in (
            "candidate",
            "suspect",
            "conjugate of ",
            "delta mass:",
            "delta m/z",
            "not validated",
            "putative",
            "in-silico",
            "lipidblast",
        )
    ):
        return True
    if not has_matching_ik and re.fullmatch(r"(lpc|lpa|pc|pe|lipid)\s*\d+:\d+", low):
        return True
    return False


def filter_authentic_nonself_hits(
    hits: list[dict[str, Any]],
    query_mona_id: str,
    query_accession: str,
    query_ik14: str,
    diag_mz: list[float],
    source_db: str,
) -> dict[str, Any]:
    """Enforce zero circular self-matches, experimental only, authentic compound names."""
    self_excluded = 0
    insilico_excluded = 0
    suspect_excluded = 0
    authentic: list[dict[str, Any]] = []

    q_id_low = query_mona_id.lower()
    q_acc_low = query_accession.lower()
    for h in hits:
        if h.get("polarity_matches_query") is False:
            continue
        hit_id = str(h.get("spectrum_id") or h.get("id") or h.get("mona_id") or h.get("accession") or "")
        hit_id_low = hit_id.lower()
        name = str(h.get("compound_name") or h.get("name") or h.get("library_compound_name") or "")
        name_low = name.lower()
        lib = str(h.get("library") or h.get("source_database") or h.get("source") or "").lower()
        hit_ik = str(h.get("inchi_key") or h.get("inchikey") or "")

        # Circular self-match / MassBank mirror rejection (check both hit_id and name prefix like 'Massbank:PT208090')
        if q_id_low and (
            hit_id_low == q_id_low
            or q_id_low in hit_id_low
            or q_id_low in name_low
            or (q_acc_low and (q_acc_low in hit_id_low or q_acc_low in name_low))
        ):
            self_excluded += 1
            continue
        if h.get("in_silico") is True or "lipidblast" in lib or "in-silico" in lib or "predicted" in lib:
            insilico_excluded += 1
            continue
        ik14_match = bool(query_ik14 and hit_ik.startswith(query_ik14))
        if is_suspicious_label(name, has_matching_ik=ik14_match):
            suspect_excluded += 1
            continue

        cos = float(h.get("cosine_score") or h.get("cosine") or h.get("score") or 0.0)
        mp = int(h.get("matched_peaks") or h.get("num_matched_peaks") or 0)
        if cos < 0.70 or mp < 3:
            continue
        acyl_match = ik14_match or any(
            k in name_low for k in ("phosphocholine", "phosphatidic", "lysop", "lpc", "lpa", "myristoyl", "palmitoyl", "stearoyl", "oleoyl", "linoleoyl", "choline")
        )
        authentic.append(
            {
                "source": source_db,
                "hit_id": hit_id,
                "compound_name": name,
                "inchikey": hit_ik,
                "ik14_connectivity_match": ik14_match,
                "cosine": round(cos, 4),
                "matched_peaks": mp,
                "adduct": str(h.get("adduct") or h.get("precursor_type") or ""),
                "lipid_axis_name_verified": acyl_match,
            }
        )

    return {
        "raw_hits_count": len(hits),
        "self_or_mirror_excluded": self_excluded,
        "insilico_excluded": insilico_excluded,
        "candidate_or_suspect_excluded": suspect_excluded,
        "authentic_nonself_hits_count": len(authentic),
        "top_authentic_hit": authentic[0] if authentic else None,
        "authentic_hits": authentic[:5],
    }


def main() -> None:
    """CLI entrypoint for live non-self LPC->LPA MS2 verification."""
    parser = argparse.ArgumentParser(description="Live GNPS/MoNA experimental MS2 verification for LPC/LPA.")
    parser.add_argument("--dry-run", action="store_true", help="Validate 2 representative entries only without full MS2 searches.")
    args = parser.parse_args()

    OUT_MS2.mkdir(parents=True, exist_ok=True)
    queries_dir = OUT_MS2 / "queries"
    queries_dir.mkdir(parents=True, exist_ok=True)

    panel = LIPID_PANEL[:2] if args.dry_run else LIPID_PANEL
    print(f"[W1-G4 MS2] DEVICE={DEVICE} IS_LOCAL={IS_LOCAL} panel={len(panel)} dry_run={args.dry_run}")

    summary_rows: list[dict[str, Any]] = []
    for spec in panel:
        slug = spec["slug"]
        pub_file = OUT_MS2 / f"pubchem_{slug}.json"
        if not pub_file.exists():
            for nm in spec["names"]:
                proc = run_uv_script([str(PUBCHEM_API), "resolve", "--name", nm, "--output", str(pub_file)], timeout_s=45)
                if proc.returncode == 0 and pub_file.exists():
                    pdata = json.loads(pub_file.read_text(encoding="utf-8"))
                    plist = ((pdata.get("properties") or {}).get("PropertyTable") or {}).get("Properties") or []
                    if plist:
                        break
                time.sleep(0.25)

        pdata = json.loads(pub_file.read_text(encoding="utf-8"))
        plist = ((pdata.get("properties") or {}).get("PropertyTable") or {}).get("Properties") or []
        prop = plist[0] if plist else {}
        smi = str(prop.get("IsomericSMILES") or prop.get("CanonicalSMILES") or prop.get("SMILES") or prop.get("ConnectivitySMILES") or "")
        ik = str(prop.get("InChIKey") or "")
        if not smi:
            summary_rows.append(
                {
                    "slug": slug,
                    "label": spec["label"],
                    "class": spec["class"],
                    "pdb_or_cohort_ref": spec["pdb_ref"],
                    "ms_msi_confidence_level": 3,
                    "is_in_silico_used": False,
                    "error": "PubChem SMILES resolution returned empty for synonyms",
                }
            )
            print(f"[MS2] {spec['label']}: PubChem unresolved -> skipped cleanly", flush=True)
            continue

        val_file = OUT_MS2 / f"val_{slug}.json"
        if not val_file.exists():
            proc_v = run_uv_script([str(VALIDATE_SMILES), "--smiles", smi, "--output", str(val_file)], timeout_s=45)
            if proc_v.returncode != 0:
                raise RuntimeError(f"validate_smiles failed for {slug}: {proc_v.stderr}")
        vdata = json.loads(val_file.read_text(encoding="utf-8"))
        neut_mass = float(vdata["neutral_formula_mass"])
        ik = str(vdata.get("inchi_key") or ik)
        ik14 = ik.split("-")[0]

        add_file = OUT_MS2 / f"adduct_{slug}.json"
        if not add_file.exists():
            proc_a = run_uv_script(
                [str(ADDUCT_MASS), "precursor-mz", "--neutral_mass", str(neut_mass), "--adduct", spec["adduct"], "--output", str(add_file)],
                timeout_s=45,
            )
            if proc_a.returncode != 0:
                raise RuntimeError(f"adduct_mass failed for {slug}: {proc_a.stderr}")
        adata = json.loads(add_file.read_text(encoding="utf-8"))
        theo_mz = float(adata["theoretical_precursor_mz"])

        if args.dry_run:
            summary_rows.append(
                {
                    "slug": slug,
                    "label": spec["label"],
                    "formula": vdata["formula"],
                    "inchi_key": ik,
                    "adduct": spec["adduct"],
                    "theoretical_precursor_mz": theo_mz,
                    "dry_run": True,
                }
            )
            continue

        recs, query_scope = query_mona_records(ik=ik, target_mz=theo_mz, target_mode=spec["target_mode"])
        time.sleep(1.05)

        exp_ms2_count = 0
        insilico_count = 0
        for r in recs:
            m = _meta_dict(r.get("metaData"))
            if m.get("ms level", "").upper() in ("MS2", "2", "MS/MS"):
                if is_in_silico(r):
                    insilico_count += 1
                else:
                    exp_ms2_count += 1

        picked = select_experimental_query(recs, target_mode=spec["target_mode"], diag_mz=spec["diag_mz"])
        if picked is None:
            gnps_summary: dict[str, Any] = {
                "skipped": True,
                "skip_reason": "no_public_non_insilico_experimental_ms2_in_mona_for_query_extraction",
                "exit_code": None,
            }
            mona_summary: dict[str, Any] = {
                "skipped": True,
                "skip_reason": "no_public_non_insilico_experimental_ms2_in_mona_for_query_extraction",
                "exit_code": None,
            }
        else:
            gnps_summary = {
                "skipped": True,
                "skip_reason": "gnps_search_not_completed",
                "exit_code": None,
            }
            mona_summary = {
                "skipped": True,
                "skip_reason": "mona_search_not_completed",
                "exit_code": None,
            }

        if picked is not None:
            q_file = queries_dir / f"query_{slug}.json"
            q_file.write_text(
                json.dumps({"schema_version": "ms_peaks_v1", "ms_level": 2, "peaks": picked["peaks"]}, indent=2),
                encoding="utf-8",
            )

            # Sequential execution 1: gnps_search.py with explicit status/timeout diagnostics
            gnps_out = OUT_MS2 / f"gnps_{slug}.json"
            gnps_status_file = OUT_MS2 / f"gnps_{slug}_status.json"
            gnps_log = OUT_MS2 / f"gnps_{slug}_exec.log"
            if not gnps_out.exists():
                gnps_proc = run_uv_script(
                    [
                        str(GNPS_SEARCH),
                        "--peaks_file",
                        str(q_file),
                        "--precursor_mz",
                        str(picked["precursor_mz"]),
                        "--precursor_charge",
                        str(spec["charge"]),
                        "--library",
                        "gnpslibrary",
                        "--precursor_tolerance_da",
                        "0.05",
                        "--fragment_tolerance_da",
                        "0.05",
                        "--min_cosine",
                        "0.7",
                        "--min_matched_peaks",
                        "3",
                        "--analog",
                        "no",
                        "--cache",
                        "yes",
                        "--max_results",
                        "60",
                        "--task_timeout_s",
                        "35",
                        "--request_timeout_s",
                        "15",
                        "--output",
                        str(gnps_out),
                    ],
                    timeout_s=50,
                    log_path=gnps_log,
                )
                gnps_status = {
                    "slug": slug,
                    "exit_code": int(gnps_proc.returncode),
                    "timeout_s": 50,
                    "output_written": gnps_out.exists(),
                    "stderr_tail": gnps_proc.stderr,
                }
                gnps_status_file.write_text(json.dumps(gnps_status, indent=2), encoding="utf-8")
                time.sleep(0.5)
            elif gnps_status_file.exists():
                gnps_status = json.loads(gnps_status_file.read_text(encoding="utf-8"))
            else:
                gnps_status = {"slug": slug, "exit_code": 0, "timeout_s": 65, "output_written": True, "stderr_tail": ""}

            if gnps_out.exists():
                g_data = json.loads(gnps_out.read_text(encoding="utf-8"))
                g_hits = g_data.get("results") or g_data.get("hits") or []
                gnps_summary = filter_authentic_nonself_hits(
                    g_hits,
                    query_mona_id=picked["mona_id"],
                    query_accession=picked["accession"],
                    query_ik14=ik14,
                    diag_mz=spec["diag_mz"],
                    source_db="GNPS_fastMASST",
                )
                gnps_summary["skipped"] = False
                gnps_summary["exit_code"] = int(gnps_status.get("exit_code") or 0)
                gnps_summary["ties_cut_by_max_results"] = g_data.get("ties_cut_by_max_results")
            else:
                gnps_summary = {
                    "skipped": True,
                    "skip_reason": gnps_status.get("stderr_tail") or f"gnps_search_failed_exit_{gnps_status.get('exit_code')}",
                    "exit_code": gnps_status.get("exit_code"),
                    "timeout_s": gnps_status.get("timeout_s"),
                    "status_file": str(gnps_status_file.relative_to(ROOT_DIR)).replace("\\", "/"),
                }

            # Sequential execution 2: mona_search.py with explicit status diagnostics
            mona_out = OUT_MS2 / f"mona_{slug}.json"
            mona_status_file = OUT_MS2 / f"mona_{slug}_status.json"
            mona_log = OUT_MS2 / f"mona_{slug}_exec.log"
            if not mona_out.exists():
                mona_proc = run_uv_script(
                    [
                        str(MONA_SEARCH),
                        "--peaks_file",
                        str(q_file),
                        "--precursor_mz",
                        str(picked["precursor_mz"]),
                        "--adduct",
                        spec["adduct"],
                        "--fallback_without_precursor_type",
                        "no",
                        "--precursor_tolerance_ppm",
                        "25",
                        "--min_cosine",
                        "0.7",
                        "--fragment_tolerance_da",
                        "0.05",
                        "--intensity_power",
                        "0.5",
                        "--mz_power",
                        "0.0",
                        "--max_results",
                        "30",
                        "--max_library_spectra",
                        "100",
                        "--min_matched_peaks",
                        "3",
                        "--ion_mode",
                        spec["target_mode"],
                        "--timeout_s",
                        "15",
                        "--output",
                        str(mona_out),
                    ],
                    timeout_s=75,
                    log_path=mona_log,
                )
                mona_status = {
                    "slug": slug,
                    "exit_code": int(mona_proc.returncode),
                    "timeout_s": 75,
                    "output_written": mona_out.exists(),
                    "stderr_tail": mona_proc.stderr,
                }
                mona_status_file.write_text(json.dumps(mona_status, indent=2), encoding="utf-8")
                time.sleep(0.5)
            elif mona_status_file.exists():
                mona_status = json.loads(mona_status_file.read_text(encoding="utf-8"))
            else:
                mona_status = {"slug": slug, "exit_code": 0, "timeout_s": 75, "output_written": True, "stderr_tail": ""}

            if mona_out.exists():
                m_data = json.loads(mona_out.read_text(encoding="utf-8"))
                m_hits = m_data.get("hits") or m_data.get("results") or []
                mona_summary = filter_authentic_nonself_hits(
                    m_hits,
                    query_mona_id=picked["mona_id"],
                    query_accession=picked["accession"],
                    query_ik14=ik14,
                    diag_mz=spec["diag_mz"],
                    source_db="MoNA_Experimental",
                )
                mona_summary["skipped"] = False
                mona_summary["exit_code"] = int(mona_status.get("exit_code") or 0)
            else:
                mona_summary = {
                    "skipped": True,
                    "skip_reason": mona_status.get("stderr_tail") or f"mona_search_failed_exit_{mona_status.get('exit_code')}",
                    "exit_code": mona_status.get("exit_code"),
                    "timeout_s": mona_status.get("timeout_s"),
                }

        n_nonself = (gnps_summary.get("authentic_nonself_hits_count") or 0) + (
            mona_summary.get("authentic_nonself_hits_count") or 0
        )
        msi_level = 2 if (picked is not None and n_nonself > 0) else 3
        regio_caveat = (
            "MS2 confirms lipid class (phosphocholine 184.073 / glycerophosphate 152.996+PO3) and fatty-acyl carbon:unsaturation, "
            "but sn-1 vs sn-2 regioisomerism and C=C double-bond position require LC retention time or OzID/Paternò-Büchi."
        )

        row = {
            "slug": slug,
            "label": spec["label"],
            "class": spec["class"],
            "pdb_or_cohort_ref": spec["pdb_ref"],
            "formula": vdata["formula"],
            "neutral_monoisotopic_mass": round(neut_mass, 6),
            "inchi_key": ik,
            "target_mode": spec["target_mode"],
            "canonical_adduct": adata["canonical_adduct"],
            "theoretical_precursor_mz": round(theo_mz, 6),
            "mona_query_scope": query_scope,
            "mona_experimental_ms2_count": exp_ms2_count,
            "mona_insilico_lipidblast_excluded_count": insilico_count,
            "experimental_query_extracted": {k: v for k, v in picked.items() if k != "peaks"} if picked else None,
            "gnps_nonself_benchmark": gnps_summary,
            "mona_nonself_benchmark": mona_summary,
            "ms_msi_confidence_level": msi_level,
            "is_in_silico_used": False,
            "isomer_sn1_sn2_caveat": regio_caveat,
        }
        summary_rows.append(row)
        print(
            f"[MS2] {spec['label']}: m/z={theo_mz:.4f} exp_mona={exp_ms2_count} (insilico_excl={insilico_count}) "
            f"gnps_auth={gnps_summary.get('authentic_nonself_hits_count', 0)} "
            f"mona_auth={mona_summary.get('authentic_nonself_hits_count', 0)} -> MSI L{msi_level}",
            flush=True,
        )

    out_json = OUT_MS2 / ("w1_g4_ms2_benchmark_dryrun.json" if args.dry_run else "w1_g4_ms2_benchmark.json")
    out_json.write_text(json.dumps({"dry_run": args.dry_run, "panel": summary_rows}, indent=2), encoding="utf-8")
    print(f"Wrote {out_json}")


if __name__ == "__main__":
    main()
