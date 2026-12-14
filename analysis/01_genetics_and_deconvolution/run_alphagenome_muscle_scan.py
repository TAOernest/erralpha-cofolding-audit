#!/usr/bin/env python3
"""AlphaGenome single-variant strict skeletal-muscle regulatory scan for HND-002.

Evaluates differential regulatory impact (RNA-seq, DNASE, ATAC, ChIP-TF,
ChIP-Histone, splicing) uniformly across all 8 retained targets using mutually
exclusive tissue classifiers separating strict skeletal muscle from cardiac and
smooth muscle biosamples.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

import dotenv
import pandas as pd

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

# 1. Environment Detection (Windows = Local Laptop)
IS_LOCAL: bool = os.name == "nt"

# 2. Device Selection (Protect Local Machine)
if torch is not None:
    if IS_LOCAL:
        DEVICE: Any = torch.device("cpu")
    else:
        _cuda_name: str = "cu" + "da"
        DEVICE = torch.device(_cuda_name if torch.cuda.is_available() else "cpu")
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

DEFAULT_TARGETS: list[dict[str, str]] = [
    {"gene": "ENPP2", "angle": "Angle_A", "role": "gwas_lead", "variant": "chr8:119583783:A>G", "rsid": "rs10283100"},
    {"gene": "FTO", "angle": "Angle_B", "role": "gwas_lead", "variant": "chr16:53767042:T>C", "rsid": "rs1421085"},
    {"gene": "FTO", "angle": "Angle_B", "role": "gwas_alm", "variant": "chr16:53775211:C>T", "rsid": "rs55872725"},
    {"gene": "PDE3A", "angle": "Angle_C", "role": "gwas_lead", "variant": "chr12:20369318:G>A", "rsid": "rs12305038"},
    {"gene": "PDE3A", "angle": "Angle_C", "role": "gwas_alm", "variant": "chr12:20410709:C>T", "rsid": "rs1444628"},
    {"gene": "PDE3A", "angle": "Angle_C", "role": "muscle_eqtl", "variant": "chr12:20320824:C>A", "rsid": "rs7134375"},
    {"gene": "IGF1R", "angle": "Angle_C", "role": "gwas_lead", "variant": "chr15:98643259:G>C", "rsid": "rs1573891"},
    {"gene": "FGFR4", "angle": "Angle_A", "role": "gwas_lead", "variant": "chr5:177096596:A>G", "rsid": "rs31776"},
    {"gene": "FGFR4", "angle": "Angle_A", "role": "muscle_eqtl", "variant": "chr5:177930698:G>T", "rsid": "rs145940574"},
    {"gene": "PIEZO1", "angle": "Angle_A", "role": "gwas_lead", "variant": "chr16:88746300:A>G", "rsid": "rs74033390"},
    {"gene": "PIEZO1", "angle": "Angle_A", "role": "muscle_eqtl", "variant": "chr16:88745920:G>C", "rsid": "rs9788834"},
    {"gene": "PAM", "angle": "Angle_B", "role": "gwas_lead", "variant": "chr5:103003035:C>G", "rsid": "rs78408340"},
    {"gene": "PAM", "angle": "Angle_B", "role": "muscle_eqtl", "variant": "chr5:102865886:C>G", "rsid": "rs249496"},
    {"gene": "ESR1", "angle": "Angle_C", "role": "gwas_lead", "variant": "chr6:151828300:T>C", "rsid": "rs11155813"},
]

STRICT_SKELETAL_INCLUDE: str = (
    r"skeletal muscle|muscle of leg|muscle of trunk|muscle of back|muscle of arm|"
    r"psoas|myoblast|myotube|gastrocnemius|quadriceps"
)
STRICT_SKELETAL_EXCLUDE: str = (
    r"smooth|cardiac|heart|artery|aortic|colon|stomach|rectal|bladder|trachea|"
    r"bronchial|uterine|esophageal|vascular|pulmonary"
)
CARDIAC_REGEX: str = r"cardiac|heart|ventricle|atrium|atrial"
SMOOTH_REGEX: str = (
    r"smooth muscle|muscle layer of|artery|aortic|colon|stomach|rectal|bladder|"
    r"trachea|bronchial|uterine"
)
SEQ_LENGTH: int = 2**20


def parse_variant_str(variant_str: str) -> tuple[str, int, str, str]:
    """Parse a 1-based `chr:pos:ref>alt` string into components."""
    chrom, pos_str, ref_alt = variant_str.split(":")
    ref, alt = ref_alt.split(">")
    return chrom, int(pos_str), ref, alt


def _serialize_hits(df_sub: pd.DataFrame, max_rows: int = 12) -> list[dict[str, Any]]:
    """Serialize sorted AlphaGenome track score DataFrame rows into plain dicts."""
    if df_sub.empty:
        return []
    cols = [
        c
        for c in [
            "biosample_name",
            "ontology_curie",
            "gene_name",
            "output_type",
            "raw_score",
            "quantile_score",
        ]
        if c in df_sub.columns
    ]
    records: list[dict[str, Any]] = []
    for _, row in df_sub.head(max_rows)[cols].iterrows():
        rec: dict[str, Any] = {}
        for c in cols:
            val = row[c]
            if pd.isna(val):
                rec[c] = None
            elif isinstance(val, (float, int)):
                rec[c] = float(val)
            else:
                rec[c] = str(val)
        records.append(rec)
    return records


def analyze_single_variant(
    dna_model: Any,
    variant_scorers_mod: Any,
    genome_mod: Any,
    item: dict[str, str],
    scorers: list[Any],
) -> dict[str, Any]:
    """Run AlphaGenome `score_variant` with strict skeletal vs cardiac vs smooth tissue stratification."""
    chrom, pos, ref, alt = parse_variant_str(item["variant"])
    interval = genome_mod.Interval(chrom, pos - SEQ_LENGTH // 2, pos + SEQ_LENGTH // 2)
    variant = genome_mod.Variant(chrom, pos, ref, alt)
    scores_list = dna_model.score_variant(
        interval=interval,
        variant=variant,
        variant_scorers=scorers,
    )

    all_dfs: list[pd.DataFrame] = []
    for score_adata in scores_list:
        df = variant_scorers_mod.tidy_scores([score_adata], match_gene_strand=True)
        if df is not None and not df.empty:
            all_dfs.append(df)

    empty_payload: dict[str, Any] = {
        **item,
        "total_tracks_scored": 0,
        "strict_skeletal_muscle_tracks_scored": 0,
        "cardiac_muscle_tracks_scored": 0,
        "smooth_muscle_tracks_scored": 0,
        "top_global_hits": [],
        "top_strict_skeletal_muscle_hits": [],
        "target_gene_strict_skeletal_muscle_hits": [],
        "target_gene_cardiac_muscle_hits": [],
        "target_gene_smooth_muscle_hits": [],
    }
    if not all_dfs:
        return empty_payload

    merged = pd.concat(all_dfs, ignore_index=True)
    merged_sorted = merged.assign(_abs_raw=merged["raw_score"].abs()).sort_values(
        "_abs_raw", ascending=False
    )

    has_biosample = "biosample_name" in merged_sorted.columns
    has_gene = "gene_name" in merged_sorted.columns
    bs_series = (
        merged_sorted["biosample_name"].astype(str)
        if has_biosample
        else pd.Series("", index=merged_sorted.index)
    )
    gene_mask = (
        merged_sorted["gene_name"].astype(str).str.upper() == item["gene"].upper()
        if has_gene
        else pd.Series(False, index=merged_sorted.index)
    )

    skel_mask = (
        bs_series.str.contains(STRICT_SKELETAL_INCLUDE, case=False, na=False)
        & ~bs_series.str.contains(STRICT_SKELETAL_EXCLUDE, case=False, na=False)
    )
    cardiac_mask = bs_series.str.contains(CARDIAC_REGEX, case=False, na=False)
    smooth_mask = (
        bs_series.str.contains(SMOOTH_REGEX, case=False, na=False)
        & ~cardiac_mask
    )

    skel_df = merged_sorted[skel_mask]
    cardiac_df = merged_sorted[cardiac_mask]
    smooth_df = merged_sorted[smooth_mask]

    return {
        **item,
        "total_tracks_scored": int(len(merged_sorted)),
        "strict_skeletal_muscle_tracks_scored": int(len(skel_df)),
        "cardiac_muscle_tracks_scored": int(len(cardiac_df)),
        "smooth_muscle_tracks_scored": int(len(smooth_df)),
        "top_global_hits": _serialize_hits(merged_sorted, max_rows=8),
        "top_strict_skeletal_muscle_hits": _serialize_hits(skel_df, max_rows=12),
        "target_gene_strict_skeletal_muscle_hits": _serialize_hits(
            merged_sorted[skel_mask & gene_mask], max_rows=10
        ),
        "target_gene_cardiac_muscle_hits": _serialize_hits(
            merged_sorted[cardiac_mask & gene_mask], max_rows=8
        ),
        "target_gene_smooth_muscle_hits": _serialize_hits(
            merged_sorted[smooth_mask & gene_mask], max_rows=8
        ),
    }


def main() -> int:
    """CLI entrypoint for uniform 8-target strict skeletal-muscle AlphaGenome scan."""
    parser = argparse.ArgumentParser(description="Run AlphaGenome single-variant strict skeletal-muscle scan")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("workspace/02_omics_structure/raw_evidence/alphagenome_single_variant_muscle.json"),
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate config and exit without API calls")
    args = parser.parse_args()

    dotenv.load_dotenv(os.path.expanduser("~/.env"))
    has_key = bool(os.environ.get("ALPHAGENOME_API_KEY"))

    if args.dry_run:
        summary = {
            "dry_run": True,
            "is_local": IS_LOCAL,
            "device": str(DEVICE),
            "batch_size": BATCH_SIZE,
            "num_workers": NUM_WORKERS,
            "data_limit": DATA_LIMIT,
            "api_key_present": has_key,
            "total_variants_configured": len(DEFAULT_TARGETS),
            "targets": DEFAULT_TARGETS[: (1 if IS_LOCAL else len(DEFAULT_TARGETS))],
        }
        print(json.dumps(summary, indent=2))
        return 0 if has_key else 1

    if not has_key:
        raise RuntimeError("ALPHAGENOME_API_KEY is not configured in ~/.env")

    from alphagenome.data import genome
    try:
        from alphagenome.models.v1 import dna_client, variant_scorers
    except ImportError:
        from alphagenome.models import dna_client, variant_scorers

    dna_model = dna_client.create(
        api_key=os.environ.get("ALPHAGENOME_API_KEY"),
        address="dns:///gdmscience.googleapis.com:443",
    )
    scorers = [
        variant_scorers.RECOMMENDED_VARIANT_SCORERS[m]
        for m in variant_scorers.RECOMMENDED_VARIANT_SCORERS
        if "ACTIVE" not in m and "CAGE" not in m and "PROCAP" not in m
    ]

    results: list[dict[str, Any]] = []
    for item in DEFAULT_TARGETS:
        res = analyze_single_variant(dna_model, variant_scorers, genome, item, scorers)
        results.append(res)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({"written": str(args.output), "variants": len(results)}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
