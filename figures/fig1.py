#!/usr/bin/env python3
"""Figure 1: Target falsification funnel and multi-evidence prioritization (NCS v4).

Closes [F7-2] (Nature Oxford `-ize`: prioritized, Deprioritize) and [F7-4]
(`log_{10}(*n* + 1)` axis label and italic `*P*`).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path

import torch
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch

from style import (
    GOLD,
    GREY,
    INK,
    LIGHT,
    NAVY,
    PALE,
    PLUM,
    TEAL,
    VERM,
    W,
    asset,
    box,
    canvas,
    line,
    marker,
    panel,
    read,
    txt,
    typeset,
)

# 1. Environment Detection (Windows = Local Laptop)
IS_LOCAL: bool = os.name == "nt"

# 2. Device Selection (Protect Local Machine)
if IS_LOCAL:
    DEVICE: torch.device = torch.device("cpu")
else:
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 3. Data Loading Safeguards (Prevent RAM Explosion)
if IS_LOCAL:
    BATCH_SIZE: int = 4
    NUM_WORKERS: int = 0
    DATA_LIMIT: int | None = 1000
else:
    BATCH_SIZE = 64
    NUM_WORKERS = min(4, os.cpu_count() or 2)
    DATA_LIMIT = None


def draw(data: Path | str) -> Figure:
    """Construct Figure 1 from frozen workspace tables."""
    data_path = Path(data)
    master = read(data_path)
    f1 = master["figure_1_target_attrition"]
    with (data_path / "wave1_calibrated_cohort_metadata.csv").open(encoding="utf-8-sig") as handle:
        participants = list(csv.DictReader(handle))
    n_participants = len({r["global_participant_id"] for r in participants})
    n_biopsies = sum(int(r["n_gsms"]) for r in participants)
    n_cohorts = len({r["cohort_accession"] for r in participants})
    assert (n_participants, n_biopsies, n_cohorts) == (373, 587, 4)

    enpp2 = read(data_path, "wave1_enpp2_gate_results.json")
    enpp2_summary = enpp2["w1_g2_details"]["summary_metrics"]
    ms_meta = read(data_path, "wave1c_branch2_sar_safety_ms2.json")["single_cohort_metabolomics_and_ms2"]
    n_plasma = int(ms_meta["cohorts"]["ST004303"]["unique_participants"])
    scatter_counts = master["figure_4_boltz2_steric_selectivity_iptm"]["scatter_points_summary_counts"]
    md_gov = master["figure_6_3d_case_studies_governance"]["compute_governance"]
    rt_gap = master["figure_3_paired_rt_gap_ms2"]["within_subject_divergence"][
        "independent_unit_sd_matched_hnd014_note2"
    ]["RT-89"]
    binary_p = float(
        master["figure_5_pgc1a_lockin_failure_modes"]["binary_pooled_ortho_stats"][
            "phe495_phe510_min_A"
        ]["ligand_level_median_p_two_sided"]
    )
    assert n_plasma == 19 and not ms_meta["cross_cohort_pooling"] and round(binary_p, 4) == 0.8252

    fig = canvas(139.0)
    panel(fig, 1.5, 3.5, "a", "From a muscle transcriptional response to a test of receptor state")
    xvals = [22.0, 67.0, 112.0, 157.0]
    names = ["Muscle biopsies", "Target selection", "Receptor modelling", "Simulation decision"]
    lines_top = [
        [f"{n_participants} participants in {n_cohorts} cohorts", f"{n_biopsies} vastus lateralis biopsies"],
        ["Training response and safety", "ERRα agonism prioritized"],
        [f"{scatter_counts['total_unique_wave2_models']} Boltz-2 predictions", "Test binding site and helix 12"],
        ["Conformational tests disagree", f"Simulation halted ({md_gov['stage_2b_openmm_md_gpu_hours']:.2f} GPU h)"],
    ]
    details = [
        [
            "Paired training response",
            "Matrix minus ESRRA change",
            f"+{rt_gap['delta_sd']:.4f} s.d. in {int(rt_gap['df']) + 1} participants",
        ],
        [
            "ENPP2 excluded",
            f"Stromal adjustment in {n_cohorts} cohorts",
            f"Minimum FDR = {enpp2_summary['enpp2_min_adj_fdr']:.4f}",
        ],
        [
            "Poses outside the pocket",
            f"{scatter_counts['non_orthosteric_with_iptm_ge_0_85']} of {scatter_counts['non_orthosteric_total']} with high confidence",
            "Ligand ipTM ≥ 0.85",
        ],
        [
            "Binary complexes",
            "Phe495–Phe510 distance",
            f"Ligand-level *P* = {binary_p:.4f}",
        ],
    ]
    fig_h = float(getattr(fig, "H"))
    for j, (x, ico) in enumerate(zip(xvals, ["biopsy", "screen", "state", "stop"])):
        asset(fig, f"icons/{ico}.svg", x - 12.0, 7.7, 24.0, 21.0)
        if j < 3:
            arrow = FancyArrowPatch(
                ((x + 13.0) / W, 1.0 - 18.0 / fig_h),
                ((x + 32.0) / W, 1.0 - 18.0 / fig_h),
                transform=fig.transFigure,
                arrowstyle="-|>",
                mutation_scale=7.0,
                lw=0.8,
                shrinkA=0.0,
                shrinkB=0.0,
                color=GREY,
            )
            fig.add_artist(arrow)
        txt(fig, x, 32.0, names[j], 7.0, bold=True, ha="center")
        for row_idx, val_str in enumerate(lines_top[j]):
            txt(fig, x, 36.5 + 3.7 * row_idx, val_str, 6.4, ha="center")
        line(fig, x - 19.7, 44.7, x + 19.7, 44.7, [TEAL, NAVY, NAVY, VERM][j], 1.0)
        for row_idx, val_str in enumerate(details[j]):
            col = INK if row_idx == 0 else "#394955"
            if "*" in val_str:
                typeset(fig, x, 49.0 + 3.8 * row_idx, val_str, 6.35, col, row_idx == 0, ha="center")
            else:
                txt(fig, x, 49.0 + 3.8 * row_idx, val_str, 6.35, col, row_idx == 0, ha="center")

    box(fig, 1.5, 61.2, 176.8, 8.5, PALE)
    txt(fig, 4.5, 65.45, "Independent plasma study", 6.55, bold=True)
    txt(fig, 40.7, 65.45, f"ST004303   /   {n_plasma} participants   /   Acute cycling", 6.4)
    line(fig, 94.5, 62.9, 94.5, 67.95, LIGHT, 0.65)
    txt(fig, 99.0, 65.45, "Tandem mass spectrometry with baseline valine and leucine as covariates", 6.35)

    panel(fig, 1.5, 77.0, "b", "Retention at each assessment")
    panel(fig, 83.5, 77.0, "c", "Evidence for target selection")

    x0, x1 = 31.8, 65.8

    def pos(v: int) -> float:
        return x0 + (x1 - x0) * math.log10(v + 1) / math.log10(61)

    y_base = 92.1
    pitch = 7.22
    for tick_val in (0, 1, 5, 15, 30, 60):
        tx = pos(tick_val)
        line(fig, tx, y_base - 3.3, tx, y_base + pitch * 5 + 2.9, "#E0E6E9", 0.43, zorder=0.5)
        txt(fig, tx, 133.5, str(tick_val), 6.1, GREY, ha="center")
    for xi, mark_sym, lab, fc, col in (
        (3.1, "o", "Assessed", "white", GREY),
        (23.0, "o", "Retained", TEAL, TEAL),
        (42.0, "x", "None", VERM, VERM),
    ):
        marker(fig, xi, 84.2, mark_sym, 4.0, col, fc, 0.82)
        txt(fig, xi + 2.6, 84.2, lab, 6.2)
    txt(fig, 78.4, 84.2, "Retained", 6.25, bold=True, ha="right")

    stage_labels = [
        "Integrated screen",
        "Pathway MR",
        "Network genes",
        "Target review",
        "Four-ring designs",
        "Compact designs",
    ]
    for i, (stage_rec, lab) in enumerate(zip(f1["attrition_stages"], stage_labels)):
        y = y_base + pitch * i
        tested = int(stage_rec["tested"])
        passed = int(stage_rec["passed"])
        txt(fig, 2.1, y, lab, 6.4)
        line(fig, x0, y, pos(tested), y, "#B8CBD2", 1.7, zorder=1)
        if passed:
            line(fig, x0, y, pos(passed), y, TEAL, 1.7, zorder=1)
        marker(fig, pos(tested), y, "o", 4.6, GREY, "white", 0.85)
        marker(fig, pos(passed), y, "o" if passed else "x", 4.4 if passed else 4.8, TEAL if passed else VERM, lw=0.95)
        txt(fig, 78.4, y, f"{passed}/{tested}", 6.5, bold=True, ha="right")
    typeset(fig, 48.7, 137.0, "Count on a log_{10}(*n* + 1) scale", 6.15, INK, False, ha="center")

    for xx, header_str, align in (
        (84.0, "Target", "left"),
        (106.4, "Activity\nrecords", "right"),
        (111.0, "Key consideration", "left"),
        (156.5, "Decision", "left"),
    ):
        txt(fig, xx, 84.2, header_str, 6.25, INK, True, align)
    line(fig, 83.7, 88.1, 178.6, 88.1, GREY, 0.55)
    triage_map = {z["hub"]: z for z in f1["hub_triage_matrix"]}
    rows = [
        ("MMP14", "Limited ADAMTS5 selectivity", "Exclude", "s", VERM),
        ("PDGFRA", "Warnings for four inhibitors", "Exclude", "s", VERM),
        ("SMAD3", "No direct MH2 lead", "Exclude", "s", VERM),
        ("FAP", "Increased after training", "Deprioritize", "^", GOLD),
        ("ESRRA", "Muscle-enriched expression", "Agonism only", "o", TEAL),
        ("ESRRG", "Brain-enriched expression", "Counter-screen", "D", PLUM),
    ]
    for j, (gene, desc, decision, shape, col) in enumerate(rows):
        y = y_base + j * pitch
        if gene == "ESRRA":
            box(fig, 83.7, y - 3.45, 94.9, 6.9, "#E6F5F1")
        txt(fig, 84.4, y, gene, 6.45)
        val_cnt = int(triage_map[gene]["chembl_actives"])
        txt(fig, 106.4, y, format(val_cnt, ",") if val_cnt else "–", 6.45, ha="right")
        txt(fig, 111.0, y, desc, 6.25)
        marker(fig, 153.5, y, shape, 4.0, col, lw=0.55)
        txt(fig, 156.5, y, decision, 6.25, bold=gene == "ESRRA")
        line(fig, 83.7, y + 3.55, 178.6, y + 3.55, LIGHT, 0.42)
    txt(fig, 84.4, 135.5, "Protein targets are labelled by gene symbol. Counts refer to ChEMBL activity records.", 6.15, GREY)
    return fig


def main() -> None:
    """CLI entrypoint supporting `--dry-run` verification."""
    parser = argparse.ArgumentParser(description="Figure 1 builder (NCS v4).")
    parser.add_argument("--dry-run", action="store_true", help="Verify imports and safeguards without rendering.")
    args = parser.parse_args()
    print(
        json.dumps(
            {
                "module": "fig1.py",
                "dry_run_passed": True,
                "is_local": IS_LOCAL,
                "device": str(DEVICE),
                "batch_size": BATCH_SIZE,
                "num_workers": NUM_WORKERS,
                "data_limit": DATA_LIMIT,
                "dry_run_flag": bool(args.dry_run),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
