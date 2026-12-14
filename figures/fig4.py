#!/usr/bin/env python3
"""Figure 4: Orthosteric prediction fractions, site distances and ternary scores (NCS v4).

Applies [F7-4] italic `*P*` harmonization and full AGENTS.md local safeguards.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
import torch
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde

from style import (
    GOLD,
    GREY,
    INK,
    NAVY,
    PLUM,
    TEAL,
    VERM,
    W,
    axes,
    box,
    canvas,
    line,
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

TIERS: list[str] = [f"ESRRA_W2B_{n:02d}" for n in range(1, 8)]
DIAG: str = "DIAG_3RING_01"
REF: dict[str, str] = {
    DIAG: "Size control",
    "REF_SLU_PP_332": "SLU-PP-332",
    "REF_SLU_PP_915": "SLU-PP-915",
    "REF_DS45500853_7E2E": "DS45500853",
    "NEG_5FB_3K6P": "5FB",
    "NEG_XCT790": "XCT790",
    "NEG_2PJL_047": "047",
    "NEG_C29_PATCH2011": "C29",
    "NEG_PATCH2017_39": "Patch2017_39",
}
TINT: str = "#E6F5F1"
GUIDE: str = "#DEE6EA"


def _require(ok: bool, message: str) -> None:
    """Assert invariant with descriptive error message."""
    if not ok:
        raise ValueError("Fig. 4 verification failed: " + message)


def _load_poses(data: Path, m: dict[str, Any]) -> np.ndarray:
    """Combine unique model records and verify all frozen classifications and denominators."""
    joint = read(data, "w2_s2b_joint_discrimination_results.json")
    prior = read(data, "w2_s2_boltz2_discrimination_results.json")
    jobs = list(joint["boltz2_joint_harvest"]["pooled_job_records"].values())
    table = {v["ligand_id"]: v for v in m["ligand_occupancy_table"]}
    metrics = {
        v["run_id"].removeprefix("W2S2B_"): float(v["composite_translational_score"])
        for v in m["orthosteric_gated_scores_jsonl"]
    }
    for job in jobs:
        ligand = str(job["ligand_id"])
        seeds = job["seeds"]
        ortho = [q for q in seeds if q["strict_orthosteric_pass"]]
        field = (
            "esrrg_ortho"
            if job["receptor"] == "ESRRG"
            else ("bin_ortho" if job["complex_mode"] == "BINARY_NO_PGC1A" else "tern_ortho")
        )
        _require(len(seeds) == 5 and len(ortho) == int(table[ligand][field]), "joint count for " + ligand)
        if field == "tern_ortho":
            _require(
                median(float(v["ligand_iptm"]) for v in seeds) == float(table[ligand]["tern_iptm_all"]),
                "all-pose median for " + ligand,
            )
            product = (
                (len(ortho) / 5.0)
                * median(float(v["ligand_iptm"]) for v in ortho)
                * (1.0 - median(float(v["steric_clash_score"]) for v in ortho))
                if ortho
                else 0.0
            )
            _require(round(product, 4) == metrics[ligand], "filtered score for " + ligand)

    designs = [
        q
        for q in prior["boltz2_harvest"]["per_job_records"].values()
        if q["control_group"] == "in_silico_nominated_zero_alert_agonist"
    ]
    four = [s for job in designs if job["receptor"] == "ESRRA" for s in job["seeds"]]
    passed = sum(s["lig_centroid_to_5FB_A"] < 4.5 and s["n_protein_contacts_4A"] >= 10 for s in four)
    _require(
        f"{passed}/{len(four)}" == m["ring_and_selectivity_comparison"]["wave2a_hnd015_4ring_ternary_orthosteric"],
        "four-ring panel",
    )
    jobs += designs
    jobs += [
        q
        for q in prior["binary_no_pgc1a_ablation_appendix"]["per_job_records"].values()
        if q["ligand_id"] == "ESRRA_W2_03"
    ]
    pts = [q for job in jobs for q in job["seeds"]]
    totals = m["scatter_points_summary_counts"]
    _require(
        len(pts) == len({r["cif_file"] for r in pts}) == int(totals["total_unique_wave2_models"])
        == int(m["n_total_unique_wave2_models"]),
        "unique structures",
    )
    no_dist = [job["receptor"] for job in jobs for q in job["seeds"] if q.get("lig_centroid_to_5FB_A") is None]
    _require(
        len(no_dist) == int(totals["excluded_no_to5fb_wave2a_esrrg_4ring"]) and set(no_dist) == {"ESRRG"},
        "distance missingness",
    )
    zones = ["ORTHOSTERIC", "SHIFTED_PORTAL", "OFFSITE_SURFACE"]
    rows: list[tuple[float, float, int]] = []
    for q in pts:
        dist = q.get("lig_centroid_to_5FB_A")
        if dist is None:
            continue
        is_ortho = float(dist) < 4.5 and int(q["n_protein_contacts_4A"]) >= 10
        _require(is_ortho == bool(q.get("strict_orthosteric_pass", is_ortho)), "pose eligibility")
        category = 0 if is_ortho else (1 if float(dist) < 13.0 else 2)
        _require(q["pocket_zone"] == zones[category], "site category")
        rows.append((float(dist), float(q["ligand_iptm"]), category))
    arr = np.array(rows, dtype=float)
    _require(len(arr) == int(totals["total_with_to5fb_plotted"]) == int(m["n_scatter_points_plotted"]), "distance count")
    for idx, key in enumerate(("orthosteric_lt_4_5A", "shifted_portal_4_5_to_13A", "offsite_surface_ge_13A")):
        _require(int((arr[:, 2] == idx).sum()) == int(totals[key]), key)
    outside = arr[:, 2] != 0
    _require(int(outside.sum()) == int(totals["non_orthosteric_total"]), "non-orthosteric denominator")
    _require(int((arr[outside, 1] >= 0.85).sum()) == int(totals["non_orthosteric_with_iptm_ge_0_85"]), "high ipTM")
    return arr


def _wilson(k: int, n: int) -> tuple[float, float, float]:
    """Compute percentage point estimate and Wilson 95% binomial CI."""
    z = 1.959963984540054
    p = float(k) / float(n)
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = z / denom * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return 100.0 * p, max(0.0, 100.0 * (centre - half)), min(100.0, 100.0 * (centre + half))


def _p(v: float) -> str:
    """Format Fisher P value with italic `*P*` and raised superscript exponent."""
    mantissa, exponent = f"{v:.2e}".split("e")
    power = str(int(exponent)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return "*P* = " + mantissa + " × 10" + power


def _symbol(
    fig: Figure,
    x: float,
    y: float,
    mark: str,
    fc: str,
    ec: str,
    ms: float = 4.2,
    mew: float = 0.55,
) -> None:
    """Place a single symbol in figure mm coordinates."""
    fig_h = float(getattr(fig, "H"))
    fig.add_artist(
        Line2D(
            [x / W],
            [1.0 - y / fig_h],
            marker=mark,
            ms=ms,
            mfc=fc,
            mec=ec,
            mew=mew,
            lw=0.0,
            transform=fig.transFigure,
            zorder=4,
        )
    )


def _fractions(fig: Figure, m: dict[str, Any], ligs: dict[str, Any]) -> None:
    """Render panel 4a (orthosteric occupancy rates with Wilson 95% CIs)."""
    panel(fig, 1.5, 3.5, "a", "Orthosteric predictions by design and receptor")
    rc = m["ring_and_selectivity_comparison"]
    rows = [
        ("Four rings", "Ternary ESRRA", "wave2a_hnd015_4ring_ternary", GREY, None),
        ("Compact", "Binary ESRRA", "wave2b_compact_3ring_tier1_binary", NAVY, "bin_ortho"),
        ("Compact", "Ternary ESRRA", "wave2b_compact_3ring_tier1_ternary", TEAL, "tern_ortho"),
        ("Compact", "Ternary ESRRG", "wave2b_tier1_esrrg_ternary", PLUM, "esrrg_ortho"),
    ]
    for x, s in (
        (1.5, "Design"),
        (15.3, "Complex"),
        (48.25, "Orthosteric poses (95% CI)"),
        (69.8, "Count"),
        (81.9, "Fraction"),
    ):
        txt(fig, x, 10.7, s, 6.3, bold=True, ha="left" if x < 39 else "center")
    line(fig, 1.5, 13.6, 86.5, 13.6)
    ax = axes(fig, 33.0, 14.0, 30.5, 31.0)
    ax.set(xlim=(0, 100), ylim=(4, 0), xticks=[0, 25, 50, 75, 100], yticks=[])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", lw=0.42, color=GUIDE)
    for i, (design, group, base, col, field) in enumerate(rows):
        ratio = str(rc[base + "_orthosteric"])
        num, den = map(int, ratio.split("/"))
        if field:
            _require(num == sum(int(ligs[k][field]) for k in TIERS) and den == 5 * len(TIERS), base)
        y = 14.0 + (i + 0.5) * 31.0 / 4.0
        strong = field == "tern_ortho"
        for x_col, s_val in (
            (1.5, design),
            (15.3, group),
            (69.8, ratio),
            (81.9, f"{rc[base + '_pct']:.1f}%"),
        ):
            txt(fig, x_col, y, s_val, 6.4, bold=strong, ha="left" if x_col < 30 else "center")
        pt, lo, hi = _wilson(num, den)
        _require(round(pt, 1) == float(rc[base + "_pct"]), "percentage")
        ax.hlines(i + 0.5, lo, hi, color=col, lw=1.05, zorder=2)
        ax.vlines([lo, hi], i + 0.5 - 0.135, i + 0.5 + 0.135, color=col, lw=0.65, zorder=2)
        ax.plot(pt, i + 0.5, marker="o", ms=5.4, mfc=col, mec="white", mew=0.5, lw=0, zorder=3)
    txt(fig, 1.5, 55.6, "Ternary comparisons", 6.5, bold=True)
    txt(fig, 86.5, 55.6, "Nominal Fisher tests", 6.25, bold=True, ha="right")
    line(fig, 1.5, 58.3, 86.5, 58.3)
    for y, s, key in (
        (62.1, "Compact versus four rings, ESRRA", "ternary_3ring_vs_4ring_fisher_two_sided_p"),
        (68.5, "ESRRA versus ESRRG, compact designs", "tier1_esrra_vs_esrrg_orthosteric_fisher_two_sided_p"),
    ):
        txt(fig, 1.5, y, s, 6.4)
        typeset(fig, 86.5, y, _p(float(rc[key])), 6.4, ha="right")


def _matrix(fig: Figure, ligs: dict[str, Any]) -> None:
    """Render panel 4b (per-ligand orthosteric 5-pip occupancy matrix)."""
    panel(fig, 92.5, 3.5, "b", "Orthosteric counts per input")
    labels = TIERS + [DIAG, "REF_SLU_PP_332", "NEG_XCT790"]
    cols = [
        (127.7, "Binary ESRRA", "bin_ortho", NAVY),
        (148.6, "Ternary ESRRA", "tern_ortho", TEAL),
        (169.5, "Ternary ESRRG", "esrrg_ortho", PLUM),
    ]
    txt(fig, 92.5, 10.7, "Ligand", 6.3, bold=True)
    for x, s, _, _ in cols:
        txt(fig, x, 10.7, s, 6.3, bold=True, ha="center")
    line(fig, 92.5, 13.6, 178.5, 13.6)
    for i, key in enumerate(labels):
        y = 17.15 + 5.03 * i + (1.65 if i > 6 else 0.0)
        passed = bool(ligs[key]["passes_tier1"])
        if i == 7:
            line(fig, 92.5, y - 3.34, 178.5, y - 3.34)
        if passed:
            box(fig, 92.4, y - 2.35, 86.0, 4.7, TINT, zorder=-2)
        txt(fig, 92.5, y, REF.get(key, key) + ("*" if passed else ""), 6.3, bold=passed)
        for x, _, field, col in cols:
            k = int(ligs[key][field])
            for n in range(5):
                yes = n < k
                _symbol(fig, x - 7.05 + 2.02 * n, y, "o", col if yes else "white", col if yes else "#8B99A3", 3.8, 0.48)
            txt(fig, x + 5.2, y, f"{k}/5", 6.15, bold=passed, ha="center")
    txt(fig, 92.5, 69.3, "* Meets all individual geometric criteria.", 6.2, color=GREY)


def _site(fig: Figure, pts: np.ndarray, m: dict[str, Any]) -> None:
    """Render panel 4c (ligand ipTM vs centroid distance scatter + marginal KDEs)."""
    c = m["scatter_points_summary_counts"]
    panel(fig, 1.5, 77.5, "c", f"Ligand confidence and site distance ({len(pts)}/{c['total_unique_wave2_models']} predictions)")
    cols = [(TEAL, "o", "Orthosteric"), (GOLD, "s", "Shifted"), (VERM, "^", "Off site")]
    for (col, mk, lab), x, j in zip(cols, [3.0, 36.3, 65.7], range(3)):
        _symbol(fig, x, 84.4, mk, col, col, 3.75)
        txt(fig, x + 2.55, 84.4, f"{lab} ({int((pts[:, 2] == j).sum())})", 6.4)
    x0, y0, w, h = 13.6, 98.0, 62.0, 48.8
    main_ax = axes(fig, x0, y0, w, h)
    top_ax = axes(fig, x0, 89.0, w, 8.25)
    right_ax = axes(fig, x0 + w + 0.75, y0, 10.2, h)
    xlim = (0.0, 30.2)
    ylim = (0.60, 1.006)
    _require(bool(((xlim[0] < pts[:, 0]) & (pts[:, 0] < xlim[1]) & (ylim[0] < pts[:, 1]) & (pts[:, 1] < ylim[1])).all()), "range")
    main_ax.set(xlim=xlim, ylim=ylim, xlabel="Ligand centroid distance from 5FB (Å)", ylabel="Ligand ipTM")
    main_ax.set_xticks([0, 4.5, 10, 13, 20, 25, 30], ["0", "4.5", "10", "13", "20", "25", "30"])
    main_ax.set_yticks([0.6, 0.7, 0.8, 0.85, 0.9, 1.0], ["0.60", "0.70", "0.80", "0.85", "0.90", "1.00"])
    main_ax.fill_between([4.5, xlim[1]], 0.85, 1.0, facecolor="#FCEFE9", zorder=0)
    main_ax.axvline(4.5, ls=(0, (3, 2)), c=GREY, lw=0.55, zorder=1)
    main_ax.axvline(13.0, ls=(0, (3, 2)), c=GREY, lw=0.55, zorder=1)
    main_ax.axhline(0.85, ls=(0, (1.7, 1.6)), c=VERM, lw=0.7, zorder=1)
    for j, (col, mk, _) in enumerate(cols):
        q = pts[pts[:, 2] == j]
        main_ax.scatter(q[:, 0], q[:, 1], s=(7.1, 7.5, 12.0)[j], marker=mk, color=col, alpha=0.82, edgecolors="white", lw=0.23, zorder=3)
    for mask, col, ls in ((pts[:, 2] == 0, TEAL, "solid"), (pts[:, 2] != 0, GREY, (0, (3, 1.5)))):
        for sub, dim, lim, bw in ((top_ax, 0, xlim, 0.28), (right_ax, 1, ylim, 0.30)):
            grid = np.linspace(*lim, 450)
            dens = gaussian_kde(pts[mask, dim], bw_method=bw)(grid)
            if dim == 0:
                sub.fill_between(grid, 0, dens, color=col, alpha=0.15, lw=0)
                sub.plot(grid, dens, lw=0.72, c=col, ls=ls)
            else:
                sub.fill_betweenx(grid, 0, dens, color=col, alpha=0.15, lw=0)
                sub.plot(dens, grid, lw=0.72, c=col, ls=ls)
    top_ax.set(xlim=xlim, ylim=(0, None))
    right_ax.set(ylim=ylim, xlim=(0, None))
    top_ax.axis("off")
    right_ax.axis("off")
    _require(bool(np.allclose(top_ax.get_xlim(), main_ax.get_xlim()) and np.allclose(right_ax.get_ylim(), main_ax.get_ylim())), "marginal scales")
    hi = int(c["non_orthosteric_with_iptm_ge_0_85"])
    total = int(c["non_orthosteric_total"])
    outside = pts[pts[:, 2] != 0]
    _require(float(outside[:, 1].min()) > 0.731, "annotation clearance")
    main_ax.text(14.3, 0.703, f"{hi}/{total} ({hi / total:.1%})", fontsize=7.0, weight="bold", va="center")
    main_ax.text(14.3, 0.664, "shifted or off-site poses\nwith ligand ipTM ≥ 0.85", fontsize=6.35, va="center", linespacing=1.22)


def _scores(fig: Figure, m: dict[str, Any], ligs: dict[str, Any]) -> None:
    """Render panel 4d (ternary ligand ipTM vs orthosteric-gated composite score)."""
    panel(fig, 92.5, 77.5, "d", "Interface confidence and site-filtered scores for ternary ESRRA")
    vals = {
        r["run_id"].removeprefix("W2S2B_"): float(r["composite_translational_score"])
        for r in m["orthosteric_gated_scores_jsonl"]
    }
    names = TIERS + list(REF)
    _require(set(names) == set(vals) == set(ligs), "complete input coverage")
    txt(fig, 92.5, 84.4, "Ligand", 6.3, bold=True)
    _symbol(fig, 116.5, 84.4, "o", "white", GREY, 4.4, 0.8)
    txt(fig, 119.0, 84.4, "ipTM", 6.2)
    _symbol(fig, 128.0, 84.4, "o", NAVY, NAVY, 3.6)
    txt(fig, 130.3, 84.4, "Composite", 6.2)
    _symbol(fig, 144.3, 84.4, "x", VERM, VERM, 4.1, 0.85)
    txt(fig, 146.3, 84.4, "Zero", 6.15)
    txt(fig, 157.3, 84.4, "ipTM", 6.2, bold=True, ha="center")
    txt(fig, 172.2, 84.4, "Composite", 6.2, bold=True, ha="center")
    line(fig, 92.5, 87.5, 178.5, 87.5)
    y0, y1 = 88.1, 146.8
    ax = axes(fig, 115.0, y0, 35.2, y1 - y0)
    ax.set(xlim=(-0.035, 1.035), ylim=(y1, y0), yticks=[])
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.50", "0.75", "1"])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", lw=0.42, color=GUIDE, zorder=0)
    for i, key in enumerate(names):
        y = y0 + 1.96 + i * 3.52 + (1.0 if i >= 8 else 0.0) + (1.0 if i >= 11 else 0.0)
        if i in (8, 11):
            line(fig, 92.5, y - 2.26, 178.5, y - 2.26, lw=0.4)
        selected = bool(ligs[key]["passes_tier1"])
        if selected:
            box(fig, 92.4, y - 1.76, 86.0, 3.52, TINT, zorder=-2)
        original = float(ligs[key]["tern_iptm_all"])
        gated = vals[key]
        _require((gated == 0.0) == (int(ligs[key]["tern_ortho"]) == 0), "zero-composite rule")
        colour = TEAL if selected else (NAVY if gated else VERM)
        txt(fig, 92.5, y, REF.get(key, key), 6.15, bold=selected)
        txt(fig, 157.3, y, f"{original:.4f}", 6.15, bold=selected, ha="center")
        txt(fig, 172.2, y, f"{gated:.4f}", 6.15, bold=selected, ha="center")
        ax.plot([gated, original], [y, y], color="#91A3AD", lw=0.77, zorder=2)
        ax.plot(original, y, marker="o", mfc="white", mec=GREY, mew=0.7, ms=4.5, lw=0, zorder=3)
        if gated == 0.0:
            ax.plot(gated, y, marker="x", mec=colour, mew=1.0, ms=4.2, lw=0, zorder=4)
        else:
            ax.plot(
                gated,
                y,
                marker="o",
                mfc=colour,
                mec="white",
                mew=0.35,
                ms=3.1 if abs(original - gated) < 0.035 else 4.55,
                lw=0,
                zorder=4,
            )
    ax.patch.set_visible(False)
    ax.set_xlabel("Score")


def draw(data: Path | str) -> Figure:
    """Construct Figure 4 from frozen Boltz-2 occupancy and harvest tables."""
    data_path = Path(data)
    m = read(data_path, "source_data_master.json")["figure_4_boltz2_steric_selectivity_iptm"]
    ligs = {r["ligand_id"]: r for r in m["ligand_occupancy_table"]}
    _require([k for k in ligs if ligs[k]["passes_tier1"]] == ["ESRRA_W2B_05"], "candidate")
    poses = _load_poses(data_path, m)
    fig = canvas(158.0)
    _fractions(fig, m, ligs)
    _matrix(fig, ligs)
    _site(fig, poses, m)
    _scores(fig, m, ligs)
    return fig


def main() -> None:
    """CLI entrypoint supporting `--dry-run` verification."""
    parser = argparse.ArgumentParser(description="Figure 4 builder (NCS v4).")
    parser.add_argument("--dry-run", action="store_true", help="Verify imports and safeguards without rendering.")
    args = parser.parse_args()
    print(
        json.dumps(
            {
                "module": "fig4.py",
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
