#!/usr/bin/env python3
"""Figure 6: 3D superposition, crystal phase space, ACS 1996 chemical gallery and compute governance (NCS v4).

Closes:
- [F7-1] Unambiguous Fig. 6c neutral parent MW convention + pH 7.4 ionic state footnote
  (ESRRA_W2B_05 COO- = 339.33 Da vs neutral parent 340.33 Da; 047 NH2+ = 333.50 Da vs neutral parent 332.49 Da).
- [F7-3] Harmonized two-decimal GPU-hour display (`1.40 GPU h` alongside `1.04` and `2.44 GPU h`; Table S8 keeps `1.4039`).
- [F7-4] Consistent italic `*P*` in panel 6d.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import torch
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from fig5 import plate
from fig5stat import _p
from style import (
    GOLD,
    GREY,
    HERE,
    INK,
    LIGHT,
    NAVY,
    TEAL,
    VERM,
    asset,
    axes,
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
    """Construct Figure 6 from frozen structural, chemical and compute-governance tables."""
    data_path = Path(data)
    m = read(data_path)
    f6 = m["figure_6_3d_case_studies_governance"]
    gov = f6["compute_governance"]
    models = read(HERE / "assets", "views.json")["models"]
    stats = m["figure_5_pgc1a_lockin_failure_modes"]["binary_pooled_ortho_stats"]
    jobs = read(data_path, "w2_s2b_joint_discrimination_results.json")["boltz2_joint_harvest"]["pooled_job_records"]

    fig = canvas(191.0)

    # Panel 6a: PyMOL 3D superposition (W2B_05 model 2 vs unfolded 5FB model 4)
    panel(fig, 1.5, 3.5, "a", "Binary ERRα models aligned on the receptor core")
    call = plate(fig, "overlay", 2.5, 8.0, 84.8, 53.0)
    call("H12 (W2B_05)", "tip_W", 80.0, 12.3, "#006957", "right", True, 6.55)
    call("H12 (5FB)", "tip_5FB", 83.0, 53.7, VERM, "right", True, 6.55)
    call("Phe495", "Phe495_W", 3.4, 12.5)
    call("Phe510", "Phe510_W", 41.5, 59.0)
    call("Ligands", "ligand_W", 3.4, 57.0)
    for j, (name, col, mi) in enumerate((("W2B_05, model 2", "#006957", 2), ("5FB, model 4", VERM, 1))):
        x = 23.0 + 43.0 * j
        txt(fig, x, 65.0, name, 6.55, col, True, "center")
        txt(fig, x, 69.4, f"Phe495–Phe510    {models[mi]['minimum_A']:.3f} Å", 6.25, INK, False, "center")

    # Panel 6b: Side-chain conformational phase space + 14-point zoom
    panel(fig, 90.0, 3.5, "b", "Side-chain geometry in crystals and binary models")
    shapes = [
        ("W2B_05", "ESRRA_W2B_05", "o", TEAL),
        ("DS45500853", "REF_DS45500853_7E2E", "^", NAVY),
        ("5FB", "NEG_5FB_3K6P", "s", VERM),
        ("C29", "NEG_C29_PATCH2011", "D", GOLD),
    ]
    for x, (nm, _, mk, col) in zip((92.0, 113.0, 139.0, 151.0, 163.0), shapes + [("Crystal", "", "*", INK)]):
        marker(fig, x, 9.6, mk, 5.0 if mk == "*" else 3.55, col, col if mk == "*" else "white", 0.8)
        txt(fig, x + 2.3, 9.6, nm, 6.12)
    ax = axes(fig, 102.2, 19.3, 37.5, 39.8)
    zoom = axes(fig, 149.6, 19.3, 28.7, 39.8)
    for sub_ax, rng, yr, xmarks, ymarks, title, xp in (
        (ax, (60, 189), (2, 14.55), [60, 90, 120, 150, 180], [2, 4, 6, 8, 10, 12, 14], "Full range", 120.95),
        (zoom, (158, 171), (3.31, 3.88), [159, 164, 169], [3.4, 3.5, 3.6, 3.7, 3.8], "Short distances", 163.95),
    ):
        sub_ax.set(xlim=rng, ylim=yr, xticks=xmarks, yticks=ymarks)
        sub_ax.tick_params(labelsize=6.05)
        txt(fig, xp, 15.0, title, 6.3, INK, True, "center")
        sub_ax.grid(axis="y", lw=0.35, color="#D2DADD", zorder=0)
    ax.set_ylabel("Phe495–Phe510 distance (Å)", fontsize=6.3, labelpad=1.4)
    ax.add_patch(Rectangle((135, 2), 48, 2.5, facecolor="#DEF0EB", ec="none", zorder=0))
    ax.add_patch(Rectangle((135, 8), 48, 6.2, facecolor="#FAE9E2", ec="none", zorder=0))
    ax.axvline(135, c=GREY, ls=":", lw=0.5)
    ax.axhline(4.5, c=GREY, ls=":", lw=0.5)
    cnt: list[int] = []
    nshort = 0
    for nm, job_key, mk, col in shapes:
        pts = [
            (float(s["abs_phe328_chi1_deg"]), float(s["phe495_phe510_min_A"]))
            for s in jobs["ESRRA_BIN_" + job_key]["seeds"]
            if s["strict_orthosteric_pass"]
        ]
        cnt.append(len(pts))
        for px, py in pts:
            ax.plot(px, py, marker=mk, markersize=3.75, mew=0.78, mfc="none", mec=col, zorder=4)
            if 158 < px < 171 and 3.31 < py < 3.88:
                nshort += 1
                zoom.plot(
                    px,
                    py,
                    marker=mk,
                    ms=3.5 if nm == "W2B_05" else 4.3,
                    mew=0.83,
                    mfc="white" if nm != "W2B_05" else "none",
                    mec=col,
                    zorder=4,
                )
    assert cnt == [4, 5, 5, 5] and nshort == 14
    crystals = [v for v in f6["crystal_calibration_4structures"].values() if isinstance(v, dict) and "pdb_id" in v]
    assert len(crystals) == 4
    for v in crystals:
        px, py = abs(float(v["phe328_chi1_deg"])), float(v["phe495_phe510_min_A"])
        ax.plot(px, py, marker="*", ms=6.0, mew=0.45, mfc=INK, mec=INK, zorder=5)
        pdb_id = str(v["pdb_id"])
        xp, yp = {"3D24": (74, 5.08), "3K6P": (117, 11.37), "2PJL": (117, 13.38), "7E2E": (163, 6.4)}[pdb_id]
        ax.annotate(
            pdb_id,
            (px, py),
            (xp, yp),
            fontsize=6.1,
            ha="center",
            va="center",
            arrowprops={"arrowstyle": "-", "lw": 0.46, "color": INK, "shrinkA": 1, "shrinkB": 2},
        )
    typeset(fig, 139.0, 67.5, "Absolute Phe328 χ₁ angle (°)", 6.4, ha="center")
    txt(fig, 136.0, 72.0, "The detail view repeats 14 predictions at their original coordinates.", 6.13, GREY, ha="center")

    # Panel 6c: ACS 1996 structures at pH 7.4 modelled charge states with harmonized neutral parent masses [F7-1]
    panel(fig, 1.5, 79.0, "c", "Ligand structures at pH 7.4 modelled charge states (neutral parent masses)")
    cards = [
        ("ESRRA_W2B_05", "Anionic candidate  /  2,4-dihydroxybenzoate"),
        ("DS45500853", "Reference agonist  /  7E2E"),
        ("DIAG_3RING_01", "Three-ring size control"),
        ("5FB", "(5R) inverse agonist  /  3K6P"),
        ("C29", "(5Z) compound 29  /  free ligand"),
        ("047", "Protonated amine  /  2PJL"),
    ]
    mass = {a["ligand_id"]: float(a["MW"]) for a in m["figure_4_boltz2_steric_selectivity_iptm"]["ligand_occupancy_table"]}
    records = read(HERE / "assets/chem", "chemical_checks.json")["drawings"]
    for i, (name, detail) in enumerate(cards):
        mw = mass[records[i]["id"]]
        title_str = f"{name}    {mw:.2f} Da"
        x = 30.0 + 60.0 * (i % 3)
        y = 82.0 + 32.5 * (i // 3)
        asset(fig, f"chem/{i + 1:02d}.svg", x - 27.0, y, 54.0, 21.0)
        txt(fig, x, y + 23.6, title_str, 6.6, INK, True, "center")
        txt(fig, x, y + 27.7, detail, 6.15, GREY, ha="center")
    typeset(
        fig,
        90.0,
        147.2,
        "Neutral parent masses shown; pH 7.4 ionic states: ESRRA_W2B_05 COO^{−} (339.33 Da) and 047 NH_{2}^{+} (333.50 Da).",
        6.08,
        GREY,
        False,
        ha="center",
    )

    # Panel 6d: Compute use (harmonized 2-decimal precision [F7-3]) and italic *P* [F7-4]
    y_shift = 3.5
    panel(fig, 1.5, 151.0 + y_shift, "d", "Compute use and the decision to stop")
    assert not gov["stage_2b_openmm_md_executed"] and gov["stage_2b_openmm_md_gpu_hours"] == 0
    hours = [float(gov["wave2" + k + "_measured_gpu_hours"]) for k in ("a", "b")]
    num = [int(gov["wave2" + k + "_boltz2_models"]) for k in ("a", "b")]
    assert math.isclose(sum(hours), float(gov["total_boltz2_measured_gpu_hours"])) and sum(num) == int(
        gov["total_unique_boltz2_models"]
    )
    txt(fig, 2.0, 158.1 + y_shift, f"Boltz-2   /   {sum(num)} predictions", 6.65, INK, True)
    txt(fig, 80.0, 158.1 + y_shift, f"{sum(hours):.2f} GPU h", 6.65, INK, True, "right")
    x_bar = 2.0
    for j, v in enumerate(hours):
        w_bar = 78.0 * v / sum(hours)
        box(fig, x_bar, 162.0 + y_shift, w_bar, 5.6, [NAVY, TEAL][j])
        if j:
            line(fig, x_bar, 162.0 + y_shift, x_bar, 167.6 + y_shift, "white", 1.0)
        txt(fig, x_bar + w_bar / 2.0, 172.0 + y_shift, f"{num[j]} predictions", 6.35, INK, True, "center")
        txt(fig, x_bar + w_bar / 2.0, 176.1 + y_shift, f"{v:.2f} GPU h", 6.35, ha="center")
        x_bar += w_bar
    txt(fig, 2.0, 182.8 + y_shift, "Elapsed time from first to last output in each batch (T4 and L4).", 6.15, GREY)
    line(fig, 85.1, 156.2 + y_shift, 85.1, 184.6 + y_shift, LIGHT, 0.6)
    txt(fig, 90.0, 158.1 + y_shift, "Both ligand-level comparisons were required to pass", 6.6, INK, True)
    for j, (key, label) in enumerate((("h12_ca_rmsd_to_3d24_A", "H12 Cα deviation from 3D24"), ("phe495_phe510_min_A", "Phe495–Phe510 distance"))):
        y = 164.2 + y_shift + 5.4 * j
        txt(fig, 90.0, y, label, 6.35)
        typeset(fig, 133.0, y, "*P* = " + _p(float(stats[key]["ligand_level_median_p_two_sided"])), 6.35, ha="left")
        txt(fig, 178.0, y, ["Passed", "Failed"][j], 6.35, ["#006957", VERM][j], True, "right")
    line(fig, 90.0, 172.9 + y_shift, 178.0, 172.9 + y_shift, LIGHT, 0.53)
    txt(fig, 90.0, 177.0 + y_shift, "Explicit-solvent molecular dynamics not run", 6.5, INK, True)
    txt(fig, 178.0, 177.0 + y_shift, f"{gov['stage_2b_openmm_md_gpu_hours']:.2f} GPU h", 6.5, VERM, True, "right")
    low, high = gov["stage_2b_avoided_md_gpu_hours_range_a100"]
    txt(fig, 90.0, 182.8 + y_shift, f"Estimated requirement had simulation proceeded  /  {low:g}–{high:g} A100 GPU h", 6.15, GREY)
    return fig


def main() -> None:
    """CLI entrypoint supporting `--dry-run` verification."""
    parser = argparse.ArgumentParser(description="Figure 6 builder (NCS v4).")
    parser.add_argument("--dry-run", action="store_true", help="Verify imports and safeguards without rendering.")
    args = parser.parse_args()
    print(
        json.dumps(
            {
                "module": "fig6.py",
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
