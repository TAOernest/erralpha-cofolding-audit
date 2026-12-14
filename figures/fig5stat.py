#!/usr/bin/env python3
"""Figure 5b–e statistical panels (NCS v4).

Applies [F7-4] italic `*P*` harmonization and full AGENTS.md local safeguards.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from matplotlib.figure import Figure

from style import (
    GREY,
    INK,
    LIGHT,
    NAVY,
    TEAL,
    VERM,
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

H: float = 195.0
BACK: str = "h12_ca_rmsd_to_3d24_A"
SIDE: str = "phe495_phe510_min_A"
REF: str = "REF_DS45500853_7E2E"
NEG: str = "NEG_C29_PATCH2011"
CAT: tuple[str, str] = ("NEG_2PJL_047", "NEG_PATCH2017_39")
NAMES: dict[str, str] = {
    "REF_SLU_PP_332": "SLU-PP-332",
    "REF_SLU_PP_915": "SLU-PP-915",
    REF: "DS45500853",
    "NEG_5FB_3K6P": "5FB",
    "NEG_XCT790": "XCT790",
    NEG: "C29",
    CAT[0]: "047",
    CAT[1]: "Patch2017_39",
}


def _short(k: str) -> str:
    """Short display label for a ligand identifier."""
    return NAMES.get(k, k.replace("ESRRA_", ""))


def _p(p: float) -> str:
    """Format P value using scientific notation with superscript exponent when <0.01."""
    if p >= 0.01:
        return f"{p:.4f}"
    a, e = f"{p:.2e}".split("e")
    return a + " × 10" + str(int(e)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))


def _seeds(recs: dict[str, Any], mode: str, lid: str) -> list[dict[str, Any]]:
    """Return the five diffusion seeds for an ERRalpha job."""
    row = recs["ESRRA_" + mode + "_" + lid]
    assert row["ligand_id"] == lid and len(row["seeds"]) == 5
    return list(row["seeds"])


def _centre(
    fig: Figure,
    x: float,
    y: float,
    s: str,
    size: float = 6.2,
    color: str = INK,
    bold: bool = False,
) -> None:
    """Place centred text in figure mm coordinates."""
    txt(fig, x, y, s, size, color, bold, ha="center")


def _matrix(fig: Figure, rec: dict[str, Any], f5: dict[str, Any]) -> None:
    """Render panel 5b (9x5 binary state matrix)."""
    panel(fig, 106.0, 3.5, "b", "Binary ERRα predictions by model index")
    ids = list(f5["binary_seed_matrix_ligands"])
    assert len(ids) == 9
    x0 = 126.3
    pitch = 10.46
    top_y = 11.7
    rh = 5.0
    txt(fig, 106.3, 8.7, "Input", 6.35, INK, True)
    for j in range(5):
        _centre(fig, x0 + (j + 0.5) * pitch, 8.7, str(j), 6.35, INK, True)
    fills = {"C": "#DEF1EC", "D": "#F9DFD8", "S": "#F7ECD4", "O": "#EEE4EF"}
    for i, lid in enumerate(ids):
        y = top_y + (i + 0.5) * rh
        txt(fig, 106.3, y, _short(lid), 6.2)
        for j, q in enumerate(_seeds(rec, "BIN", lid)):
            if q["strict_orthosteric_pass"]:
                val = float(q[SIDE])
                key = "D" if val > 6.0 else "C"
            else:
                val = float(q["lig_centroid_to_5FB_A"])
                key = {"SHIFTED_PORTAL": "S", "OFFSITE_SURFACE": "O"}[q["pocket_zone"]]
            x = x0 + j * pitch
            box(fig, x + 0.1, y - rh / 2.0 + 0.13, pitch - 0.2, rh - 0.26, fills[key])
            _centre(fig, x + pitch / 2.0, y, f"{key} {val:.3f}", 6.05)
    for j in (3, 4):
        line(fig, 106.3, top_y + j * rh, x0 + 5 * pitch, top_y + j * rh, "#98ADB4", 0.38)
    for i, (key, label) in enumerate(
        (("C", "Phe495–Phe510 ≤6 Å"), ("D", "Phe495–Phe510 >6 Å"), ("S", "Shifted (Å)"), ("O", "Off site (Å)"))
    ):
        x = 106.4 + (i % 2) * 37.0
        y = 60.3 + (i // 2) * 4.45
        box(fig, x, y - 1.65, 4.2, 3.3, fills[key])
        _centre(fig, x + 2.1, y, key, 6.05, INK, True)
        txt(fig, x + 5.5, y, label, 6.1)


def _groups(
    f5: dict[str, Any],
    rec: dict[str, Any],
    key: str,
) -> list[tuple[dict[str, Any], dict[str, dict[str, list[float]]]]]:
    """Assemble and assert orthosteric ternary/binary groups for readout `key`."""
    groups: list[tuple[dict[str, Any], dict[str, dict[str, list[float]]]]] = []
    for mode, short in (("ternary", "TERN"), ("binary", "BIN")):
        st = f5[mode + "_pooled_ortho_stats"][key]
        assert st["orthosteric_only_filter"]
        pair: dict[str, dict[str, list[float]]] = {}
        for kind in ("agonist", "neg"):
            ids = list(st[kind + "_ligands_included"])
            assert len(ids) == int(st["n_" + kind + "_ligands"]) == (9 if kind == "agonist" else 4)
            vals = {k: [float(s[key]) for s in _seeds(rec, short, k) if s["strict_orthosteric_pass"]] for k in ids}
            assert sum(len(a) for a in vals.values()) == int(st["n_" + kind + "_seeds"])
            assert all(a and all(0.0 < v < 13.0 for v in a) for a in vals.values())
            centre = float(st["ligand_level_" + kind + "_median"])
            assert math.isclose(centre, float(np.median([np.median(a) for a in vals.values()])), abs_tol=0.000051)
            pair[kind] = vals
        groups.append((st, pair))
    assert list(groups[0][1]["agonist"]) == list(groups[1][1]["agonist"])
    assert set(groups[0][1]["neg"]) ^ set(groups[1][1]["neg"]) == set(CAT)
    return groups


def _readout(
    fig: Figure,
    x: float,
    letter: str,
    key: str,
    f5: dict[str, Any],
    rec: dict[str, Any],
) -> None:
    """Render panel 5c or 5d (paired ternary/binary ligand-median dot plots)."""
    panel(fig, x, 73.0, letter, "H12 Cα RMSD from 3D24 (Å)" if key == BACK else "Minimum Phe495–Phe510 distance (Å)")
    groups = _groups(f5, rec, key)
    lid9 = list(groups[0][1]["agonist"])
    ids = lid9 + ["NEG_5FB_3K6P", "NEG_XCT790", NEG, *CAT]
    assert len(ids) == 14 and all(z.startswith("REF_") for z in ids[:3])
    cut = 3.0 if key == BACK else 4.5
    top_y = 90.4
    rh = 3.88
    height = len(ids) * rh
    wid = 30.6
    fg = [NAVY] * 3 + [TEAL] * 6 + [VERM] * 5
    txt(fig, x + 4.3, 79.0, "Input group", 6.3, INK, True)
    txt(fig, x + 4.3, 83.1, "9 versus 4", 6.2)
    txt(fig, x + 4.3, 87.1, f"Cutoff {cut:.1f} Å", 6.1, GREY)
    for row, lid in enumerate(ids):
        cy = top_y + rh * (row + 0.5)
        txt(fig, x + 4.4, cy, _short(lid), 6.12)
    for a_i, b_i, k_lab in ((0, 3, "Ref."), (3, 9, "Design"), (9, 14, "Inverse")):
        txt(fig, x + 1.38, top_y + rh * (a_i + b_i) / 2.0, k_lab, 6.1, GREY, True, ha="center", rotation=90)
    for row in (0, 3, 9):
        line(fig, x, top_y + rh * row, x + 86.4, top_y + rh * row, LIGHT, 0.49)
    for j, (st, pair) in enumerate(groups):
        xo = x + 22.5 + j * 33.4
        _centre(fig, xo + wid * 0.5, 79.0, ["With PGC-1α", "Without PGC-1α"][j], 6.45, INK, True)
        typeset(fig, xo + wid * 0.5, 83.1, "Ligand *P* = " + _p(float(st["ligand_level_median_p_two_sided"])), 6.35, INK, True)
        typeset(fig, xo + wid * 0.5, 87.1, "Nominal *P* = " + _p(float(st["seed_level_p_two_sided"])), 6.05, GREY)
        ax = axes(fig, xo, top_y, wid, height)
        ax.set_xlim(0, 13)
        ax.set_ylim(height, 0)
        ax.patch.set_visible(False)
        ax.set_xticks([0, 4, 8, 12])
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="x", labelsize=6.05, pad=1.75)
        for i, lid in enumerate(ids):
            if lid in pair["agonist"] or lid in pair["neg"]:
                ax.plot([cut, cut], [i * rh, (i + 1) * rh], lw=0.6, color=GREY, dashes=(2.6, 1.6), zorder=1)
        for i in range(1, len(ids)):
            if i not in (3, 9):
                ax.axhline(i * rh, color="#DFE7EA", lw=0.3, zorder=0)
        for kind, a_i, b_i in (("agonist", 0, 9), ("neg", 9, 14)):
            active = [i for i in range(a_i, b_i) if ids[i] in pair[kind]]
            centre = float(st["ligand_level_" + kind + "_median"])
            for i in active:
                ax.vlines(centre, i * rh, (i + 1) * rh, color="#768994", lw=0.65, zorder=2)
            for i in range(a_i, b_i):
                lid = ids[i]
                y = (i + 0.5) * rh
                if i not in active:
                    assert lid in CAT
                    ax.text(6.5, y, "No qualifying pose", ha="center", va="center", fontsize=6.05, color=GREY)
                    continue
                v_list = pair[kind][lid]
                med = float(np.median(v_list))
                ax.hlines(y - 1.16, min(v_list), max(v_list), color=fg[i], lw=0.58, zorder=3)
                ax.scatter([med], [y - 1.16], s=5.95, marker="D", edgecolors="white", lw=0.29, facecolors=fg[i], zorder=4)
                lane: list[tuple[float, int]] = []
                for val_item in sorted(v_list):
                    options = [z for z in range(5) if all(k != z or abs(val_item - xv) * wid / 13.0 > 0.48 for xv, k in lane)]
                    lane.append((val_item, options[0]))
                max_slot = max(slot for _, slot in lane)
                for val_item, slot in lane:
                    sy = y + 0.745 + (slot - max_slot / 2.0) * 0.461
                    assert y - rh / 2.0 < sy - 0.22 and sy + 0.22 < y + rh / 2.0
                    ax.scatter(val_item, sy, s=1.26, facecolor=INK, edgecolor="white", marker="o", lw=0.14, zorder=5)


def _key(fig: Figure) -> None:
    """Draw shared symbol key for panels 5c and 5d."""
    y = 152.15

    def sym(x: float, m: str, c: str, s: float) -> None:
        line(fig, x, y, x, y, c, 0.0, marker=m, ms=s, markeredgewidth=0.0, markerfacecolor=c)

    sym(4.0, "o", INK, 1.5)
    txt(fig, 6.1, y, "Prediction", 6.2)
    line(fig, 23.2, y, 28.2, y, NAVY, 0.7)
    sym(25.7, "D", NAVY, 2.9)
    txt(fig, 29.8, y, "Ligand median and range", 6.2)
    line(fig, 62.0, y - 1.45, 62.0, y + 1.45, "#768994", 0.78)
    txt(fig, 64.6, y, "Group median", 6.2)
    line(fig, 86.0, y - 1.6, 86.0, y + 1.6, GREY, 0.6, ls="--")
    txt(fig, 88.55, y, "Screening cutoff", 6.2)
    typeset(fig, 178.6, y, "Nominal *P* values use correlated predictions", 6.15, GREY, False, ha="right")


def _overlap(fig: Figure, rec: dict[str, Any], f5: dict[str, Any], f4: dict[str, Any]) -> None:
    """Render panel 5e (five overlapping structural failure-mode counts)."""
    panel(fig, 1.5, 158.25, "e", "Overlapping sets of predictions")
    sc = f4["scatter_points_summary_counts"]
    inv = [k for k in f5["binary_seed_matrix_ligands"] if k.startswith("NEG_")]
    assert len(inv) == 5

    def count(modes: list[str], ids: list[str] | tuple[str, ...], fn: Callable[[dict[str, Any]], bool]) -> tuple[int, int]:
        items = [s for k in ids for mode in modes for s in _seeds(rec, mode, k)]
        return sum(1 for item in items if fn(item)), len(items)

    def is_short(s: dict[str, Any]) -> bool:
        return float(s[SIDE]) <= 4.5

    values = [
        ("Inverse controls with PGC-1α", "Phe495–Phe510 ≤4.5 Å", count(["TERN"], inv, is_short)),
        ("Free C29 without PGC-1α", "Phe495–Phe510 ≤4.5 Å", count(["BIN"], [NEG], is_short)),
        (
            "Cations 047 and Patch2017_39",
            "Outside the reference pocket",
            count(["BIN", "TERN"], CAT, lambda s: not bool(s["strict_orthosteric_pass"])),
        ),
        (
            "Non-orthosteric poses",
            "Ligand ipTM ≥0.85",
            (int(sc["non_orthosteric_with_iptm_ge_0_85"]), int(sc["non_orthosteric_total"])),
        ),
        ("7E2E agonist without PGC-1α", "Phe495–Phe510 >6 Å", count(["BIN"], [REF], lambda s: float(s[SIDE]) > 6.0)),
    ]
    assert [t[2] for t in values] == [(25, 25), (5, 5), (18, 20), (110, 125), (2, 5)]
    left, right = 84.6, 146.2
    y0 = 163.9
    txt(fig, 2.4, y0, "Model subset", 6.25, INK, True)
    txt(fig, 44.5, y0, "Observation", 6.25, INK, True)
    txt(fig, 162.0, y0, "Count", 6.25, INK, True, ha="right")
    txt(fig, 178.6, y0, "Fraction", 6.25, INK, True, ha="right")
    for tick in (0, 25, 50, 75, 100):
        pos = left + (right - left) * tick / 100.0
        _centre(fig, pos, y0, f"{tick}%", 6.1, GREY)
        line(fig, pos, y0 + 2.55, pos, 193.0, "#DFE7EA", 0.45)
    line(fig, 2.0, y0 + 2.55, 178.6, y0 + 2.55, LIGHT, 0.55)
    for i, (name, ob, (n_num, n_den)) in enumerate(values):
        y = 169.9 + i * 5.10
        txt(fig, 2.4, y, name, 6.45)
        txt(fig, 44.5, y, ob, 6.45)
        txt(fig, 162.0, y, f"{n_num}/{n_den}", 6.45, INK, False, ha="right")
        txt(fig, 178.6, y, "100%" if n_num == n_den else f"{100.0 * n_num / n_den:.1f}%", 6.45, INK, True, ha="right")
        stop = left + (right - left) * n_num / n_den
        line(fig, left, y, right, y, "#E5EAED", 1.15)
        line(fig, left, y, stop, y, NAVY, 1.2)
        line(fig, stop, y, stop, y, NAVY, 0.0, marker="o", ms=4.3, mec="white", mew=0.35)


def panels(fig: Figure, data: Path | str) -> None:
    """Populate panels 5b–e onto Figure 5 canvas."""
    data_path = Path(data)
    m = read(data_path, "source_data_master.json")
    rec = read(data_path, "w2_s2b_joint_discrimination_results.json")["boltz2_joint_harvest"]["pooled_job_records"]
    f5 = m["figure_5_pgc1a_lockin_failure_modes"]
    assert f5["stage_2b_md_executed"] is False
    _matrix(fig, rec, f5)
    _readout(fig, 1.5, "c", BACK, f5, rec)
    _readout(fig, 92.5, "d", SIDE, f5, rec)
    _key(fig)
    _overlap(fig, rec, f5, m["figure_4_boltz2_steric_selectivity_iptm"])


def draw(data: Path | str) -> Figure:
    """Construct standalone statistical panels 5b–e."""
    fig = canvas(H)
    panels(fig, data)
    return fig


def main() -> None:
    """CLI entrypoint supporting `--dry-run` verification."""
    parser = argparse.ArgumentParser(description="Figure 5b–e builder (NCS v4).")
    parser.add_argument("--dry-run", action="store_true", help="Verify imports and safeguards without rendering.")
    args = parser.parse_args()
    print(
        json.dumps(
            {
                "module": "fig5stat.py",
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
