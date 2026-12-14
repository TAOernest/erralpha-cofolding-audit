#!/usr/bin/env python3
"""Figure 5: Paired PGC-1alpha 3D views and helix 12 conformational audit panels (NCS v4).

Wraps `fig5stat.py` and the audited PyMOL plates (`tern.png`, `bin.png`) with
full AGENTS.md local safeguards.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Callable

import torch
from matplotlib.figure import Figure

import fig5stat as stat
from style import (
    GREY,
    HERE,
    INK,
    LIGHT,
    NAVY,
    VERM,
    asset,
    canvas,
    line,
    panel,
    read,
    txt,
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


def plate(
    fig: Figure,
    key: str,
    x: float,
    y: float,
    w: float,
    h: float,
) -> Callable[..., None]:
    """Attach a 600 DPI PyMOL plate and return a leader-callout helper bound to projected atom anchors."""
    info = read(HERE / "assets", "views.json")
    asset(fig, key + ".png", x, y, w, h)

    def call(
        label: str,
        anchor: str,
        label_x: float,
        label_y: float,
        color: str = INK,
        align: str = "left",
        bold: bool = False,
        sz: float = 6.15,
    ) -> None:
        u, v = info["views"][key]["anchors"][anchor]
        ax_x, ax_y = x + w * float(u), y + h * float(v)
        for c_line, lw in (("white", 1.15), ("#344550", 0.49)):
            line(fig, label_x, label_y, ax_x, ax_y, c_line, lw, zorder=3)
        txt(
            fig,
            label_x,
            label_y,
            label,
            sz,
            color,
            bold,
            ha=align,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.72, "alpha": 0.96},
            zorder=4,
        )

    return call


def draw(data: Path | str) -> Figure:
    """Construct complete Figure 5 combining PyMOL 3D plates (5a) and statistical panels (5b–e)."""
    fig = canvas(stat.H)
    stat.panels(fig, data)
    info = read(HERE / "assets", "views.json")
    assert [v["minimum_A"] for v in info["models"]] == [3.839, 11.528, 3.694]
    panel(fig, 1.5, 3.5, "a", "Helix 12 in paired views of the 5FB inverse-agonist control")
    for j, (key, head) in enumerate((("tern", "With PGC-1α, ternary model 0"), ("bin", "Without PGC-1α, binary model 4"))):
        x = 1.6 + 51.6 * j
        txt(fig, x + 24.94, 9.6, head, 6.55, INK, True, ha="center")
        call = plate(fig, key, x, 12.0, 49.88, 43.0)
        call("Phe495", "Phe495", x + 1.0, 25.9)
        call("5FB", "ligand", x + 2.6, 46.3)
        if not j:
            call("H12", "H12top", x + 14.5, 15.6, "#006957", "right", True, 6.4)
            call("PGC-1α", "peptide", x + 48.5, 40.3, NAVY, "right", True)
            call("Phe510", "Phe510", x + 44.6, 48.5, INK, "right")
        else:
            call("H12", "H12top", x + 47.5, 21.0, VERM, "right", True, 6.4)
            call("Phe510", "Phe510", x + 25.0, 16.8, INK, "right")
        txt(fig, x + 24.94, 59.8, f"Phe495–Phe510    {info['models'][j]['minimum_A']:.3f} Å", 6.6, INK, True, ha="center")
    line(fig, 52.36, 12.5, 52.36, 55.2, LIGHT, 0.52)
    txt(fig, 52.36, 65.4, "Dashed segments join the nearest heavy atoms in each predicted structure.", 6.3, GREY, ha="center")
    return fig


def main() -> None:
    """CLI entrypoint supporting `--dry-run` verification."""
    parser = argparse.ArgumentParser(description="Figure 5 builder (NCS v4).")
    parser.add_argument("--dry-run", action="store_true", help="Verify imports and safeguards without rendering.")
    args = parser.parse_args()
    print(
        json.dumps(
            {
                "module": "fig5.py",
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
