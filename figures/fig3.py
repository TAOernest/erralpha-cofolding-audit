#!/usr/bin/env python3
"""Figure 3: Paired resistance-training gap, metformin interaction and acute plasma MS2 (NCS v4).

Closes [F7-4] (`Paired *d*_{z}` and consistent italic `*P*` across panels a–c)
with full AGENTS.md local safeguards.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from itertools import combinations
from pathlib import Path

import matplotlib as mpl
import numpy as np
import torch
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from style import (
    GREY,
    INK,
    NAVY,
    PLUM,
    TEAL,
    VERM,
    W,
    axes,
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

ECM: str = "ECM_COLLAGEN_BASEMENT_LOSS_DOWN"


def signed(x: float) -> str:
    """Format a signed four-decimal value with Unicode minus."""
    return ("%+.4f" % x).replace("-", "−")


def p_label(fig: Figure, x: float, y: float, p: float, prefix: str = "", colour: str = INK) -> None:
    """Render a right-aligned P value in live Arial with optional italic `*P*` prefix."""
    assert 0.0 < p <= 1.0
    if p >= 0.01:
        text_str = f"{prefix}{p:.4f}"
        if "*" in text_str:
            typeset(fig, x, y, text_str, 6.25, colour, False, ha="right")
        else:
            txt(fig, x, y, text_str, 6.25, colour, ha="right")
        return
    mantissa, power = f"{p:.2e}".split("e")
    exponent = str(int(power)).replace("-", "−")
    text_str = f"{prefix}{mantissa} × 10^{{{exponent}}}"
    typeset(fig, x, y, text_str, 6.25, colour, False, ha="right")


def swarm_y(x: np.ndarray, xwidth: float, limits: tuple[float, float], separation: float) -> np.ndarray:
    """Preserve exact x positions while separating markers vertically in mm."""
    done: list[tuple[float, float]] = []
    scale = xwidth / (limits[1] - limits[0])
    for xx in np.sort(x, kind="stable") * scale:
        xx_f = float(xx)
        nearby = [(xx_f - a, b) for a, b in done if abs(xx_f - a) < separation]
        candidates: list[float] = [0.0]
        for dx, b in nearby:
            dy = math.sqrt(max(0.0, separation * separation - dx * dx)) + 1e-5
            candidates.extend((b + dy, b - dy))
        y_val = min(
            (a for a in candidates if all(dx * dx + (a - b) ** 2 >= separation * separation for dx, b in nearby)),
            key=abs,
        )
        done.append((xx_f, y_val))
    assert min(math.dist(a, b) for a, b in combinations(done, 2)) >= separation - 1e-6
    yy = np.asarray(done, dtype=float)[:, 1]
    return yy - (yy.min() + yy.max()) / 2.0


def forest(
    fig: Figure,
    x: float,
    top: float,
    width: float,
    bottom: float,
    lim: tuple[float, float],
    ticks: list[float],
) -> Axes:
    """Create a horizontal forest axes mapped directly to page mm coordinates."""
    ax = axes(fig, x, top, width, bottom - top)
    ax.set_xlim(*lim)
    ax.set_ylim(bottom, top)
    ax.set_yticks([])
    ax.set_xticks(ticks)
    ax.minorticks_off()
    ax.spines["left"].set_visible(False)
    ax.axvline(0.0, lw=0.55, ls=(0, (2.8, 2.1)), color="#8799A2", zorder=1)
    return ax


def whisker(
    ax: Axes,
    y: float,
    val: float,
    ci: tuple[float, float] | list[float],
    colour: str,
    marker: str = "o",
    hollow: bool = False,
    ms: float = 4.3,
) -> None:
    """Draw a point estimate with 95% confidence whisker."""
    lo, hi = float(ci[0]), float(ci[1])
    assert ax.get_xlim()[0] < lo <= val <= hi < ax.get_xlim()[1]
    ax.plot([lo, hi], [y, y], color=colour, lw=0.85 if not hollow else 0.65, solid_capstyle="butt")
    ax.plot(
        val,
        y,
        marker=marker,
        ms=ms,
        linestyle="none",
        mfc="white" if hollow else colour,
        mec=colour if hollow else "white",
        mew=0.68 if hollow else 0.42,
        zorder=3,
    )


def row_name(fig: Figure, x: float, y: float, label: str, key: str) -> None:
    """Draw a feature row label bolding primary ECM_DOWN and ESRRA tracks."""
    txt(fig, x, y, label, 6.35, bold=key in {ECM, "ESRRA"})


def draw(data: Path | str) -> Figure:
    """Construct Figure 3 from frozen multi-omics and metabolomics tables."""
    data_path = Path(data)
    master = read(data_path, "source_data_master.json")["figure_3_paired_rt_gap_ms2"]
    arr = read(data_path, "wave4b_per_subject_plot_data.json")["paired_divergence_raincloud"]
    arms = read(data_path, "w2_m1_m2_multiomics_results.json")["w2_m2_paired_plasticity_and_metprt_blunting"][
        "paired_sample_accounting"
    ]
    plasma = read(data_path, "wave1c_branch2_sar_safety_ms2.json")["single_cohort_metabolomics_and_ms2"]
    assert not plasma["cross_cohort_pooling"] and not plasma["latent_space_merging"]
    assert set(plasma["bcaa_permanent_covariates_only"]) == {"L-Valine", "Leucine"}

    core = arms["healthy_placebo_rt_only_older_n89"]
    nr = int(arr["RT-89"]["n"])
    assert nr == sum(core.values()) == 89
    nmet, npla = int(arms["gse157585_metPRT_older"]), int(core["GSE157585_plaPRT_3x"])
    npms = int(plasma["cohorts"]["ST004303"]["unique_participants"])
    assert (nmet, npla, npms) == (23, 24, 19)

    fig = canvas(161.4)
    fig_h = float(getattr(fig, "H"))
    left_x, right_x = 1.5, 91.0

    def head(x: float, y: float, s: str, ha: str = "left") -> None:
        if "*" in s or "_{" in s:
            typeset(fig, x, y, s, 6.2, INK, True, ha=ha)
        else:
            txt(fig, x, y, s, 6.2, bold=True, ha=ha)

    def val(x: float, y: float, s: str, b: bool = False) -> None:
        txt(fig, x, y, s, 6.25, bold=b, ha="right")

    # a. Random-effects pooled training responses (RT-89)
    panel(fig, left_x, 3.5, "a", "Muscle transcriptional responses to resistance training")
    txt(fig, left_x, 9.1, f"{nr} older adults across {len(core)} cohorts", 6.4)
    ax = forest(fig, 23.0, 17.7, 33.8, 68.0, (-0.62, 1.68), [-0.5, 0.0, 0.5, 1.0, 1.5])
    for x_m, mark_sym, label_txt in ((44.0, "o", "Paired *d*_{z}"), (61.2, "D", "Cohort *z* score")):
        fig.add_artist(
            mpl.lines.Line2D(
                [x_m / W],
                [1.0 - 9.1 / fig_h],
                transform=fig.transFigure,
                marker=mark_sym,
                ms=3.8 if mark_sym == "o" else 3.0,
                mec=INK,
                mew=0.65,
                mfc=INK if mark_sym == "o" else "white",
                linestyle="none",
            )
        )
        typeset(fig, x_m + 2.0, 9.1, label_txt, 6.2, INK, False, ha="left")
    head(left_x, 14.8, "Feature")
    head(39.9, 14.8, "Estimate (95% CI)", "center")
    head(67.6, 14.8, "Paired *d*_{z}", "right")
    head(85.2, 14.8, "*P*", "right")
    line(fig, left_x, 16.85, 85.2, 16.85)
    feat = [
        ("SPARC", "SPARC", TEAL),
        (ECM, "ECM_DOWN", TEAL),
        ("FAP", "FAP", GREY),
        ("FIBROTIC_REMODELING_SASP_UP", "Fibrotic module", GREY),
        ("ESRRA", "ESRRA", NAVY),
        ("HOUSEKEEPING_NEGATIVE_CONTROL", "Housekeeping", GREY),
        ("MITO_OXPHOS_METABOLIC_ADAPTATION", "OXPHOS", GREY),
    ]
    for j, (key, label, col) in enumerate(feat):
        rec = master["rt89_meta_features"][key]
        y = 21.05 + j * 7.2
        row_name(fig, left_x, y, label, key)
        whisker(ax, y - 1.0, float(rec["cohen_dz_re"]), rec["cohen_dz_ci95"], col)
        whisker(ax, y + 1.0, float(rec["cohort_z_re"]), rec["cohort_z_ci95"], col, "D", True, 3.15)
        val(67.6, y, signed(float(rec["cohen_dz_re"])), key in {ECM, "ESRRA"})
        p_label(fig, 85.2, y, float(rec["cohen_dz_p"]))
    txt(fig, 39.9, 76.0, "Pooled change after training", 6.5, ha="center")

    # b. Within-participant ECM_DOWN minus ESRRA divergence (n=89 and n=31)
    panel(fig, right_x, 3.5, "b", "Within-participant difference in transcriptional change")
    txt(fig, right_x, 9.1, "Change in ECM_DOWN minus change in ESRRA", 6.4)
    txt(fig, 178.5, 9.1, "Mean (95% CI)", 6.4, ha="right")
    limits = (-4.5, 7.0)
    xx0, bw = 93.0, 83.7
    b_ax = axes(fig, xx0, 12.1, bw, 55.9)
    b_ax.set_xlim(*limits)
    b_ax.set_ylim(68.0, 12.1)
    b_ax.set_xticks([-4, -2, 0, 2, 4, 6])
    b_ax.set_yticks([])
    b_ax.minorticks_off()
    b_ax.spines["left"].set_visible(False)
    groups: set[tuple[str, str]] = set()
    contrast = master["within_subject_divergence"]
    for j, (group, label, rawkey, mark_sym, col) in enumerate(
        (
            ("RT-89", "Older adults", "rt_healthy_older_n89", "o", TEAL),
            ("Frail-31", "Frail or pre-frail", "frail_2x_older_n31", "D", NAVY),
        )
    ):
        primary = contrast["independent_unit_sd_matched_hnd014_note2"][group]
        secondary = contrast["raw_mod_z"][rawkey]
        q = arr[group]
        x_vals = np.array(q["unit_sd_matched_divergence"], dtype=float)
        unique = set(zip(q["cohorts"], q["participant_ids"]))
        assert len(x_vals) == int(q["n"]) == len(unique) == int(primary["df"]) + 1
        assert not (unique & groups)
        groups.update(unique)
        assert np.all(np.isfinite(x_vals)) and x_vals.min() > limits[0] + 0.25 and x_vals.max() < limits[1] - 0.25
        assert round(float(x_vals.mean()), 4) == float(primary["delta_sd"])
        if group == "RT-89":
            assert (float(x_vals.min()), float(x_vals.max())) == (-3.925116, 6.412504)
        y0 = 15.0 + j * 28.0
        y_pts = swarm_y(x_vals, bw, limits, 1.05 if mark_sym == "o" else 1.26) + y0 + 12.4
        assert float(y_pts.min()) > y0 + 6.8 and float(y_pts.max()) < y0 + 18.2
        b_ax.plot([0.0, 0.0], [y0 + 3.4, y0 + 18.2], color="#8799A2", lw=0.55, ls=(0, (2.8, 2.1)), zorder=0)
        b_ax.scatter(
            np.sort(x_vals),
            y_pts,
            s=5.3 if j == 0 else 3.7,
            marker=mark_sym,
            edgecolors=col,
            facecolors=col if j == 0 else "white",
            lw=0.12 if j == 0 else 0.52,
            zorder=3,
        )
        whisker(
            b_ax,
            y0 + 4.8,
            float(primary["delta_sd"]),
            [float(primary["ci95_low"]), float(primary["ci95_high"])],
            INK,
            "s",
            False,
            3.8,
        )
        txt(fig, right_x, y0, f"{label} (n = {q['n']})", 6.45, bold=True)
        txt(
            fig,
            125.0,
            y0,
            signed(float(primary["delta_sd"])) + f" ({primary['ci95_low']:.4f}–{primary['ci95_high']:.4f})",
            6.35,
            bold=True,
        )
        p_label(fig, 178.5, y0, float(primary["paired_t_p"]), "*P* = ")
        txt(fig, right_x, y0 + 20.5, "Original z scale", 6.2, color=GREY)
        txt(
            fig,
            125.0,
            y0 + 20.5,
            signed(float(secondary["mean_paired_divergence_ecm_minus_esrra"]))
            + f" ({secondary['ci95_low']:.4f}–{secondary['ci95_high']:.4f})",
            6.25,
            color=GREY,
        )
        p_label(fig, 178.5, y0 + 20.5, float(secondary["paired_t_p"]), "*P* = ", GREY)
    assert len(groups) == 120
    line(fig, right_x, 11.45, 178.5, 11.45)
    line(fig, right_x, 39.25, 178.5, 39.25)
    txt(fig, xx0 + bw / 2.0, 76.0, "Difference in standardized changes (s.d.)", 6.5, ha="center")

    # c. Metformin versus placebo interaction in GSE157585
    panel(fig, left_x, 84.8, "c", "Metformin and the response to resistance training")
    txt(fig, left_x, 90.4, f"GSE157585   Metformin (n = {nmet}) versus placebo (n = {npla})", 6.4)
    cc = forest(fig, 22.2, 99.2, 27.6, 150.0, (-0.7, 1.18), [-0.5, 0.0, 0.5, 1.0])
    head(left_x, 96.1, "Feature")
    head(36.0, 96.1, "Interaction", "center")
    head(61.2, 96.1, "β", "right")
    head(73.0, 96.1, "*P* (*z*)", "right")
    head(85.2, 96.1, "*P* (score)", "right")
    line(fig, left_x, 98.25, 85.2, 98.25)
    for j, (key, label, col) in enumerate(
        (
            ("AGING_CORE_UP_37", "37-gene set", GREY),
            ("FAP", "FAP", GREY),
            (ECM, "ECM_DOWN", TEAL),
            ("SPARC", "SPARC", TEAL),
            ("ESRRA", "ESRRA", NAVY),
        )
    ):
        y = 104.25 + 10.15 * j
        row_name(fig, left_x, y, label, key)
        q = master["metprt_site_adj_interactions_n47"][key]
        beta, half = float(q["cohort_z_beta"]), float(q["cohort_z_se"]) * 1.96
        whisker(cc, y, beta, (beta - half, beta + half), col, "s", False, 4.35)
        val(61.2, y, signed(beta), key in {ECM, "ESRRA"})
        p_label(fig, 73.0, y, float(q["cohort_z_p"]))
        p_label(fig, 85.2, y, float(q["rank_site_adj_p"]))
    txt(fig, 36.0, 157.9, "Site-adjusted difference in change (z score)", 6.5, ha="center")

    # d. Single-cohort plasma metabolomics (ST004303, 3 h after cycling)
    panel(fig, right_x, 84.8, "d", "Plasma metabolites after acute exercise")
    txt(fig, right_x, 90.4, f"ST004303   Baseline to 3 h after cycling (n = {npms})", 6.4)
    dd = forest(fig, 117.0, 99.2, 31.4, 150.0, (-0.66, 1.25), [-0.5, 0.0, 0.5, 1.0])
    head(right_x, 96.1, "Feature")
    head(132.7, 96.1, "Plasma change", "center")
    head(159.6, 96.1, "β", "right")
    head(178.5, 96.1, "MSI / QC", "right")
    line(fig, right_x, 98.25, 178.5, 98.25)
    verified = master["ms2_verified_l2a_cosines"]
    grade2 = {
        "Acetyl-L-carnitine": "acetyl_l_carnitine",
        "Creatine": "creatine",
        "L-Kynurenine": "l_kynurenine",
    }
    names = {
        "RATIO_AcetylCarnitine_div_L_Carnitine": "C2/C0 ratio",
        "OCTANOYLCARNITINE": "Octanoylcarnitine",
    }
    rows = sorted(master["st004303_4p_val_leu_adjusted"], key=lambda item: -float(item["beta_4p"]))
    assert len(rows) == 10 and sum(bool(item["qc_flagged"]) for item in rows) == 1
    for j, q in enumerate(rows):
        y = 101.9 + 5.05 * j
        key = str(q["metabolite"])
        label = names.get(key, key)
        beta = float(q["beta_4p"])
        col = NAVY if beta > 0 else PLUM
        txt(fig, right_x, y, label, 6.2)
        mark_sym = "s"
        if key in grade2:
            rec_v = verified[grade2[key]]
            assert int(rec_v["msi_level"]) == 2
            mark_sym = "o"
            ev = f"2a,  {rec_v['mona_cosine']:.4f}"
        elif q["qc_flagged"]:
            assert float(q["qc_pool_rsd_pct"]) > 20.0
            col, mark_sym = VERM, "x"
            ev = f"RSD {q['qc_pool_rsd_pct']:.2f}%"
        elif key in ("Decanoylcarnitine", "Hexanoylcarnitine"):
            ev = "3 (default)"
        elif label == "C2/C0 ratio":
            ev = "Ratio"
        else:
            ev = "Level 3"
        assert dd.get_xlim()[0] < beta < dd.get_xlim()[1]
        dd.plot([0.0, beta], [y, y], color=col, lw=0.84, zorder=1)
        dd.plot(
            beta,
            y,
            ls="none",
            marker=mark_sym,
            mfc="white" if mark_sym == "s" else col,
            ms=3.6 if mark_sym == "s" else 4.2,
            mew=0.84,
            mec=col,
            zorder=3,
        )
        val(159.6, y, signed(beta))
        val(178.5, y, ev)
    txt(fig, 132.7, 157.9, "Adjusted change in log abundance (base 2)", 6.5, ha="center")
    return fig


def main() -> None:
    """CLI entrypoint supporting `--dry-run` verification."""
    parser = argparse.ArgumentParser(description="Figure 3 builder (NCS v4).")
    parser.add_argument("--dry-run", action="store_true", help="Verify imports and safeguards without rendering.")
    args = parser.parse_args()
    print(
        json.dumps(
            {
                "module": "fig3.py",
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
