#!/usr/bin/env python3
"""Figure 2: Age discrimination across cohorts and incremental frailty model (NCS v4).

Applies [F7-4] italic `*P*` harmonization and full AGENTS.md local safeguards.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from scipy.stats import t as student_t

from style import (
    GOLD,
    GREY,
    INK,
    LIGHT,
    NAVY,
    PLUM,
    TEAL,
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

_MODELS: tuple[str, str, str] = (
    "LOCO_A_ArchB_Prespecified3",
    "LOCO_B_Prespecified_8Modules",
    "LOCO_C_FoldInternal_DeNovo30",
)
_COHORTS: tuple[str, str, str, str] = ("GSE97084", "GSE157585", "GSE117525", "GSE47881")
_STRATA: tuple[str, str, str] = ("young_adult_20_28", "middle_aged_45_55", "older_adult_64_75")
_WHITE: str = "#FFFFFF"
_LITE: str = "#DCE5E8"
_TC: str = "#006E60"
_MODEL: list[tuple[str, str]] = [(PLUM, "^"), (TEAL, "o"), (NAVY, "s")]


def _mark(
    fig: Figure,
    x: float,
    y: float,
    m: str,
    colour: str,
    size: float = 3.5,
    hollow: bool = False,
    edge: str | None = None,
) -> None:
    """Place a single figure-coordinate legend marker."""
    art = Line2D(
        [x / W],
        [1.0 - y / (fig.get_figheight() * 25.4)],
        transform=fig.transFigure,
        marker=m,
        markerfacecolor=_WHITE if hollow else colour,
        markeredgecolor=edge or colour,
        markersize=size,
        markeredgewidth=0.76 if hollow else 0.35,
        linestyle="none",
        zorder=10,
        clip_on=False,
    )
    fig.add_artist(art)


def _frozen_p(fig: Figure, x: float, y: float, p: float) -> None:
    """Render a frozen scientific-notation P value in live Arial runs."""
    coeff, exp = format(p, ".2e").split("e")
    power = str(int(exp)).replace("-", "−")
    baseline = coeff + " × 10"
    xx = x + 2.5 - 0.58 * (len(power) - 2)
    txt(fig, xx - 0.12, y, baseline, 6.5, ha="right")
    txt(fig, xx + 0.12, y - 1.04, power, 6.0, ha="left")


def _discrimination(fig: Figure, s: dict[str, Any], models: list[dict[str, Any]], ns: list[int]) -> None:
    """Render panel 2a (LOCO AUROC across four cohorts)."""
    panel(fig, 1.5, 3.5, "a", "Age discrimination across four cohorts")
    txt(fig, 6.5, 9.1, f"{s['n_pre_only_participants']} baseline scores, {sum(ns)} participants in binary comparisons", 6.4)
    controls = s["zero_param_benchmarks"]
    rows = models + [
        controls[k]
        for k in ("ZeroParam_ESRRA_NegRank", "AuxComparator_FAP_Rank_ONLY", "NegControl_Housekeeping_SSGSEA")
    ]
    meta = [("o", NAVY, 3.65), ("s", TEAL, 3.5), ("^", PLUM, 4.1), ("D", GOLD, 3.4)]
    for i, (ck, (mk, col, ms)) in enumerate(zip(_COHORTS, meta)):
        x_pos = (7.5, 27.3, 48.3, 69.5)[i]
        _mark(fig, x_pos, 15.8, mk, col, ms)
        txt(fig, x_pos + 2.0, 15.8, ck, 6.25)
    x, y, w, h = 12.0, 21.0, 74.2, 40.6
    ax = axes(fig, x, y, w, h)
    ax.set(xlim=(0, w), ylim=(0.28, 1.045), xticks=[])
    ax.set_yticks([0.30, 0.50, 0.75, 1.00], ["0.30", "0.50", "0.75", "1.00"])
    ax.set_ylabel("Held-out AUROC", labelpad=2)
    ax.spines["bottom"].set_visible(False)
    for v in (0.30, 0.50, 0.75, 1.0):
        ax.axhline(
            v,
            color=GREY if v in (0.5, 0.75) else _LITE,
            linestyle=(0, (4, 3)) if v == 0.75 else ((0, (1, 2)) if v == 0.50 else "-"),
            linewidth=0.62 if v == 0.75 else 0.42,
            zorder=0,
        )
    slots = [5.1, 16.1, 27.1, 39.5, 53.2, 66.9]
    ax.axvline((slots[2] + slots[3]) / 2.0, color=LIGHT, lw=0.4, zorder=-1)
    labs = ["A", "B", "C", "−ESRRA rank", "FAP rank", "Housekeeping"]
    for i, row in enumerate(rows):
        vals = [float(row["per_cohort"][ck]["auroc"]) for ck in _COHORTS]
        ax.vlines(slots[i], min(vals), max(vals), color="#B9C9CF", lw=0.62, zorder=1)
        for k, ((mk, col, ms), vi) in enumerate(zip(meta, vals)):
            off = (-3.96, -1.93, 1.93, 3.96)[k]
            ax.plot(slots[i] + off, vi, ls="none", marker=mk, color=col, ms=ms, mew=0.35, zorder=3)
        mean_val = float(row["macro_mean_auroc"])
        ax.hlines(mean_val, slots[i] - 0.855, slots[i] + 0.855, color=INK, lw=1.13, zorder=4)
        cx = x + slots[i]
        txt(fig, cx, 65.7, labs[i], 6.2 if i >= 3 else 6.65, ha="center", bold=i < 3)
        txt(fig, cx, 71.1, f"{mean_val:.4f}", 6.45, ha="center", bold=True)
    txt(fig, 2.1, 71.1, "Mean", 6.2, color=GREY)
    line(fig, 12.0, 68.5, 86.2, 68.5)


def _restrictions(fig: Figure, models: list[dict[str, Any]], details: dict[str, Any]) -> None:
    """Render panel 2b (site- and sex-restricted sensitivity comparisons)."""
    panel(fig, 92.5, 3.5, "b", "Age discrimination within site and sex subsets")
    x, w = 110.4, 42.4
    u, v = 160.2, 172.6
    yc = 9.1
    _mark(fig, 98.1, yc, "o", NAVY, 3.55)
    txt(fig, 100.5, yc, "Full comparison", 6.4)
    _mark(fig, 122.7, yc, "D", _TC, 3.25, True)
    txt(fig, 125.1, yc, "Restricted comparison", 6.4)
    for t0, cohort, detail, subset, lab in (
        (15.8, "GSE157585", "sensitivity_batch_1_UK_only", "gse157585_uk_only_auroc", "University of Kentucky"),
        (42.0, "GSE117525", "sensitivity_male_only", "gse117525_male_only_auroc", "Men only"),
    ):
        n_sub = int(details["loco_models"][_MODELS[1]]["per_cohort"][cohort][detail]["n_total"])
        txt(fig, 97.5, t0, f"{cohort}   {lab} (n = {n_sub})", 6.35, bold=True)
        txt(fig, u, t0, "Full", 6.15, color=GREY, ha="center")
        txt(fig, v, t0, "Restricted", 6.15, color=GREY, ha="center")
        line(fig, 97.5, t0 + 2.55, 178.5, t0 + 2.55)
        ax = axes(fig, x, t0 + 3.5, w, 18.5)
        ax.set(xlim=(0.79, 1.01), ylim=(-0.50, 2.5), yticks=[])
        ax.spines["left"].set_visible(False)
        for tick_v in (0.8, 0.85, 0.90, 0.95, 1.0):
            ax.axvline(tick_v, lw=0.46, color=_LITE, zorder=0)
        if t0 < 20:
            ax.spines["bottom"].set_visible(False)
            ax.set_xticks([])
        else:
            ax.set_xticks([0.8, 0.85, 0.90, 0.95, 1.0], ["0.80", "0.85", "0.90", "0.95", "1.00"])
            ax.set_xlabel("AUROC", labelpad=2)
        for i, row in enumerate(models):
            full = float(row["per_cohort"][cohort]["auroc"])
            rest = float(row[subset])
            yy = t0 + 3.5 + 18.5 * (i + 0.5) / 3.0
            txt(fig, 97.5, yy, "Model " + "ABC"[i], 6.35)
            txt(fig, u, yy, f"{full:.4f}", 6.35, ha="center")
            txt(fig, v, yy, f"{rest:.4f}", 6.35, ha="center")
            y_row = 2 - i
            ax.plot([full, rest], [y_row + 0.184, y_row - 0.184], color=GREY, lw=0.72, zorder=1)
            ax.plot(full, y_row + 0.184, "o", ms=3.8, mec="white", mew=0.33, mfc=NAVY, zorder=2)
            ax.plot(rest, y_row - 0.184, "D", ms=3.15, mfc="white", mec=_TC, mew=0.75, zorder=3)


def _beeswarm(scores: np.ndarray, factor: float, distance: float) -> np.ndarray:
    """Spread individual scores horizontally while preserving exact y ordinates."""
    pts: list[tuple[float, float]] = []
    for z in np.sort(scores):
        z_f = float(z)
        near = [(px, (z_f - py) * factor) for px, py in pts if abs(z_f - py) * factor < distance]
        offsets: list[float] = [0.0]
        for px, dy in near:
            dx = math.sqrt(distance * distance - dy * dy) + 1e-5
            offsets.extend([px + dx, px - dx])
        off = min(
            (cand for cand in offsets if all((cand - px) ** 2 + dy * dy >= distance * distance for px, dy in near)),
            key=abs,
        )
        pts.append((off, z_f))
    return np.asarray(pts, dtype=float)


def _age_gradient(fig: Figure, g: dict[str, Any], models: list[dict[str, Any]]) -> None:
    """Render panel 2c (GSE47881 continuous-age gradient with n=45 real participants)."""
    groups = np.asarray(g["age_group"])
    assert len(set(g["participant_ids"])) == len(groups) == int(g["n"])
    strata = [groups == k for k in _STRATA]
    panel(fig, 1.5, 81.1, "c", "Age scores in GSE47881")
    txt(fig, 6.5, 86.8, f"Continuous age (n = {g['n']})", 6.4)
    x, w = 12.0, 74.2
    txt(fig, 6.5, 93.0, "Model", 6.25, color=GREY)
    txt(fig, 6.5, 97.3, "Spearman ρ", 6.15, color=GREY)
    txt(fig, 6.5, 101.6, "P", 6.15, color=GREY, fontstyle="italic")
    y, h = 106.2, 39.0
    ax = axes(fig, x, y, w, h)
    ax.set(xlim=(0, w), ylim=(-0.84, 1.88))
    ax.set_yticks([-0.5, 0.0, 0.5, 1.0, 1.5])
    ax.set_ylabel("Scaled age score", labelpad=2)
    ax.tick_params(axis="x", length=0, pad=4)
    for z in (0.0, 1.0):
        ax.axhline(z, color="#B5C4CB", ls=(0, (3, 2)), lw=0.5, zorder=-1)
    for k in (1, 2):
        ax.axvline(k * w / 3.0, lw=0.45, color=_LITE, zorder=-1)
    centres = (np.arange(3) + 0.5) * (w / 3.0)
    for k, (key, model, (col, mk)) in enumerate(zip(_MODELS, models, _MODEL)):
        cx = 35.8 + k * 20.25
        _mark(fig, cx - 2.0, 93.0, mk, col, 3.5)
        txt(fig, cx + 1.15, 93.0, "ABC"[k], 6.4, bold=True, ha="center")
        txt(fig, cx, 97.3, f"{model['gse47881_spearman_rho']:+.4f}", 6.4, ha="center")
        _frozen_p(fig, cx, 101.8, float(model["gse47881_spearman_p"]))
        raw = np.asarray(g["scores"][key], dtype=float)
        young, older = float(raw[strata[0]].mean()), float(raw[strata[-1]].mean())
        assert older > young
        vals = (raw - young) / (older - young)
        for j, mask in enumerate(strata):
            sub_vals = vals[mask]
            ref = float(model["gse47881_strata"][_STRATA[j]])
            assert np.isclose(ref, float(raw[mask].mean()), atol=1e-10, rtol=0.0)
            mu = float(np.mean(sub_vals))
            half = float(student_t.ppf(0.975, sub_vals.size - 1) * np.std(sub_vals, ddof=1) / math.sqrt(sub_vals.size))
            assert -0.84 < mu - half < mu + half < 1.88
            if k == 1:
                swarm = _beeswarm(sub_vals, h / 2.72, 1.245)
                assert float(np.max(np.abs(swarm[:, 0]))) < 4.0
                assert float(sub_vals.min()) > -0.78 and float(sub_vals.max()) < 1.82
                ax.scatter(
                    centres[j] - 5.1 + swarm[:, 0],
                    swarm[:, 1],
                    s=8.3,
                    facecolor="#93CEBF",
                    edgecolor=_TC,
                    lw=0.37,
                    zorder=2,
                )
            ax.errorbar(
                centres[j] + 0.1 + 3.55 * k,
                mu,
                yerr=half,
                fmt=mk,
                linestyle="none",
                color=col,
                capsize=1.8,
                capthick=0.72,
                elinewidth=0.8,
                markersize=4.3,
                mec="white",
                mew=0.5,
                zorder=3,
            )
    labels = [f"{st.split('_')[-2]}–{st.split('_')[-1]} years\n(n = {int(mask.sum())})" for st, mask in zip(_STRATA, strata)]
    ax.set_xticks(centres, labels)
    line(fig, 6.5, 104.1, 86.2, 104.1)
    _mark(fig, 49.2, 86.8, "o", "#93CEBF", 2.95, edge=_TC)
    txt(fig, 51.6, 86.8, "Individuals (model B)", 6.4)


def _frailty(fig: Figure, s: dict[str, Any], details: dict[str, Any]) -> None:
    """Render panel 2d (GSE117525 incremental frailty discrimination)."""
    panel(fig, 92.5, 81.1, "d", "Frailty discrimination in GSE117525")
    frailty = s["frailty_nested_cv_n134"]
    counts = details["gse117525_frailty_n134"]
    nf, nh = int(counts["n_frail"]), int(counts["n_healthy"])
    txt(fig, 97.5, 86.8, f"{nf + nh} older adults ({nf} frail or pre-frail, {nh} healthy)", 6.4)
    models = frailty["models"]
    keys = [
        "Mol_ESRRA_ECMDOWN_Only",
        "Clin_AgeSex",
        "Clin_AgeSexBMI",
        "Clin_AgeSexBMI_Plus_ESRRA_ECMDOWN",
        "Clin_AgeSexBMI_Plus_ArchB3",
        "Clin_AgeSexBMI_Plus_ZeroShot_LOCO_B",
    ]
    labs = [
        "Two RNA features",
        "Age and sex",
        "Age, sex and BMI",
        "Base + two features",
        "Base + three features",
        "Base + model B",
    ]
    xx = 97.5
    txt(fig, xx, 93.0, "Predictors", 6.35, color=GREY)
    txt(fig, 138.5, 93.0, "Out-of-fold AUROC", 6.35, color=GREY, ha="center")
    txt(fig, 168.6, 93.0, "AUROC (95% CI)", 6.35, color=GREY, ha="center")
    line(fig, xx, 95.55, 178.5, 95.55)
    ax = axes(fig, 121.6, 96.6, 34.7, 42.3)
    ax.set(xlim=(0.49, 0.91), ylim=(-0.5, 5.5), yticks=[])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9], ["0.5", "0.6", "0.7", "0.8", "0.9"])
    base = models[keys[2]]
    ax.axvspan(*base["ci95"], fc="#EEF3F8", ec="none", zorder=0)
    ax.axvline(base["oof_auroc"], ls=(0, (3, 2)), color=NAVY, lw=0.5, zorder=1)
    for i, (lab, key) in enumerate(zip(labs, keys)):
        row = models[key]
        val = float(row["oof_auroc"])
        low, high = float(row["ci95"][0]), float(row["ci95"][1])
        hue = {2: NAVY, 3: TEAL}.get(i, GREY)
        mark = {2: "s", 3: "D"}.get(i, "o")
        yy = 96.6 + (i + 0.5) * 42.3 / 6.0
        txt(fig, xx, yy, lab, size=6.25, bold=i in (2, 3))
        txt(fig, 168.6, yy - 1.26, f"{val:.4f}", 6.25, bold=i in (2, 3), ha="center")
        txt(fig, 168.6, yy + 1.35, f"({low:.4f}–{high:.4f})", 6.05, color=GREY, ha="center")
        ax.plot([low, high], [5 - i, 5 - i], lw=0.95 if i in (2, 3) else 0.66, color=hue, zorder=2)
        ax.plot(val, 5 - i, marker=mark, ls="none", ms=4.2 if i in (2, 3) else 3.55, mew=0.44, mec="white", mfc=hue, zorder=3)
    delta_val = float(frailty["primary_delta_auroc"])
    pv = float(frailty["primary_delong_p"])
    delta = f"{delta_val:+.4f}".replace("-", "−")
    txt(fig, xx, 147.0, "Base = age, sex and BMI. Two features = ESRRA and ECM_DOWN.", 6.2)
    txt(fig, xx, 152.1, "Adding ESRRA and ECM_DOWN to the base model", 6.3, bold=True)
    typeset(fig, xx, 156.25, f"ΔAUROC = {delta}   Paired two-sided DeLong *P* = {pv:.4f}", 6.45, INK, False, ha="left")


def draw(data: Path | str) -> Figure:
    """Construct Figure 2 from frozen multi-omics results and per-subject plot data."""
    data_path = Path(data)
    s = read(data_path, "source_data_master.json")["figure_2_cross_platform_aging"]
    g = read(data_path, "wave4b_per_subject_plot_data.json")["gse47881_n45"]
    auxiliary = "w2_m1_m2_multiomics_results.json"
    if (
        hashlib.sha256((data_path / auxiliary).read_bytes()).hexdigest()
        != "d2ac3bacbd6fdc9138c2c6f4dec550c11272e8254e5ec54aa5e7723a5660e5c9"
    ):
        raise ValueError("Unexpected auxiliary cohort metadata")
    details = read(data_path, auxiliary)["w2_m1_pre_only_aging_and_frailty"]
    models = [s["loco_summary"][key] for key in _MODELS]
    ns = [int(models[0]["per_cohort"][ck]["n_total"]) for ck in _COHORTS]
    assert ns == [52, 86, 187, 26] and s["unit_overlap_count"] == 0
    assert sum(ns) + g["age_group"].count(_STRATA[1]) == int(s["n_pre_only_participants"])
    fig = canvas(159.0)
    _discrimination(fig, s, models, ns)
    _restrictions(fig, models, details)
    _age_gradient(fig, g, models)
    _frailty(fig, s, details)
    return fig


def main() -> None:
    """CLI entrypoint supporting `--dry-run` verification."""
    parser = argparse.ArgumentParser(description="Figure 2 builder (NCS v4).")
    parser.add_argument("--dry-run", action="store_true", help="Verify imports and safeguards without rendering.")
    args = parser.parse_args()
    print(
        json.dumps(
            {
                "module": "fig2.py",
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
