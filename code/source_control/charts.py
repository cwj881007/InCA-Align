from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch

from .accrual import Cohort
from .protocol import Design
from .workflow import decision_times

matplotlib.use("Agg")

PRIMARY = "#134b78"
ALTERNATE = "#ad402a"
NEUTRAL = "#70767d"
TEAL = "#167663"
DISPLAY = {
    "paired": "InCA-Align",
    "late": "Late fusion",
    "early": "Early fusion",
    "report": "Report",
    "ct": "CT",
    "clinical": "Clinical",
    "qsofa": "qSOFA",
    "other_site": "Other sites",
    "unaligned": "No alignment",
    "text": "Text memory",
    "image": "CT memory",
    "permuted": "Permuted labels",
}


def finish(fig: Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    for ax in fig.axes:
        ax.spines["top"].set_visible(False)
        if ax.yaxis.get_ticks_position() != "right":
            ax.spines["right"].set_visible(False)
    fig.savefig(path, bbox_inches="tight", dpi=180, metadata={"Software": None})
    fig.clear()


def box(ax: Axes, x: float, y: float, width: float, height: float, text: str, color: str) -> None:
    shape = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.008",
        edgecolor=color,
        facecolor=color + "10",
        linewidth=1.1,
    )
    ax.add_patch(shape)
    ax.text(x + width / 2, y + height / 2, text, ha="center", va="center", color=color, fontsize=10)


def diagram(summary: dict[str, Any], path: Path, d: Design) -> None:
    fig = Figure(figsize=(11, 5))
    ax = fig.subplots()
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    table = summary["table1"]
    ax.text(0.02, 0.94, "Accrual by setting", weight="bold", fontsize=13)
    for idx, key in enumerate(("derivation", "internal", "external", "silent", "assisted")):
        if key not in table:
            continue
        row = table[key]
        note = f"{key.title()}\n{row['patients']:,} patients\n{row['scored']:,} / {row['eligible']:,} scored\n{row['events']:,} events"
        box(ax, 0.015 + 0.199 * idx, 0.57, 0.17, 0.28, note, PRIMARY if idx < 3 else TEAL)
    bank = summary["accrual"]["groups"].get("bank", {}).get("eligible", "unreported")
    ax.text(
        0.02,
        0.45,
        f"Paired representation and site context   ·   {bank} examinations reserved at C",
        weight="bold",
        fontsize=12,
    )
    stages = [
        "Portal CT\nPubMedBERT",
        f"Symmetric loss\nτ = {d.reported.temperature}",
        f"Site memory\nk = {d.reported.context}",
        "Prototype\ndifference",
        "Logistic\ncalibration",
    ]
    for i, name in enumerate(stages):
        start = 0.018 + i * 0.2
        box(ax, start, 0.1, 0.155, 0.24, name, PRIMARY)
        if i:
            ax.annotate(
                "", (start - 0.007, 0.22), (start - 0.038, 0.22), arrowprops={"arrowstyle": "->"}
            )
    finish(fig, path)


def roc_panels(summary: dict[str, Any], path: Path) -> None:
    fig = Figure(figsize=(13, 4.8), layout="constrained")
    axes = fig.subplots(1, 3)
    for ax, group in zip(axes, ("internal", "external", "silent"), strict=True):
        ax.plot([0, 1], [0, 1], ls="--", color=NEUTRAL, lw=0.8)
        for name in ("paired", "late", "early", "report", "ct", "clinical", "qsofa"):
            row = summary["table2"].get(name, {}).get(group, {})
            if "roc" not in row:
                continue
            curve = row["roc"]
            label = f"{DISPLAY[name]}  {row['auroc']:.3f}"
            ax.step(
                curve["fpr"],
                curve["tpr"],
                where="post",
                label=label,
                lw=2 if name == "paired" else 1,
            )
        ax.set(
            title=group.title(),
            xlabel="1 − specificity",
            ylabel="Sensitivity",
            xlim=(0, 1),
            ylim=(0, 1),
        )
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="lower right", frameon=False, fontsize=8)
    finish(fig, path)


def forest(ax: Axes, rows: dict[str, Any]) -> None:
    displayed = [(key, r) for key, r in rows.items() if r.get("ci")]
    for i, (key, row) in enumerate(displayed):
        color = PRIMARY if key in {"All", "paired"} else TEAL
        ax.plot(row["ci"], [i, i], color=NEUTRAL, lw=1.2)
        ax.scatter(row["auroc"], i, s=26, color=color, zorder=3)
    ax.set_yticks(range(len(displayed)), [DISPLAY.get(name, name) for name, _ in displayed])
    ax.invert_yaxis()
    ax.set_xlabel("AUROC with 95% interval")


def adaptation(summary: dict[str, Any], path: Path, d: Design) -> None:
    fig = Figure(figsize=(10, 4.2), layout="constrained")
    sweep, controls = fig.subplots(1, 2)
    results = summary["table3"]
    for group, color in (("external", ALTERNATE), ("silent", PRIMARY)):
        pts = [p for p in results["sizes"][group] if p["ci"]]
        if not pts:
            continue
        x = [d.context_sizes.index(p["size"]) for p in pts]
        y = np.array([p["auroc"] for p in pts])
        bounds = np.array([p["ci"] for p in pts])
        sweep.vlines(x, bounds[:, 0], bounds[:, 1], color=color, alpha=0.6)
        sweep.plot(x, y, marker="o", color=color, label=group.title())
    sweep.set_xticks(range(len(d.context_sizes)), [str(n) for n in d.context_sizes])
    sweep.set(ylabel="AUROC", xlabel="Labelled context examinations", title="Context size")
    if sweep.get_legend_handles_labels()[0]:
        sweep.legend(frameon=False)
    forest(controls, results["controls"])
    controls.set_title("Site C components")
    finish(fig, path)


def equity_plot(summary: dict[str, Any], path: Path) -> None:
    fig = Figure(figsize=(10, 6), layout="constrained")
    strata, cal = fig.subplots(1, 2)
    forest(strata, summary["table5"]["assisted"])
    strata.set_title("Assisted period")
    cal.plot([0, 1], [0, 1], color=NEUTRAL, ls=":")
    for group, color in (("external", ALTERNATE), ("assisted", PRIMARY)):
        row = summary["table2"]["paired"].get(group)
        if row:
            cells = row["calibration"]["quintiles"]
            cal.plot(
                [v["predicted"] for v in cells],
                [v["observed"] for v in cells],
                marker="o",
                color=color,
                label=group.title(),
            )
    cal.set(
        title="Calibration by quintile", xlabel="Mean probability", ylabel="Observed event rate"
    )
    if cal.get_legend_handles_labels()[0]:
        cal.legend(frameon=False)
    finish(fig, path)


def decision_curves(ax: Axes, summary: dict[str, Any]) -> None:
    for group, ls in (("external", "--"), ("assisted", "-")):
        for model, color in (("paired", PRIMARY), ("late", ALTERNATE)):
            row = summary["table2"].get(model, {}).get(group)
            if not row:
                continue
            points = row["curve"]
            thresholds = [p["threshold"] for p in points]
            ax.plot(
                thresholds,
                [p["model"] for p in points],
                ls=ls,
                color=color,
                label=DISPLAY[model] + " · " + group,
            )
            if model == "paired":
                ax.plot(
                    thresholds,
                    [p["all"] for p in points],
                    ls=ls,
                    color=NEUTRAL,
                    label="All · " + group,
                )
    ax.axhline(0, color=NEUTRAL, linewidth=0.8)
    ax.set(xlabel="Probability threshold", ylabel="Net benefit")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False, fontsize=8)


def prospective_plot(cohort: Cohort, summary: dict[str, Any], path: Path, d: Design) -> None:
    fig = Figure(figsize=(11, 8), layout="constrained")
    (ecdf, monitor), (curves, responses) = fig.subplots(2, 2)
    for period, color in (("silent", NEUTRAL), ("assisted", PRIMARY)):
        durations = decision_times(cohort.select(period))
        if durations:
            ecdf.ecdf(durations, label=period.title(), color=color)
    ecdf.set(xlabel="Decision time from CT (min)", ylabel="Cumulative proportion")
    if ecdf.get_legend_handles_labels()[0]:
        ecdf.legend(frameon=False)
    decision_curves(curves, summary)
    blocks = summary["table4"].get("assisted", {}).get("monitoring", {}).get("blocks", [])
    positions = [b["block"] for b in blocks]
    for key, color, reference in (
        ("auroc", PRIMARY, d.rolling.auroc_floor),
        ("ppv", ALTERNATE, d.rolling.ppv_floor),
    ):
        monitor.plot(
            positions, [b.get(key) for b in blocks], color=color, marker="o", label=key.upper()
        )
        monitor.axhline(reference, ls=":", color=color)
    monitor.set(xlabel="Two-week block", ylabel="Performance", ylim=(0, 1.05))
    monitor.legend(frameon=False)
    bars = [np.nan if b.get("ack") is None else b["ack"] for b in blocks]
    responses.bar(positions, bars, color=PRIMARY, alpha=0.65)
    responses.set(xlabel="Two-week block", ylabel="Acknowledged within 30 min", ylim=(0, 1))
    elapsed = responses.twinx()
    elapsed.plot(positions, [b.get("ack_min") for b in blocks], color=ALTERNATE, marker="o")
    elapsed.set_ylabel("Median response (min)", color=ALTERNATE)
    finish(fig, path)


def render(cohort: Cohort, summary: dict[str, Any], folder: Path, d: Design) -> None:
    diagram(summary, folder / "accrual.png", d)
    roc_panels(summary, folder / "discrimination.png")
    adaptation(summary, folder / "adaptation.png", d)
    prospective_plot(cohort, summary, folder / "process.png", d)
    equity_plot(summary, folder / "strata.png")
