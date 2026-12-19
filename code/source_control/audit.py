from typing import Any

import numpy as np

from .accrual import EVALUATIONS, PROSPECTIVE, Cohort
from .comparisons import AnalysisSet, Scores, labels, score_coverage
from .protocol import Design
from .statistics import Observations, difference, discrimination, performance
from .strata import by_stratum, characteristics
from .workflow import contrast_periods, incident_counts, prospective

COMPARATORS = ("late", "early", "ct", "report", "no_context", "fine_tune", "clinical", "qsofa")


def validate_table(cohort: Cohort, panel: AnalysisSet) -> None:
    panels = [s.values for s in panel.scores.values()] + list(panel.rank_only.values())
    for values in panels:
        for group, series in values.items():
            actual = labels(cohort.select(group))
            if not np.array_equal(actual, series.y):
                raise ValueError("Score table is not aligned with examination outcomes")


def estimates(panel: AnalysisSet, d: Design) -> dict[str, Any]:
    detail = {}
    for name, scores in panel.scores.items():
        by_group = {}
        for group, values in scores.values.items():
            by_group[group] = performance(values, scores.threshold, d)
        detail[name] = by_group
    return detail


def available_at(panel: AnalysisSet, group: str) -> dict[str, Observations]:
    return {
        name: series.values[group]
        for name, series in panel.scores.items()
        if group in series.values
    }


def model_differences(panel: AnalysisSet, d: Design) -> dict[str, Any]:
    pairs = {}
    for group in EVALUATIONS:
        results = available_at(panel, group)
        if "paired" not in results or not results["paired"].distinct:
            continue
        main = results.pop("paired")
        deltas = {name: difference(main, value, True, d) for name, value in results.items()}
        references = [name for name in COMPARATORS if name in results]
        best = max(references, key=lambda name: results[name].auc()) if references else None
        pairs[group] = {
            "main_minus_alternative": deltas,
            "best_available": best,
            "all_comparators": len(references) == len(COMPARATORS),
        }
    return pairs


def transport(main: Scores, d: Design) -> dict[str, Any]:
    result = {}
    if "silent" in main.values and main.values["silent"].distinct:
        for group in ("internal", "external"):
            if group in main.values and main.values[group].distinct:
                result[group + "_minus_silent"] = difference(
                    main.values[group], main.values["silent"], False, d
                )
    return result


def prespecified_success(main: Scores, pairs: dict[str, Any]) -> dict[str, Any]:
    review: dict[str, Any] = {}
    for group in ("external", "silent"):
        if group not in pairs:
            review[group] = {"criterion": None}
            continue
        info = pairs[group]
        key = info["best_available"]
        auc = main.values[group].auc()
        change = info["main_minus_alternative"][key] if key else None
        valid = info["all_comparators"] and change is not None
        positive = change["difference"] > 0 if change else None
        review[group] = {
            "auroc_at_least_085": auc >= 0.85,
            "positive_difference": positive,
            "lower_bound_positive": change["ci"][0] > 0 if change else None,
            "criterion": auc >= 0.85 and positive if valid else None,
        }
    criteria = [v["criterion"] for v in review.values()]
    return {"settings": review, "joint": all(criteria) if None not in criteria else None}


def decision_comparison(detail: dict[str, Any]) -> dict[str, Any]:
    comparison = {}
    for group in ("external", "assisted"):
        if group not in detail.get("paired", {}) or group not in detail.get("late", {}):
            continue
        primary = detail["paired"][group]["curve"]
        comparator = detail["late"][group]["curve"]
        grid = []
        for a, b in zip(primary, comparator, strict=True):
            if a["threshold"] != b["threshold"]:
                raise ValueError("Decision thresholds differ")
            grid.append(
                {
                    "threshold": a["threshold"],
                    "over_all": a["model"] - a["all"],
                    "over_late": a["model"] - b["model"],
                    "over_none": a["model"],
                }
            )
        comparison[group] = {
            "differences": grid,
            "above_all_and_late": all(v["over_all"] > 0 and v["over_late"] > 0 for v in grid),
        }
    return comparison


def adaptations(detail: dict[str, Any], d: Design) -> dict[str, Any]:
    sweep = {}
    for group in ("external", "silent"):
        points = []
        for size in d.context_sizes:
            key = "paired" if size == d.reported.context else f"k{size}"
            if group in detail.get(key, {}):
                values = detail[key][group]
                points.append({"size": size, "auroc": values["auroc"], "ci": values["ci"]})
        sweep[group] = points
    components = {}
    main = detail.get("paired", {}).get("external", {}).get("auroc")
    for key in ("paired", "unaligned", *d.memory_controls):
        if "external" in detail.get(key, {}):
            values = detail[key]["external"]
            auc = values["auroc"]
            change = auc - main if main is not None and auc is not None else None
            components[key] = {"auroc": auc, "ci": values["ci"], "delta": change}
    return {"sizes": sweep, "controls": components}


def process(cohort: Cohort, main: Scores, d: Design) -> dict[str, Any]:
    reports = {}
    for group in PROSPECTIVE:
        if group not in main.values:
            continue
        rows = cohort.select(group)
        eligible = cohort.select(group, scored=False)
        report = prospective(rows, main.values[group], main.threshold, d)
        report["incidents"] = incident_counts(eligible)
        report["eligible"] = len(eligible)
        report["scored"] = len(rows)
        report["coverage"] = len(rows) / len(eligible)
        reports[group] = report
    if all(g in reports for g in PROSPECTIVE):
        reports["assisted_minus_silent"] = contrast_periods(
            cohort.select("silent"), cohort.select("assisted"), d
        )
    return reports


def equity(cohort: Cohort, main: Scores, d: Design) -> dict[str, Any]:
    sites = {}
    strata = {}
    for group in PROSPECTIVE:
        if group not in main.values:
            continue
        rows = cohort.select(group)
        series = main.values[group]
        sites[group] = by_stratum(rows, series, main.threshold, d, sites=True)
        if group == "assisted":
            strata = by_stratum(rows, series, main.threshold, d)
    return {"sites": sites, "assisted": strata}


def summarize(cohort: Cohort, panel: AnalysisSet, d: Design) -> dict[str, Any]:
    validate_table(cohort, panel)
    main = panel.require("paired")
    detail = estimates(panel, d)
    comparisons = model_differences(panel, d)
    rank_only = {
        name: {key: discrimination(series, d) for key, series in scores.items()}
        for name, scores in panel.rank_only.items()
    }
    return {
        "accrual": cohort.summary(),
        "coverage": score_coverage(panel),
        "table1": characteristics(cohort),
        "table2": detail,
        "table3": adaptations({**detail, **rank_only}, d),
        "table4": process(cohort, main, d),
        "table5": equity(cohort, main, d),
        "paired": comparisons,
        "transport": transport(main, d),
        "decisions": decision_comparison(detail),
        "success": prespecified_success(main, comparisons),
    }
