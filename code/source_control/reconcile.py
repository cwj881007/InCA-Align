import math
from itertools import pairwise
from typing import Any, Iterable

Row = dict[str, Any]


def close(actual: float, expected: float, field: str) -> None:
    if not math.isclose(actual, expected, rel_tol=1e-8, abs_tol=1e-10):
        raise ValueError(f"Aggregate discrepancy in {field}")


def check_rate(rate: Row, success: int, total: int) -> None:
    if rate["numerator"] != success or rate["denominator"] != total:
        raise ValueError("Inconsistent binomial counts")
    if total == 0:
        if rate["rate"] is not None or rate["ci"] is not None:
            raise ValueError("Nonempty rate without a denominator")
        return
    close(rate["rate"] * total, success, "rate")
    lower, upper = rate["ci"]
    if not 0 <= lower <= rate["rate"] + 1e-12 or not rate["rate"] - 1e-12 <= upper <= 1:
        raise ValueError("Binomial interval excludes its estimate")


def check_operating(counts: Row, n: int, events: int) -> None:
    tp, fp, fn, tn = [counts[k] for k in ("tp", "fp", "fn", "tn")]
    cells = (tp, fp, fn, tn)
    if any(type(n) is not int or n < 0 for n in cells):
        raise ValueError("Invalid confusion cell")
    if sum(cells) != n or tp + fn != events:
        raise ValueError("Confusion table does not preserve event totals")
    if tp + fp != counts["alerts"]:
        raise ValueError("Flag count mismatch")
    close(counts["per100"] * n, 100 * counts["alerts"], "alert burden")
    check_rate(counts["sensitivity"], tp, events)
    check_rate(counts["specificity"], tn, n - events)
    check_rate(counts["ppv"], tp, counts["alerts"])
    check_rate(counts["npv"], tn, n - counts["alerts"])


def check_roc(row: Row) -> None:
    if row["auroc"] is None:
        if row["events"] not in (0, row["n"]):
            raise ValueError("Missing discrimination with both classes")
        return
    roc = row["roc"]
    points = list(zip(roc["fpr"], roc["tpr"], strict=True))
    if points[0] != (0, 0) or points[-1] != (1, 1):
        raise ValueError("Incomplete ROC curve")
    area = 0.0
    for (x0, y0), (x1, y1) in pairwise(points):
        if x1 < x0 or y1 < y0:
            raise ValueError("Non-monotone ROC")
        area += (x1 - x0) * (y1 + y0) / 2
    close(area, row["auroc"], "ROC area")
    lower, upper = row["ci"]
    if not 0 <= lower <= upper <= 1:
        raise ValueError("Invalid AUROC interval")


def check_quintiles(calibration: Row, n: int, events: int) -> None:
    groups = calibration["quintiles"]
    if sum(group["n"] for group in groups) != n:
        raise ValueError("Quintiles omit observations")
    observed = sum(group["n"] * group["observed"] for group in groups)
    expected = sum(group["n"] * group["predicted"] for group in groups)
    close(observed, events, "quintile events")
    close(observed - expected, n * calibration["observed_minus_predicted"], "calibration error")
    if any(a["predicted"] > b["predicted"] + 1e-12 for a, b in pairwise(groups)):
        raise ValueError("Quintiles out of order")
    if not 0 <= calibration["brier"] <= 1:
        raise ValueError("Squared probability error outside unit interval")


def check_utility(row: Row) -> None:
    n = row["n"]
    events = row["events"]
    threshold = row["threshold"]
    if threshold < 1:
        expected = row["operating"]["tp"] - row["operating"]["alerts"] * threshold
        benefit = row["net_benefit"]
        close(benefit["threshold"], threshold, "operating threshold")
        close(benefit["model"] * n * (1 - threshold), expected, "operating utility")
    for point in row["curve"]:
        t = point["threshold"]
        close(point["all"] * (1 - t), events / n - t, "treat all utility")
        if point["model"] > events / n + 1e-10:
            raise ValueError("Net benefit exceeds perfect classification")


def check_models(tables: Row) -> None:
    populations = tables["table1"]
    for panel in tables["table2"].values():
        threshold = panel["internal"]["threshold"]
        for setting, row in panel.items():
            cohort = populations[setting]
            if row["n"] != cohort["scored"] or row["events"] != cohort["events"]:
                raise ValueError("Model evaluation uses the wrong population")
            if row["threshold"] != threshold:
                raise ValueError("Threshold changed outside the internal split")
            check_operating(row["operating"], row["n"], row["events"])
            check_roc(row)
            check_quintiles(row["calibration"], row["n"], row["events"])
            check_utility(row)


def check_partition(parts: Iterable[Row], reference: Row) -> None:
    active = [row for row in parts if row["n"]]
    for attr in ("n", "events"):
        if sum(r[attr] for r in active) != reference[attr]:
            raise ValueError("Subgroup totals disagree with period")
    for attr in ("tp", "fp", "fn", "tn"):
        if sum(r[attr] for r in active) != reference["operating"][attr]:
            raise ValueError("Subgroup outcomes disagree with period")


def check_sites(tables: Row) -> None:
    paired = tables["table2"]["paired"]
    for group, sites in tables["table5"]["sites"].items():
        check_partition(sites.values(), paired[group])
    strata = tables["table5"]["assisted"]
    if not strata:
        return
    complete = paired["assisted"]
    for row in strata.values():
        if row["n"]:
            check_operating(row, row["n"], row["events"])
    for pair in (
        ("Female", "Male"),
        ("Age <65", "Age ≥65"),
        ("SOFA <9", "SOFA ≥9"),
        ("Lactate <4", "Lactate ≥4"),
        ("AKI", "No AKI"),
    ):
        if all(strata[name]["n"] is None for name in pair):
            continue
        check_partition((strata[name] for name in pair), complete)


def check_periods(tables: Row) -> None:
    for group in ("silent", "assisted"):
        if group not in tables["table4"]:
            continue
        process = tables["table4"][group]
        estimate = tables["table2"]["paired"][group]
        totals = estimate["operating"]
        n = estimate["n"]
        events = estimate["events"]
        close(process["eligible"] * process["coverage"], n, "coverage")
        check_rate(process["safety"]["missed"], totals["fn"], events)
        if (
            process["timing"]["procedure_min"]["n"] + process["safety"]["missing_procedure_times"]
            != events
        ):
            raise ValueError("Procedure denominator differs from event count")
        if group == "silent":
            continue
        monitor = process["monitoring"]
        observed = sum(b["n"] for b in monitor["blocks"])
        if observed + monitor["outside_six_blocks"] != n:
            raise ValueError("Monitoring blocks lose examinations")
        ack = process["responses"]
        if ack["alerts"] != totals["alerts"]:
            raise ValueError("Acknowledgement denominator differs from flags")
        if ack["never"] + ack["unknown"] + ack["response_min"]["n"] != ack["alerts"]:
            raise ValueError("Incomplete acknowledgement accounting")
        arms = process["arms"]
        if "team" in arms:
            for arm in ("clinician", "model", "team"):
                check_operating(arms[arm], n, events)
            if events:
                for arm in ("clinician", "model"):
                    gain = arms["vs_" + arm]
                    actual = arms["team"]["tp"] - arms[arm]["tp"]
                    if actual != gain["additional"] - gain["lost"]:
                        raise ValueError("Discordant arm counts inconsistent")
                    close(actual, events * gain["difference"], "sensitivity gain")


def check_comparisons(tables: Row) -> None:
    models = tables["table2"]
    for group, comparison in tables["paired"].items():
        main = models["paired"][group]["auroc"]
        for alternative, diff in comparison["main_minus_alternative"].items():
            other = models[alternative][group]["auroc"]
            close(other + diff["difference"], main, "paired AUROC")
    for label, change in tables["transport"].items():
        name = label.removesuffix("_minus_silent")
        lhs = models["paired"][name]["auroc"]
        rhs = models["paired"]["silent"]["auroc"]
        close(rhs + change["difference"], lhs, "transported AUROC")


def reconcile(tables: Row) -> None:
    check_models(tables)
    check_sites(tables)
    check_periods(tables)
    check_comparisons(tables)
