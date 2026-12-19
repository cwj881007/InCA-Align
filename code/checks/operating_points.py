import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scipy.stats import binomtest

from checks.read_published import compare, page
from source_control.statistics import wilson


def line_values(text: str, prefix: str, count: int) -> list[float]:
    selected = [line for line in text.splitlines() if line.startswith(prefix)]
    if len(selected) != 1:
        raise ValueError("Ambiguous performance row")
    cells = re.findall(r"\d+(?:\.\d+)?", selected[0].removeprefix(prefix))
    if len(cells) != count:
        raise ValueError("Unexpected number of prospective estimates")
    return [float(x) for x in cells]


def nearest_tenth(observed: float, reported: float) -> bool:
    return abs(observed - reported) <= 0.05 + 1e-10


def integers(total: int, percent: float) -> list[int]:
    if total <= 0 or not 0 <= percent <= 100:
        raise ValueError("Invalid percentage denominator or estimate")
    start = max(0, math.floor((percent - 0.05) * total / 100))
    stop = min(total, math.ceil((percent + 0.05) * total / 100))
    return [n for n in range(start, stop + 1) if nearest_tenth(100 * n / total, percent)]


@dataclass(frozen=True)
class Cells:
    scored: int
    events: int
    flagged: int
    missed: int

    def __post_init__(self) -> None:
        if not 0 < self.events < self.scored:
            raise ValueError("Invalid event count")
        if not 0 <= self.missed <= self.events:
            raise ValueError("Invalid missed event count")
        if not 0 <= self.false_alerts <= self.scored - self.events:
            raise ValueError("Alert counts incompatible with totals")

    @property
    def detected(self) -> int:
        return self.events - self.missed

    @property
    def false_alerts(self) -> int:
        return self.flagged - self.detected

    @property
    def negative(self) -> int:
        return self.scored - self.events - self.false_alerts

    def rates(self) -> dict[str, tuple[int, int]]:
        return {
            "sensitivity": (self.detected, self.events),
            "specificity": (self.negative, self.scored - self.events),
            "ppv": (self.detected, self.flagged),
            "npv": (self.negative, self.scored - self.flagged),
            "alert_burden": (self.flagged, self.scored),
            "miss_rate": (self.missed, self.events),
        }

    def totals(self) -> tuple[int, ...]:
        return (self.scored, self.events, self.flagged, self.missed)


def period_cells(text: str) -> dict[str, Cells]:
    scored = line_values(text, "Scored examinations, n (coverage,", 4)
    events = line_values(text, "Source-control events within 24 h,", 2)
    alarms = line_values(text, "Alerts, n (per 100 examinations)", 4)
    errors = line_values(text, "Source-control events scoring", 4)
    return {
        name: Cells(int(scored[2 * i]), int(events[i]), int(alarms[2 * i]), int(errors[2 * i]))
        for i, name in enumerate(("silent", "assisted"))
    }


def expected_rates(text: str, i: int) -> dict[str, list[float]]:
    sensitivity = line_values(text, "Sensitivity, % (95% CI)", 6)
    specificity = line_values(text, "Specificity, % (95% CI)", 6)
    return {
        "sensitivity": sensitivity[i * 3 : i * 3 + 3],
        "specificity": specificity[i * 3 : i * 3 + 3],
        "ppv": [line_values(text, "Positive predictive value, %", 2)[i]],
        "npv": [line_values(text, "Negative predictive value, %", 2)[i]],
        "alert_burden": [line_values(text, "Alerts, n (per 100 examinations)", 4)[2 * i + 1]],
        "miss_rate": [line_values(text, "Source-control events scoring", 4)[2 * i + 1]],
    }


def check_wilson(numerator: int, denominator: int) -> tuple[float, float]:
    measured = wilson(numerator, denominator)
    reference = binomtest(numerator, denominator).proportion_ci(
        confidence_level=0.95, method="wilson"
    )
    if not math.isclose(measured["rate"], numerator / denominator, abs_tol=1e-12):
        raise ValueError("Binomial estimate differs")
    if any(
        not math.isclose(a, b, abs_tol=1e-12)
        for a, b in zip(measured["ci"], reference, strict=True)
    ):
        raise ValueError("Wilson interval differs from the independent implementation")
    return reference.low, reference.high


def verify_period(text: str, i: int, cells: Cells) -> dict[str, Any]:
    expected = expected_rates(text, i)
    eligible = int(line_values(text, "Eligible examinations, n", 2)[i])
    coverage = line_values(text, "Scored examinations, n (coverage,", 4)[2 * i + 1]
    mismatches = []
    comparisons = 1
    if not nearest_tenth(100 * cells.scored / eligible, coverage):
        mismatches.append("coverage")
    for name, (count, n) in cells.rates().items():
        lower, upper = check_wilson(count, n)
        displayed = expected[name]
        values = [count / n, lower, upper][: len(displayed)]
        for field, value, printed in zip(
            ("rate", "lower", "upper")[: len(values)], values, displayed, strict=True
        ):
            comparisons += 1
            if not nearest_tenth(100 * value, printed):
                mismatches.append(name + "." + field)
    return {
        "status": "FAIL" if mismatches else "PASS",
        "displayed_values": comparisons,
        "intervals_checked": len(expected),
        "discrepancies": mismatches,
    }


def stratum_candidates(line: str) -> tuple[str, list[Cells]]:
    match = re.fullmatch(
        r"(.+?)\s+(\d+)\s+(\d+)\s+([01]\.\d+)\s+\(([01]\.\d+)[–-]([01]\.\d+)\)\s+"
        r"(\d+\.\d+)\s*/\s*(\d+\.\d+)\s+(\d+\.\d+)",
        line.strip(),
    )
    if not match:
        raise ValueError("Unable to locate a Table 5 stratum")
    name = match.group(1)
    total, events = map(int, match.groups()[1:3])
    auc, lower, upper, sens, spec, burden = map(float, match.groups()[3:])
    if not 0 <= lower <= auc <= upper <= 1:
        raise ValueError("Inconsistent published discrimination interval")
    positives = integers(events, sens)
    negatives = integers(total - events, spec)
    alerts = integers(total, burden)
    solutions = []
    for tp in positives:
        for tn in negatives:
            count = total - events - tn + tp
            if count in alerts:
                solutions.append(Cells(total, events, count, events - tp))
    return name, solutions


def check_strata(text: str, complete: Cells) -> dict[str, Any]:
    section = text.split("a Sites, prospective assisted period", 1)[1]
    selected = section.split("Deprivation Q5 (most)", 1)
    last = "Deprivation Q5 (most)" + selected[1].splitlines()[0]
    entries = [
        row for row in selected[0].splitlines() if row.strip() and not row.startswith("b Subgroups")
    ]
    entries.append(last)
    rows = {}
    for entry in entries:
        name, options = stratum_candidates(entry)
        if name in rows:
            raise ValueError("Repeated stratum label")
        rows[name] = options
    unresolved = [name for name, options in rows.items() if len(options) != 1]
    partitions = [
        ("All",),
        ("Site A", "Site B", "Site C"),
        ("Female", "Male"),
        ("Age <65 y", "Age ≥65 y"),
        ("SOFA <9", "SOFA ≥9"),
        ("Lactate <4 mmol/L", "Lactate ≥4 mmol/L"),
        ("Acute kidney injury present", "Acute kidney injury absent"),
    ]
    conflicts = []
    for names in partitions:
        if any(name in unresolved for name in names):
            continue
        components = [rows[name][0].totals() for name in names]
        if tuple(map(sum, zip(*components, strict=True))) != complete.totals():
            conflicts.append(list(names))
    return {
        "status": "FAIL" if unresolved or conflicts else "PASS",
        "rows": len(rows),
        "partitions": len(partitions),
        "ambiguous_or_incompatible": unresolved,
        "discrepancies": conflicts,
    }


def verify_operating(path: Path) -> dict[str, Any]:
    compare(path)
    text = page(path, 12)
    periods = period_cells(text)
    results = {
        name: verify_period(text, i, cells) for i, (name, cells) in enumerate(periods.items())
    }
    results["assisted_strata"] = check_strata(page(path, 13), periods["assisted"])
    return {
        "status": "PASS" if all(r["status"] == "PASS" for r in results.values()) else "FAIL",
        "tables": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manuscript", type=Path)
    report = verify_operating(parser.parse_args().manuscript)
    print(json.dumps(report))
    if report["status"] != "PASS":
        raise SystemExit(1)
