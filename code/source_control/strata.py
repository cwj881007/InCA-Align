from typing import Any, Callable

import numpy as np

from .accrual import DERIVATION, EVALUATIONS, Cohort, Exam, flag, number
from .protocol import Design
from .statistics import Observations, confusion, discrimination, quartiles, ratio


def continuous(values: list[float]) -> dict[str, Any]:
    return {
        "mean": float(np.mean(values)) if values else None,
        "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
        "n": len(values),
    }


def clinical_value(r: Exam, field: str) -> float:
    return number(r.clinical[field])


def sex(r: Exam) -> str:
    value = str(r.clinical["sex"])
    if value not in {"F", "M"}:
        raise ValueError("Unknown study stratum for sex")
    return value


def baseline(rows: list[Exam]) -> dict[str, Any]:
    linked = [r for r in rows if r.scored]
    known_sex = [sex(r) for r in rows if r.clinical.get("sex") is not None]
    available = {"sex": len(known_sex)}
    result: dict[str, Any] = {
        "eligible": len(rows),
        "patients": len({r.person for r in rows}),
        "scored": len(linked),
        "coverage": len(linked) / len(rows),
        "events": sum(r.label for r in linked),
        "prevalence_scored": ratio(sum(r.label for r in linked), len(linked)),
        "prevalence_eligible": sum(r.label for r in rows) / len(rows),
        "age": continuous([r.age for r in rows]),
        "male": ratio(known_sex.count("M"), len(known_sex)),
        "binary_denominators": available,
        "sofa": continuous(
            [clinical_value(r, "sofa") for r in rows if r.clinical.get("sofa") is not None]
        ),
        "night": sum(r.night for r in rows) / len(rows),
        "words": quartiles([n for r in linked if (n := r.words) is not None]),
    }
    for variable in ("lactate", "icu_days", "norepinephrine"):
        result[variable] = quartiles(
            [clinical_value(r, variable) for r in rows if r.clinical.get(variable) is not None]
        )
    for variable in ("aki", "immunosuppression", "surgery", "malignancy", "ventilation"):
        binary = [flag(r.clinical[variable]) for r in rows if r.clinical.get(variable) is not None]
        available[variable] = len(binary)
        result[variable] = ratio(sum(binary), len(binary))
    return result


def characteristics(cohort: Cohort) -> dict[str, Any]:
    groups = {"derivation": cohort.select("derivation", *DERIVATION)}
    for name in EVALUATIONS:
        groups[name] = cohort.select(name, scored=False)
    return {name: baseline(rows) for name, rows in groups.items() if rows}


def prespecified() -> dict[str, Callable[[Exam], bool]]:
    return {
        "All": lambda r: True,
        "Female": lambda r: sex(r) == "F",
        "Male": lambda r: sex(r) == "M",
        "Age <65": lambda r: r.age < 65,
        "Age ≥65": lambda r: r.age >= 65,
        "SOFA <9": lambda r: clinical_value(r, "sofa") < 9,
        "SOFA ≥9": lambda r: clinical_value(r, "sofa") >= 9,
        "Lactate <4": lambda r: clinical_value(r, "lactate") < 4,
        "Lactate ≥4": lambda r: clinical_value(r, "lactate") >= 4,
        "AKI": lambda r: flag(r.clinical["aki"]),
        "No AKI": lambda r: not flag(r.clinical["aki"]),
        "Immunosuppression": lambda r: flag(r.clinical["immunosuppression"]),
        "Prior surgery": lambda r: flag(r.clinical["surgery"]),
        "Night CT": lambda r: r.night,
        "Deprivation Q1": lambda r: clinical_value(r, "deprivation") == 1,
        "Deprivation Q5": lambda r: clinical_value(r, "deprivation") == 5,
    }


def by_stratum(
    rows: list[Exam], data: Observations, threshold: float, d: Design, sites: bool = False
) -> dict[str, Any]:
    if len(rows) != len(data.y):
        raise ValueError("Inconsistent cohort length")
    if sites:
        memberships = {s: [i for i, r in enumerate(rows) if r.site == s] for s in ("A", "B", "C")}
    else:
        needs = {
            "sex": ("Female", "Male"),
            "sofa": ("SOFA <9", "SOFA ≥9"),
            "lactate": ("Lactate <4", "Lactate ≥4"),
            "aki": ("AKI", "No AKI"),
            "immunosuppression": ("Immunosuppression",),
            "surgery": ("Prior surgery",),
            "deprivation": ("Deprivation Q1", "Deprivation Q5"),
        }
        unavailable = {
            name
            for key, names in needs.items()
            if any(r.clinical.get(key) is None for r in rows)
            for name in names
        }
        memberships = {
            name: [i for i, r in enumerate(rows) if check(r)]
            for name, check in prespecified().items()
            if name not in unavailable
        }
    report: dict[str, Any] = {}
    if not sites:
        for label in sorted(unavailable):
            report[label] = {"n": None, "auroc": None, "ci": None, "status": "BLOCKED"}
    for name, idx in memberships.items():
        if idx:
            group = data.subset(np.array(idx))
            details = discrimination(group, d)
            details.update(confusion(group.y, group.flags(threshold)))
            report[name] = details
        else:
            report[name] = {"n": 0, "auroc": None, "ci": None}
    return report
