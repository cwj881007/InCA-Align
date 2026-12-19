import json
from pathlib import Path
from typing import Any, Sequence

from .accrual import DERIVATION, Cohort, Exam
from .memory import Unavailable
from .protocol import save_json

Counts = dict[str, int]


def reference() -> dict[str, Any]:
    source = Path("design/accrual_reference.json")
    data: dict[str, Any] = json.loads(source.read_text(encoding="utf8"))
    return data


def published_relations(data: dict[str, Any]) -> dict[str, Any]:
    totals = data["cohorts"]
    screen = data["screening"]
    checks = {}

    def compare(name: str, reported: int, reconstructed: int) -> None:
        checks[name] = {
            "reported": reported,
            "from_components": reconstructed,
            "status": "PASS" if reported == reconstructed else "FAIL",
        }

    compare("exclusions", screen["excluded"], screen["acquisition"] + screen["report"])
    compare(
        "screening", screen["screened"], totals["retrospective"]["eligible"] + screen["excluded"]
    )
    for key in ("eligible", "patients"):
        compare(
            f"sites_ab.{key}",
            totals["sites_ab"][key],
            totals["derivation"][key] + totals["internal"][key],
        )
        compare(
            f"retrospective.{key}",
            totals["retrospective"][key],
            totals["sites_ab"][key] + totals["site_c"][key],
        )
    compare(
        "site_c.eligible",
        totals["site_c"]["eligible"],
        totals["bank"]["eligible"] + totals["external"]["eligible"],
    )
    for group in ("silent", "assisted"):
        row = totals[group]
        compare(f"{group}.eligible", row["eligible"], row["scored"] + row["abstained"])
    for item in ("events", "scored"):
        compare(
            f"assisted.{item}",
            totals["assisted"][item],
            sum(totals[f"assisted_{s}"][item] for s in "abc"),
        )
    bank_events = totals["retrospective"]["events"] - sum(
        totals[g]["events"] for g in ("derivation", "internal", "external")
    )
    if not 0 <= bank_events <= totals["bank"]["eligible"]:
        raise ValueError("Inconsistent retrospective event totals")
    return {
        "source": data["source"],
        "scope": "Published aggregates only",
        "checks": checks,
        "status": "PASS" if all(x["status"] == "PASS" for x in checks.values()) else "FAIL",
        "inferred_bank_events": bank_events,
        "prospective_rates": {
            g: {
                "coverage": totals[g]["scored"] / totals[g]["eligible"],
                "prevalence_among_scored": totals[g]["events"] / totals[g]["scored"],
            }
            for g in ("silent", "assisted")
        },
        "site_c_patients_absent_from_external": totals["site_c"]["patients"]
        - totals["external"]["patients"],
        "record_validation": "BLOCKED",
    }


def describe(rows: Sequence[Exam]) -> Counts:
    scored = [r for r in rows if r.scored]
    return {
        "patients": len({r.person for r in rows}),
        "eligible": len(rows),
        "scored": len(scored),
        "abstained": len(rows) - len(scored),
        "events": sum(r.label for r in scored),
    }


def observed(cohort: Cohort) -> dict[str, Counts]:
    derivation = cohort.select("derivation", *DERIVATION)
    internal = cohort.select("internal")
    ab = derivation + internal
    bank = cohort.select("bank")
    external = cohort.select("external")
    c = bank + external
    silent = cohort.select("silent", scored=False)
    assisted = cohort.select("assisted", scored=False)
    groups = {
        "derivation": derivation,
        "internal": internal,
        "bank": bank,
        "external": external,
        "silent": silent,
        "assisted": assisted,
    }
    for site in ("A", "B", "C"):
        groups["assisted_" + site.lower()] = [r for r in assisted if r.site == site]
    if derivation and internal:
        groups["sites_ab"] = ab
    if bank and external:
        groups["site_c"] = c
    if "sites_ab" in groups and "site_c" in groups:
        groups["retrospective"] = ab + c
    measurements = {
        group: describe(rows)
        for group, rows in groups.items()
        if rows or group.startswith("assisted_") and assisted
    }
    if "retrospective" in groups and cohort.retrospective_exclusions:
        excluded = cohort.retrospective_exclusions
        measurements["screening"] = {
            "screened": len(ab + c) + sum(excluded.values()),
            "excluded": sum(excluded.values()),
            "acquisition": excluded["acquisition"],
            "report": excluded["report"],
        }
    return measurements


def match_study(cohort: Cohort) -> dict[str, Any]:
    data = reference()
    if published_relations(data)["status"] != "PASS":
        raise ValueError("Inconsistent reference counts")
    measured = observed(cohort)
    tests: dict[str, dict[str, Any]] = {}
    for name, fields in {**data["cohorts"], "screening": data["screening"]}.items():
        actual = measured.get(name)
        differences = {}
        if actual is not None:
            differences = {
                field: actual[field] - expected
                for field, expected in fields.items()
                if actual[field] != expected
            }
        tests[name] = {
            "expected": fields,
            "observed": actual,
            "observed_minus_expected": differences,
            "status": "BLOCKED" if actual is None else "FAIL" if differences else "PASS",
        }
    required = {
        x["status"]
        for group, x in tests.items()
        if group != "screening" or x["observed"] is not None
    }
    if "FAIL" in required:
        status = "FAIL"
    elif "BLOCKED" in required or cohort.assignments == "exploratory":
        status = "BLOCKED"
    else:
        status = "PASS"
    return {
        "scope": "Count comparison only. Matching totals cannot establish record identity.",
        "status": status,
        "assignments": cohort.assignments,
        "groups": tests,
    }


def check_input(cohort: Cohort, folder: Path, require_study: bool) -> dict[str, Any]:
    checks = match_study(cohort)
    save_json(folder / "cohort_comparison.json", checks)
    if require_study and checks["status"] != "PASS":
        raise Unavailable(
            "Study counts or documented assignments could not be matched. See cohort_comparison.json"
        )
    return checks
