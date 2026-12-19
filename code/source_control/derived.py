import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from .accrual import (
    EVALUATIONS,
    PROSPECTIVE,
    Cohort,
    Exam,
    check_codes,
    flag,
    number,
    period,
    timestamp,
)
from .comparisons import AnalysisSet, join_scores
from .protocol import Design
from .records import table_rows


def elapsed_fields(
    row: dict[str, Any], taken: datetime, scored_at: datetime | None
) -> tuple[dict[str, Any], float | None]:
    values = dict(row.get("audit", {}))
    if "procedure_min" in values:
        raise ValueError("Use procedure_min at examination level")
    if row.get("procedure_min") is not None:
        values["procedure_min"] = number(row["procedure_min"])
    for event in ("series", "final_report", "decision", "procedure", "ack"):
        clock = event + "_at"
        if clock not in row:
            continue
        minutes = event + "_min"
        if event == "ack" and row[clock] is None:
            if values.get(minutes) is not None:
                raise ValueError("Conflicting acknowledgement records")
            values[minutes] = None
            continue
        origin = scored_at if event == "ack" else taken
        if origin is None:
            raise ValueError("Acknowledgement needs an observed score time")
        delta = (timestamp(row[clock]) - origin).total_seconds() / 60
        if delta < 0:
            raise ValueError("Timestamp precedes the observation origin")
        if minutes in values and not math.isclose(number(values[minutes]), delta, abs_tol=1e-6):
            raise ValueError("Timestamp and recorded duration disagree")
        values[minutes] = delta
    onset = values.pop("procedure_min", None)
    return values, onset


def derived_exam(row: dict[str, Any]) -> Exam:
    check_codes(row)
    if any(name in row for name in ("report", "volume", "reviews", "procedures")):
        raise ValueError("Use the raw cohort reader for source inputs")
    taken = timestamp(row["taken"])
    scored_at = timestamp(row["scored_at"]) if row.get("scored_at") else None
    group = row["partition"]
    if group not in {*EVALUATIONS, "derivation", "fit", "validation", "bank"}:
        raise ValueError("Unrecognised analysis stratum")
    expected = group if group in PROSPECTIVE else "retrospective"
    if period(taken) != expected:
        raise ValueError("Study interval does not match the assigned period")
    if group in {"bank", "external"} and row["site"] != "C":
        raise ValueError("Site C stratum required")
    if group in {"derivation", "fit", "validation", "internal"} and row["site"] == "C":
        raise ValueError("Site C cannot supply development rows")
    if number(row["age"]) < 18:
        raise ValueError("Age inconsistent with eligibility")
    words = row.get("report_words")
    if words is not None and (type(words) is not int or words < 0):
        raise ValueError("Word count must be a nonnegative integer")
    if "scored" not in row and words is None:
        raise ValueError("Indicate report availability with scored or report_words")
    scored = flag(row["scored"]) if "scored" in row else bool(words)
    if words is not None and bool(words) != scored:
        raise ValueError("Discrepant report length and scoring flag")
    if group not in PROSPECTIVE and not scored:
        raise ValueError("Retrospective cohort requires linked reports")
    if not scored and scored_at is not None:
        raise ValueError("An abstention cannot have a score timestamp")
    if scored_at is not None and scored_at < taken:
        raise ValueError("Invalid score timing")
    positive = flag(row["event"])
    audit, onset = elapsed_fields(row, taken, scored_at)
    if onset is not None and (not positive or not 0 < onset <= 1440):
        raise ValueError("Event and 24 hour procedure time disagree")
    return Exam(
        key=row["key"],
        person=row["person"],
        site=row["site"],
        taken=taken,
        scored_at=scored_at,
        released=None,
        report="",
        volume=None,
        spacing=None,
        onset=onset,
        age=number(row["age"]),
        clinical=row.get("clinical", {}),
        audit=audit,
        recorded_event=positive,
        recorded_scored=scored,
        partition=group,
        recorded_words=words,
    )


def extract_table(
    path: Path, columns: Path | None = None
) -> tuple[Cohort, dict[str, dict[str, float]]]:
    groups: dict[str, list[Exam]] = defaultdict(list)
    seen = set()
    people: dict[str, str] = {}
    scores: dict[str, dict[str, float]] = {}
    for i, entry in enumerate(table_rows(path, columns), 1):
        try:
            exam = derived_exam(entry)
        except KeyError:
            raise ValueError(f"Missing examination field on record {i}") from None
        if exam.key in seen:
            raise ValueError("Repeated derived row")
        seen.add(exam.key)
        if exam.partition not in PROSPECTIVE:
            stratum = "external" if exam.partition == "bank" else exam.partition
            if people.setdefault(exam.person, stratum) != stratum:
                raise ValueError("Patient leakage between analysis partitions")
        groups[exam.partition].append(exam)
        panel = entry.get("probabilities", {})
        if panel:
            if exam.partition not in EVALUATIONS or not exam.scored:
                raise ValueError("Score supplied for an ineligible analysis row")
            values = {k: number(v) for k, v in panel.items()}
            if any(not 0 <= v <= 1 for v in values.values()):
                raise ValueError("Probability outside the unit interval")
            scores[exam.key] = values
    if not groups:
        raise ValueError("Empty study table")
    if "derivation" in groups and ({"fit", "validation"} & groups.keys()):
        raise ValueError("Mixed derivation and inner assignments")
    for rows in groups.values():
        rows.sort(key=lambda r: (r.taken, r.key))
    return Cohort(dict(groups), Counter(), "derived"), scores


def read_derived(path: Path, d: Design, columns: Path | None = None) -> tuple[Cohort, AnalysisSet]:
    cohort, scores = extract_table(path, columns)
    if not cohort.groups.get("internal"):
        raise ValueError("Internal examinations required to lock thresholds")
    return cohort, join_scores(scores, cohort, d)
