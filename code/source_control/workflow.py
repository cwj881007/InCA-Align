from collections import Counter
from datetime import date
from typing import Any, Sequence

import numpy as np

from .accrual import Exam, flag, number
from .protocol import Design
from .statistics import (
    Flags,
    Observations,
    Vector,
    confusion,
    interval,
    median_difference,
    quartiles,
    ratio,
    wilson,
)


def duration(r: Exam, key: str) -> float | None:
    if r.audit.get(key) is None:
        return None
    value = number(r.audit[key])
    if value < 0:
        raise ValueError("Negative elapsed time")
    return value


def available(rows: Sequence[Exam], key: str) -> list[float]:
    return [v for r in rows if (v := duration(r, key)) is not None]


def decision_times(rows: list[Exam]) -> list[float]:
    return available(rows, "decision_min")


def procedure_times(rows: list[Exam]) -> list[float]:
    return [r.onset for r in rows if r.onset is not None]


def timing(rows: list[Exam]) -> dict[str, Any]:
    latency = []
    report = []
    lead = []
    for r in rows:
        series = duration(r, "series_min")
        final = duration(r, "final_report_min")
        if final is not None:
            report.append(final)
        if r.scored_at is None:
            continue
        elapsed = (r.scored_at - r.taken).total_seconds() / 60
        if series is not None:
            if series > elapsed:
                raise ValueError("Score before series completion")
            latency.append(elapsed - series)
        if final is not None:
            lead.append(final - elapsed)
    return {
        "latency_min": quartiles(latency),
        "compute_ms": quartiles(available(rows, "compute_ms")),
        "turnaround_min": quartiles(report),
        "lead_min": quartiles(lead),
        "before_final": wilson(sum(v > 0 for v in lead), len(lead)),
        "decision_min": quartiles(decision_times(rows)),
        "procedure_min": quartiles(procedure_times(rows)),
    }


def contrast_periods(silent: list[Exam], assisted: list[Exam], d: Design) -> dict[str, Any]:
    changes = {}
    for key, extract in [("decision", decision_times), ("procedure", procedure_times)]:
        before = extract(silent)
        after = extract(assisted)
        if not before or not after:
            continue
        if key == "procedure" and (
            len(before) != sum(r.label for r in silent)
            or len(after) != sum(r.label for r in assisted)
        ):
            continue
        details = median_difference(after, before, d)
        if key == "decision":
            margin = d.rolling.mcid_minutes
            details["margin_min"] = margin
            details["point_reaches_margin"] = details["difference"] <= -margin
            details["interval_reaches_margin"] = details["ci"][1] <= -margin
        changes[key] = details
    return changes


def safety(rows: list[Exam], alerts: Flags, d: Design) -> dict[str, Any]:
    missed = []
    delayed: list[Exam] = []
    late_alerts: list[Exam] = []
    for r, alert in zip(rows, alerts, strict=True):
        if r.label and not alert:
            missed.append(r)
        if r.onset is None:
            continue
        if r.onset > d.rolling.delay_hours * 60:
            (late_alerts if alert else delayed).append(r)

    def adjudication(cases: list[Exam]) -> dict[str, int]:
        counts = Counter(r.audit.get("review", "missing") for r in cases)
        if not set(counts) <= {"near_miss", "explained", "harm", "missing"}:
            raise ValueError("Unrecognized outcome review")
        return dict(counts)

    return {
        "missed": wilson(len(missed), sum(r.label for r in rows)),
        "missing_procedure_times": sum(r.label == 1 and r.onset is None for r in rows),
        "delayed_missed": len(delayed) if all(r.onset is not None for r in missed) else None,
        "delayed_alerted": (
            len(late_alerts)
            if all(r.onset is not None for r, a in zip(rows, alerts, strict=True) if a and r.label)
            else None
        ),
        "delay_reviews": adjudication(delayed),
        "all_miss_reviews": adjudication(missed),
    }


def ack_flags(rows: list[Exam], alerts: Flags, d: Design) -> Flags:
    flags = []
    for r, alert in zip(rows, alerts, strict=True):
        minutes = duration(r, "ack_min")
        flags.append(
            bool(alert and minutes is not None and minutes <= d.rolling.acknowledgement_minutes)
        )
    return np.asarray(flags, dtype=bool)


def acknowledged(rows: list[Exam], alerts: Flags, d: Design) -> dict[str, Any]:
    selected = [r for r, a in zip(rows, alerts, strict=True) if a]
    ack = ack_flags(rows, alerts, d)
    response = available(selected, "ack_min")
    known = sum("ack_min" in r.audit for r in selected)
    changes = [flag(r.audit["changed"]) for r in selected if "changed" in r.audit]
    quick = [r for r, ok in zip(rows, ack, strict=True) if ok]
    routine = [r for r, a in zip(rows, alerts, strict=True) if not a]
    return {
        "alerts": len(selected),
        "within_limit": wilson(int(ack.sum()), known),
        "unknown": len(selected) - known,
        "never": known - len(response),
        "response_min": quartiles(response),
        "management_change": wilson(sum(changes), len(changes)),
        "decision_ack_min": quartiles(decision_times(quick)),
        "decision_routine_min": quartiles(decision_times(routine)),
    }


def costs(rows: list[Exam], alerts: Flags) -> dict[str, Any]:
    flagged = [r for r, on in zip(rows, alerts, strict=True) if on]
    minutes = available(flagged, "review_min")
    personnel = available(flagged, "review_usd")
    computing = available(rows, "compute_usd")
    complete = len(personnel) == len(flagged)
    return {
        "review_min": quartiles(minutes),
        "observed_person_hours": sum(minutes) / 60 if minutes else None,
        "review_cost_count": len(personnel),
        "recorded_integration_usd": (
            sum(available(rows, "integration_usd"))
            if any("integration_usd" in r.audit for r in rows)
            else None
        ),
        "usd_per_alert": ratio_float(personnel),
        "review_usd_per100": 100 * sum(personnel) / len(rows) if complete else None,
        "compute_cost_count": len(computing),
        "compute_usd_per_exam": ratio_float(computing),
    }


def ratio_float(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def sensitivity_gain(team: Flags, single: Flags, y: Vector, d: Design) -> dict[str, Any]:
    event = y == 1
    diff = team[event].astype(int) - single[event].astype(int)
    if not len(diff):
        return {"difference": None, "ci": None}
    rng = np.random.default_rng(d.engineering.seed)
    counts = np.bincount(diff + 1, minlength=3)
    draws = rng.multinomial(len(diff), counts / len(diff), size=d.reported.auc_draws)
    return {
        "difference": float(np.mean(diff)),
        "ci": interval((draws[:, 2] - draws[:, 0]) / len(diff)),
        "additional": int(counts[2]),
        "lost": int(counts[0]),
    }


def team_arms(rows: list[Exam], data: Observations, threshold: float, d: Design) -> dict[str, Any]:
    model = data.flags(threshold)
    if any(
        "clinician" not in r.audit or (alert and "ack_min" not in r.audit)
        for r, alert in zip(rows, model, strict=True)
    ):
        return {"unavailable": "Incomplete clinician or acknowledgement fields"}
    clinician = np.array([flag(r.audit["clinician"]) for r in rows])
    team = clinician | ack_flags(rows, model, d)
    return {
        "clinician": confusion(data.y, clinician),
        "model": confusion(data.y, model),
        "team": confusion(data.y, team),
        "vs_model": sensitivity_gain(team, model, data.y, d),
        "vs_clinician": sensitivity_gain(team, clinician, data.y, d),
    }


def monitoring(rows: list[Exam], data: Observations, threshold: float, d: Design) -> dict[str, Any]:
    origin = date(2025, 7, 1)
    protocol = d.rolling
    offsets = np.array([(r.taken.date() - origin).days // protocol.days for r in rows])
    if np.any(offsets < 0):
        raise ValueError("Monitoring only applies to the assisted period")
    blocks: list[dict[str, Any]] = []
    for index in range(protocol.blocks):
        use = np.flatnonzero(offsets == index)
        if not len(use):
            blocks.append({"block": index + 1, "n": 0})
            continue
        local = data.subset(use)
        alerts = local.flags(threshold)
        ppv = ratio(int(local.y[alerts].sum()), int(alerts.sum()))
        auc = local.auc() if local.distinct else None
        breach = (auc is not None and auc < protocol.auroc_floor) or (
            ppv is not None and ppv < protocol.ppv_floor
        )
        trigger = breach if breach or (auc is not None and ppv is not None) else None
        responses = acknowledged([rows[i] for i in use], alerts, d)
        blocks.append(
            {
                "block": index + 1,
                "n": len(use),
                "auroc": auc,
                "ppv": ppv,
                "breach": trigger,
                "ack": responses["within_limit"]["rate"],
                "ack_min": responses["response_min"]["median"],
            }
        )
    return {"blocks": blocks, "outside_six_blocks": int(sum(offsets >= protocol.blocks))}


def incident_counts(rows: list[Exam]) -> dict[str, Any]:
    result = {}
    for name in ("duplicate", "linkage_error", "ignored", "override", "missing_feed"):
        known = [flag(r.audit[name]) for r in rows if name in r.audit]
        result[name] = {"recorded": len(known), "count": sum(known) if known else None}
    return result


def prospective(
    rows: list[Exam], data: Observations, threshold: float, d: Design
) -> dict[str, Any]:
    flags = data.flags(threshold)
    report = {"timing": timing(rows), "safety": safety(rows, flags, d)}
    if rows[0].phase == "assisted":
        report["responses"] = acknowledged(rows, flags, d)
        report["arms"] = team_arms(rows, data, threshold, d)
        report["monitoring"] = monitoring(rows, data, threshold, d)
        report["cost"] = costs(rows, flags)
    return report
