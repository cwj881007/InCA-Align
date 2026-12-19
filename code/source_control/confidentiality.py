import json
import math
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

TEXT_FIELDS = {
    "key",
    "person",
    "site",
    "partition",
    "taken",
    "scored_at",
    "clinical.sex",
    "audit.review",
    "series_at",
    "final_report_at",
    "decision_at",
    "procedure_at",
    "ack_at",
}
BOOLEAN_FIELDS = {
    "event",
    "scored",
    "deidentified",
    "clinical.ventilation",
    "clinical.aki",
    "clinical.immunosuppression",
    "clinical.surgery",
    "clinical.malignancy",
    "audit.clinician",
    "audit.changed",
    "audit.duplicate",
    "audit.linkage_error",
    "audit.ignored",
    "audit.override",
    "audit.missing_feed",
}
NUMERIC_FIELDS = {
    "age",
    "procedure_min",
    "clinical.sofa",
    "clinical.lactate",
    "clinical.norepinephrine",
    "clinical.icu_days",
    "clinical.qsofa",
    "clinical.deprivation",
    "audit.series_min",
    "audit.compute_ms",
    "audit.final_report_min",
    "audit.decision_min",
    "audit.ack_min",
    "audit.review_min",
    "audit.review_usd",
    "audit.compute_usd",
    "audit.integration_usd",
}
COLUMNS = TEXT_FIELDS | BOOLEAN_FIELDS | NUMERIC_FIELDS | {"report_words"}
SOURCE_COLUMNS = {
    "icu",
    "sepsis3_shock",
    "pressor_hours",
    "contrast",
    "trauma",
    "region",
    "phase",
    "volume",
    "spacing_xyz",
    "report",
    "linked",
    "released",
    "followup_hours",
    "procedures",
    "reviews",
}
CORE_COLUMNS = {
    "key",
    "person",
    "site",
    "age",
    "deidentified",
    "partition",
    "taken",
    "scored_at",
    "clinical",
    "audit",
}
MEASURED_COLUMNS = {field for field in COLUMNS if "." not in field} | {"probabilities"}

CONTACT = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|(?:https?|file)://", re.I)
RECORD_NUMBER = re.compile(
    r"\b(?:MRN|patient\s+(?:id|number)|medical\s+record\s+number|date\s+of\s+birth|DOB)"
    r"\s*[:=#]\s*[A-Za-z0-9]",
    re.I,
)
PHONE = re.compile(r"(?i)\b(?:phone|mobile|fax|tel)\s*[:=]\s*\+?[\d ()-]{7,}")
ESCAPE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u202a-\u202e\u2066-\u2069]")
PROHIBITED_EXPORT_FIELDS = {
    "key",
    "person",
    "patient_id",
    "patient_name",
    "report_text",
    "volume",
    "source_file",
    "taken",
    "released",
    "linked",
    "scored_at",
    "series_at",
    "decision_at",
    "ack_at",
    "procedure_at",
    "final_report_at",
    "accession",
    "mrn",
    "email",
    "phone",
    "address",
}
CLOCK = re.compile(r"\b\d{4}-\d\d-\d\d[ T]\d{2}:\d{2}")


def unique_fields(fields: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(fields)
    if len(obj) != len(fields):
        raise ValueError("Duplicate field in object")
    return obj


def reject_contacts(value: str) -> None:
    if (
        ESCAPE.search(value)
        or CONTACT.search(value)
        or RECORD_NUMBER.search(value)
        or PHONE.search(value)
    ):
        raise ValueError("Remove identifying or contact information before import")


def check_code(value: Any) -> None:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError("Use a nonempty de-identified study code")
    if any(c.isspace() or c in "/\\@" for c in value):
        raise ValueError("Use an opaque code without whitespace or path components")
    reject_contacts(value)


def check_measurements(group: str, fields: Any) -> None:
    if not isinstance(fields, dict):
        raise ValueError("Measurements must be a nested object")
    for key, value in fields.items():
        field = group + "." + key
        if field not in COLUMNS:
            raise ValueError("Unexpected field in the examination measurements")
        if value is None:
            continue
        if field in BOOLEAN_FIELDS:
            if type(value) is not bool:
                raise ValueError("Invalid Boolean observation")
        elif field in NUMERIC_FIELDS:
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("Invalid numerical observation")
        elif field == "clinical.sex":
            if value not in ("M", "F"):
                raise ValueError("Unexpected sex category")
        elif field == "audit.review":
            if value not in ("near_miss", "explained", "harm"):
                raise ValueError("Use the predefined review categories")


def study_fields(entry: dict[str, Any], paired: bool) -> None:
    allowed = CORE_COLUMNS | (SOURCE_COLUMNS if paired else MEASURED_COLUMNS)
    if set(entry) - allowed:
        raise ValueError("Remove unrelated columns from the examination record")
    for block in ("clinical", "audit"):
        if block in entry:
            check_measurements(block, entry[block])
    if not paired:
        panel = entry.get("probabilities", {})
        if not isinstance(panel, dict):
            raise ValueError("Expected an object of calibrated probabilities")
        return
    report = entry.get("report", "")
    if not isinstance(report, str):
        raise ValueError("Invalid report content")
    reject_contacts(report)
    if entry.get("volume"):
        name = entry["volume"]
        if not isinstance(name, str) or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Series location must stay inside study storage")
        reject_contacts(name)
    procedures = entry.get("procedures", [])
    if not isinstance(procedures, list):
        raise ValueError("Expected a collection of procedures")
    for item in procedures:
        if not isinstance(item, dict) or set(item) != {"kind", "minutes"}:
            raise ValueError("Provide only the procedure category and elapsed minutes")


def examination_lines(lines: Iterator[str], paired: bool) -> Iterator[dict[str, Any]]:
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            entry = json.loads(line, object_pairs_hook=unique_fields)
            if not isinstance(entry, dict):
                raise ValueError("Expected one examination object per line")
            study_fields(entry, paired)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"Invalid or disallowed examination fields on line {n}") from None
        yield entry


def aggregate_only(content: Any) -> None:
    if isinstance(content, dict):
        for name, value in content.items():
            if not isinstance(name, str) or name.lower() in PROHIBITED_EXPORT_FIELDS:
                raise ValueError("Record-level fields cannot enter aggregate outputs")
            reject_contacts(name)
            if CLOCK.search(name):
                raise ValueError("Unexpected time in aggregate field")
            aggregate_only(value)
    elif isinstance(content, (tuple, list)):
        for item in content:
            aggregate_only(item)
    elif isinstance(content, str):
        reject_contacts(content)
        if CLOCK.search(content):
            raise ValueError("Acquisition timestamps cannot enter aggregate outputs")
        if Path(content).is_absolute() or re.search(r"\b[A-Za-z]:[\\/]", content):
            raise ValueError("Local path in aggregate output")
