import csv
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .accrual import number
from .confidentiality import (
    BOOLEAN_FIELDS,
    COLUMNS,
    TEXT_FIELDS,
    examination_lines,
    study_fields,
    unique_fields,
)


def mapping(path: Path | None, headers: list[str]) -> dict[str, str]:
    if len(set(headers)) != len(headers) or any(not name.strip() for name in headers):
        raise ValueError("Empty or duplicate table header")
    if path is None:
        result = {name: name for name in headers}
    else:
        result = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_fields)
        if not isinstance(result, dict) or not all(isinstance(v, str) for v in result.values()):
            raise ValueError("Expected canonical field to column name mapping")
        if len(set(result.values())) != len(result):
            raise ValueError("One source column cannot serve two study fields")
        if set(result.values()) - set(headers):
            raise ValueError("Mapped column missing from examination table")
    if any(key not in COLUMNS and not key.startswith("probabilities.") for key in result):
        raise ValueError("Unrecognized column. Supply an explicit selection with --columns")
    required = {"key", "person", "site", "partition", "deidentified", "taken", "event", "age"}
    if not required <= set(result) or not {"report_words", "scored"} & set(result):
        raise ValueError("Missing study identifiers, timing, eligibility or outcome fields")
    return result


def parse_cell(field: str, value: str) -> str | float | int | bool | None:
    if field in {"audit.ack_min", "ack_at"} and value.lower() == "never":
        return None
    if field in TEXT_FIELDS:
        return value
    if field in BOOLEAN_FIELDS:
        if value.lower() not in {"true", "false", "0", "1"}:
            raise ValueError("Expected Boolean or zero/one")
        return value.lower() in {"true", "1"}
    if field == "report_words":
        return int(value)
    return number(float(value))


def unpack(row: dict[str, str], columns: dict[str, str], line: int) -> dict[str, Any]:
    entry: dict[str, Any] = {"clinical": {}, "audit": {}, "probabilities": {}}
    for field, source in columns.items():
        text = row[source].strip()
        if not text:
            continue
        try:
            value = parse_cell(field, text)
        except (ValueError, OverflowError):
            raise ValueError(f"Invalid measurement on row {line}") from None
        group, dot, name = field.partition(".")
        if dot:
            entry[group][name] = value
        else:
            entry[group] = value
    return entry


def table_rows(path: Path, columns: Path | None = None) -> Iterator[dict[str, Any]]:
    suffix = path.suffix.lower()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        if suffix in {".csv", ".tsv"}:
            reader = csv.DictReader(
                stream, delimiter="," if suffix == ".csv" else "\t", strict=True
            )
            names = mapping(columns, list(reader.fieldnames or []))
            for row in reader:
                if None in row or None in row.values():
                    raise ValueError(f"Column count mismatch at row {reader.line_num}")
                fields = unpack(row, names, reader.line_num)
                study_fields(fields, paired=False)
                yield fields
        else:
            if columns is not None:
                raise ValueError("Column mapping is for delimited tables")
            yield from examination_lines(stream, paired=False)
