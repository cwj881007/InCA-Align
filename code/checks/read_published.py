import argparse
import hashlib
import json
import logging
import re
import subprocess
from pathlib import Path
from typing import Any


def page(path: Path, n: int) -> str:
    output = subprocess.run(
        ["pdftotext", "-layout", "-f", str(n), "-l", str(n), str(path.resolve()), "-"],
        check=True,
        stdout=subprocess.PIPE,
    )
    return output.stdout.decode("utf-8")


def capture(pattern: str, content: str) -> list[int]:
    match = re.search(pattern, content, re.MULTILINE)
    if not match:
        raise ValueError("Expected manuscript line was not located")
    return [int(value.replace(",", "")) for value in match.groups()]


def table_one(text: str) -> dict[str, dict[str, int]]:
    names = ("derivation", "internal", "external", "silent", "assisted")
    values: dict[str, dict[str, int]] = {name: {} for name in names}
    for field, prefix in (
        ("patients", "Patients, n"),
        ("eligible", "CT"),
        ("events", "Source-control"),
    ):
        numbers = capture("^" + prefix + 5 * r"[ \t]+([\d,]+)" + r"[ \t]*$", text)
        for group, n in zip(names, numbers, strict=True):
            values[group][field] = n
    return values


def extract(path: Path) -> dict[str, dict[str, int]]:
    overview = " ".join(page(path, 3).split())
    methods = " ".join(page(path, 17).split())
    data = table_one(page(path, 8))
    prospective = page(path, 12)
    sites = page(path, 13)
    screened, excluded, acquisition, report = capture(
        r"Of ([\d,]+) records screened, (\d+) were excluded \((\d+) for absent intravenous contrast or trauma acquisition, (\d+) without linked report",
        methods,
    )
    data["screening"] = dict(
        screened=screened, excluded=excluded, acquisition=acquisition, report=report
    )
    eligible, patients, events = capture(
        r"three sites, ([\d,]+) contrast-enhanced abdominopelvic CT examinations from ([\d,]+) patients .*?followed ([\d,]+) of the included examinations",
        overview,
    )
    data["retrospective"] = dict(patients=patients, eligible=eligible, events=events)
    for group, tag in (("sites_ab", "both in Region I"), ("site_c", "in Region II")):
        patients, eligible = capture(
            tag + r", contributed ([\d,]+) patients and ([\d,]+) examinations", overview
        )
        data[group] = dict(patients=patients, eligible=eligible)
    data["bank"] = {
        "eligible": capture(r"(\d+) examinations reserved as the site context bank", methods)[0]
    }
    volumes = capture(r"^Eligible examinations, n\s+(\d+)\s+(\d+)", prospective)
    scored = capture(r"^Scored examinations, n \(coverage,\s+(\d+) \(.+?\)\s+(\d+) \(", prospective)
    outcomes = capture(r"^Source-control events within 24 h,\s+(\d+)\s+(\d+)", prospective)
    withheld, eligible_s, visible, eligible_a = capture(
        r"\((\d+) of ([\d,]+) eligible examinations\) in the silent-mode period and [\d.]+% \((\d+) of ([\d,]+)\)",
        methods,
    )
    if volumes != [eligible_s, eligible_a]:
        raise ValueError("Methods and Table 4 denominator mismatch")
    for i, key in enumerate(("silent", "assisted")):
        if data[key]["eligible"] != volumes[i] or data[key]["events"] != outcomes[i]:
            raise ValueError("Tables 1 and 4 disagree")
        data[key].update(scored=scored[i], abstained=[withheld, visible][i])
    for site in "ABC":
        count, events = capture("^Site " + site + r"\s+(\d+)\s+(\d+)", sites)
        data["assisted_" + site.lower()] = dict(scored=count, events=events)
    return data


def compare(path: Path) -> dict[str, Any]:
    expected = json.loads(Path("design/accrual_reference.json").read_text())
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    if checksum != expected["paper_sha256"]:
        raise ValueError("Manuscript revision differs from the study reference")
    groups = extract(path)
    if groups != {**expected["cohorts"], "screening": expected["screening"]}:
        raise ValueError("Manuscript and reference counts disagree")
    return {
        "matched_fields": sum(map(len, groups.values())),
        "matched_groups": len(groups),
        "source_pages": [3, 8, 12, 13, 17],
        "status": "PASS",
    }


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("manuscript", type=Path)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.info(json.dumps(compare(args.parse_args().manuscript)))
