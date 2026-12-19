import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from pathlib import Path
from random import Random
from typing import Any, Iterable

from .confidentiality import check_code, examination_lines
from .protocol import Design

PROCEDURES = {"percutaneous", "endoscopic", "exploration", "relaparotomy"}
PROSPECTIVE = ("silent", "assisted")
EVALUATIONS = ("internal", "external", *PROSPECTIVE)
DERIVATION = ("fit", "validation")


def number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("Finite numerical field required")
    return float(value)


def flag(value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError("Boolean value required")
    return value


def timestamp(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        raise ValueError("Invalid study timestamp") from None
    if parsed.tzinfo is None:
        raise ValueError("Study times need the site UTC offset")
    return parsed


def period(time: datetime) -> str:
    day = time.date().isoformat()
    if "2019-01-01" <= day < "2024-01-01":
        return "retrospective"
    if "2025-04-01" <= day < "2025-07-01":
        return "silent"
    if "2025-07-01" <= day < "2025-10-01":
        return "assisted"
    return "outside"


def procedure_minutes(raw: dict[str, Any]) -> float | None:
    if number(raw["followup_hours"]) < 24:
        raise ValueError("Incomplete endpoint ascertainment")
    opinions = raw["reviews"]
    if len(opinions) not in (2, 3) or any(type(o) is not bool for o in opinions):
        raise ValueError("Two blinded reviews required")
    if opinions[0] != opinions[1] and len(opinions) != 3:
        raise ValueError("Discordance requires adjudication")
    resolved = opinions[0] if opinions[0] == opinions[1] else opinions[2]
    starts = [number(p["minutes"]) for p in raw["procedures"] if p["kind"] in PROCEDURES]
    onset = min((v for v in starts if 0 < v <= 1440), default=None)
    if (onset is not None) != resolved:
        raise ValueError("Procedure record disagrees with adjudicated endpoint")
    return onset


def exclusion(row: dict[str, Any], phase: str) -> str | None:
    if phase == "outside":
        return "calendar"
    if number(row["age"]) < 18 or not flag(row["icu"]) or not flag(row["sepsis3_shock"]):
        return "population"
    if number(row["pressor_hours"]) < 6:
        return "pressor"
    if not flag(row["contrast"]) or flag(row["trauma"]):
        return "acquisition"
    if row["phase"] != "portal_venous" or row["region"] != "abdomen_pelvis":
        return "series"
    if phase == "retrospective" and not row.get("report", "").strip():
        return "report"
    return None


@dataclass(frozen=True, repr=False)
class Exam:
    key: str
    person: str
    site: str
    taken: datetime
    scored_at: datetime | None
    released: datetime | None
    report: str
    volume: Path | None
    spacing: tuple[float, float, float] | None
    onset: float | None
    age: float
    clinical: dict[str, Any]
    audit: dict[str, Any]
    partition: str
    recorded_words: int | None = None
    recorded_event: bool | None = None
    recorded_scored: bool | None = None

    @property
    def scored(self) -> bool:
        return (
            self.recorded_scored if self.recorded_scored is not None else bool(self.report.strip())
        )

    @property
    def decision_clock(self) -> datetime:
        if self.scored_at is None:
            raise ValueError("A score timestamp is required")
        return self.scored_at

    @property
    def outcome_clock(self) -> datetime:
        if self.released is None:
            raise ValueError("A verified adjudication timestamp is required")
        return self.released

    @property
    def words(self) -> int | None:
        if self.recorded_scored is not None:
            return self.recorded_words
        return len(self.report.split())

    def image_source(self) -> tuple[Path, tuple[float, float, float]]:
        if self.volume is None or self.spacing is None:
            raise ValueError("Only derived measurements available")
        return self.volume, self.spacing

    @property
    def label(self) -> int:
        return int(
            self.recorded_event if self.recorded_event is not None else self.onset is not None
        )

    @property
    def phase(self) -> str:
        return period(self.taken)

    @property
    def night(self) -> bool:
        return self.taken.hour >= 20 or self.taken.hour < 6

    def risk_inputs(self) -> list[float]:
        return [
            number(self.clinical[field])
            for field in ("sofa", "lactate", "norepinephrine", "icu_days")
        ]


def check_codes(row: dict[str, Any]) -> None:
    if row.get("deidentified") is not True:
        raise ValueError("Prior de-identification must be confirmed")
    for name in ("key", "person"):
        check_code(row.get(name))
    if row["site"] not in {"A", "B", "C"}:
        raise ValueError("Unrecognised site")


def decode(row: dict[str, Any], root: Path, taken: datetime) -> Exam:
    check_codes(row)
    volume = None
    geometry = None
    report = row.get("report", "").strip()
    if report or row.get("volume"):
        if not row.get("volume"):
            raise ValueError("Missing volume for linked examination")
        volume = (root / row["volume"]).resolve()
        if not volume.is_relative_to(root.resolve()) or Path(row["volume"]).is_absolute():
            raise ValueError("Volume must be relative and within study storage")
        spacing = [number(v) for v in row["spacing_xyz"]]
        if len(spacing) != 3 or min(spacing) <= 0:
            raise ValueError("Expected positive x,y,z spacing")
        geometry = (spacing[0], spacing[1], spacing[2])
    scored_at = timestamp(row["scored_at"]) if row.get("scored_at") else None
    released = timestamp(row["released"])
    onset = procedure_minutes(row)
    earliest = taken + timedelta(minutes=onset if onset is not None else 1440)
    if (scored_at is not None and scored_at < taken) or released < earliest:
        raise ValueError("Invalid score or outcome chronology")
    if report and scored_at is None:
        raise ValueError("Missing score time for linked examination")
    if report and scored_at is not None and timestamp(row["linked"]) > scored_at:
        raise ValueError("Future report text supplied at scoring time")
    return Exam(
        row["key"],
        row["person"],
        row["site"],
        taken,
        scored_at,
        released,
        report,
        volume,
        geometry,
        onset,
        number(row["age"]),
        row["clinical"],
        row.get("audit", {}),
        row.get("partition", ""),
    )


@dataclass
class Cohort:
    groups: dict[str, list[Exam]]
    exclusions: Counter[str]
    assignments: str
    retrospective_exclusions: Counter[str] = field(default_factory=Counter)

    def select(self, *keys: str, scored: bool = True) -> list[Exam]:
        return [r for name in keys for r in self.groups.get(name, []) if r.scored or not scored]

    def summary(self) -> dict[str, Any]:
        counts = {}
        for group, rows in self.groups.items():
            scored = self.select(group)
            counts[group] = {
                "patients": len({r.person for r in rows}),
                "eligible": len(rows),
                "scored": len(scored),
                "abstained": len(rows) - len(scored),
                "events_scored": sum(r.label for r in scored),
                "events_eligible": sum(r.label for r in rows),
            }
        return {
            "excluded": dict(self.exclusions),
            "groups": counts,
            "assignments": self.assignments,
        }


def split_people(people: list[str], fraction: float, rng: Random) -> tuple[list[str], list[str]]:
    unique = sorted(set(people))
    rng.shuffle(unique)
    boundary = round(len(unique) * fraction)
    if boundary <= 0 or boundary >= len(unique):
        raise ValueError("Insufficient patients for a disjoint partition")
    return unique[:boundary], unique[boundary:]


def divide(rows: list[Exam], design: Design) -> dict[str, list[Exam]]:
    rng = Random(design.engineering.seed)
    groups: dict[str, list[Exam]] = defaultdict(list)
    explicit = any(r.partition for r in rows)
    if explicit and not all(r.partition for r in rows):
        raise ValueError("Partial partition assignments")
    if explicit:
        for r in rows:
            groups[r.partition].append(r)
        if "derivation" in groups:
            if any(key in groups for key in DERIVATION):
                raise ValueError("Do not mix derivation rows and explicit inner assignments")
            development = groups.pop("derivation")
            _, held = split_people(
                [r.person for r in development], 1 - design.engineering.validation_fraction, rng
            )
            validation = set(held)
            for exam in development:
                name = "validation" if exam.person in validation else "fit"
                groups[name].append(replace(exam, partition=name))
    else:
        if not design.engineering.allow_resplit:
            raise ValueError(
                "Original A/B assignments and site C bank membership required. For a new exploratory split set engineering.allow_resplit=true"
            )
        ab = [r for r in rows if r.site != "C"]
        c = sorted((r for r in rows if r.site == "C"), key=lambda r: (r.taken, r.key))
        derivation, internal = split_people(
            [r.person for r in ab], design.reported.derivation_fraction, rng
        )
        train, valid = split_people(derivation, 1 - design.engineering.validation_fraction, rng)
        membership = {
            p: group
            for group, people in (("fit", train), ("validation", valid), ("internal", internal))
            for p in people
        }
        for r in ab:
            group = membership[r.person]
            groups[group].append(replace(r, partition=group))
        for i, r in enumerate(c):
            group = "bank" if i < design.reported.reserve else "external"
            groups[group].append(replace(r, partition=group))
    validate_partition(groups, design)
    return groups


def validate_partition(groups: dict[str, list[Exam]], design: Design) -> None:
    allowed = {*DERIVATION, "internal", "bank", "external", "additional", "adapt"}
    if set(groups) - allowed:
        raise ValueError("Unknown retrospective partition")
    if len(groups.get("bank", [])) != design.reported.reserve:
        raise ValueError("Incorrect site C context bank size")
    assigned: dict[str, str] = {}
    bank_subjects = {r.person for r in groups["bank"]}
    for group, rows in groups.items():
        for r in rows:
            if group in {*DERIVATION, "internal"} and r.site == "C":
                raise ValueError("Site C leakage into A/B")
            if group in {"external", "bank", "additional"} and r.site != "C":
                raise ValueError("External records must come from site C")
            if group not in {"bank", "external"} and r.person in bank_subjects:
                raise ValueError("Site C bank patient appears in a separate fold")
            if group in {*DERIVATION, "internal", "external", "adapt", "additional"}:
                if assigned.setdefault(r.person, group) != group:
                    raise ValueError("Patient straddles retrospective partitions")
    for group in (*DERIVATION, "internal", "external"):
        if not groups.get(group):
            raise ValueError("Incomplete retrospective design")


def assemble(rows: Iterable[dict[str, Any]], root: Path, design: Design) -> Cohort:
    seen: set[str] = set()
    scans: set[Path] = set()
    retrospective = []
    later: dict[str, list[Exam]] = defaultdict(list)
    exclusions: Counter[str] = Counter()
    screened_out: Counter[str] = Counter()
    for raw in rows:
        taken = timestamp(raw["taken"])
        phase = period(taken)
        reason = exclusion(raw, phase)
        if reason:
            exclusions[reason] += 1
            if phase == "retrospective":
                screened_out[reason] += 1
            continue
        exam = decode(raw, root, taken)
        if exam.key in seen or exam.volume in scans:
            raise ValueError("Repeated examination or series")
        seen.add(exam.key)
        if exam.volume is not None:
            scans.add(exam.volume)
        if phase == "retrospective":
            retrospective.append(exam)
        else:
            if exam.partition and exam.partition != phase:
                raise ValueError("Prospective case cannot be reassigned")
            later[phase].append(exam)
    groups = divide(retrospective, design)
    groups.update(later)
    for cases in groups.values():
        cases.sort(key=lambda r: (r.scored_at or r.taken, r.key))
    if not any(r.partition for r in retrospective):
        origin = "exploratory"
    elif any(r.partition == "derivation" for r in retrospective):
        origin = "recorded_outer"
    else:
        origin = "recorded"
    return Cohort(dict(groups), exclusions, origin, screened_out)


def load_cohort(design: Design) -> Cohort:
    path = Path(design.engineering.source)
    with path.open(encoding="utf8") as source:
        return assemble(examination_lines(source, paired=True), path.parent, design)
