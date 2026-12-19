import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .accrual import DERIVATION, EVALUATIONS, Cohort, Exam, number
from .alignment import Aligner, Encoding
from .confidentiality import unique_fields
from .learning import batches, parameters
from .memory import Context, Library, Unavailable, raw_scores
from .protocol import Design
from .statistics import LogisticLink, Observations, Vector, operating_threshold


def labels(rows: list[Exam]) -> Vector:
    return np.array([r.label for r in rows], dtype=float)


@dataclass
class Scores:
    values: dict[str, Observations]
    threshold: float

    @classmethod
    def lock(cls, values: dict[str, Observations], d: Design) -> "Scores":
        internal = values["internal"]
        threshold = operating_threshold(internal.y, internal.p, d.reported.target_sensitivity)
        return cls(values, threshold)


@dataclass
class AnalysisSet:
    scores: dict[str, Scores] = field(default_factory=dict)
    blocked: dict[str, str] = field(default_factory=dict)
    rank_only: dict[str, dict[str, Observations]] = field(default_factory=dict)

    def require(self, name: str) -> Scores:
        if name not in self.scores:
            raise Unavailable(f"Missing comparison {name}")
        return self.scores[name]


def recorded_scores(path: Path, cohort: Cohort, d: Design) -> AnalysisSet:
    rows = cohort.select(*EVALUATIONS)
    expected = {r.key for r in rows}
    entries: dict[str, dict[str, float]] = {}
    with path.open(encoding="utf8") as stream:
        for line in stream:
            obj = json.loads(line, object_pairs_hook=unique_fields)
            if not isinstance(obj, dict) or set(obj) != {"key", "probabilities"}:
                raise ValueError("The score table must contain only study codes and probabilities")
            key = obj["key"]
            if key in entries or key not in expected:
                raise ValueError("Unexpected, unscored or repeated examination")
            entries[key] = {k: number(v) for k, v in obj["probabilities"].items()}
    return join_scores(entries, cohort, d)


def join_scores(entries: dict[str, dict[str, float]], cohort: Cohort, d: Design) -> AnalysisSet:
    expected = {r.key for r in cohort.select(*EVALUATIONS)}
    if not expected or set(entries) != expected:
        raise ValueError("Missing scored examinations")
    models = set.union(*(set(x) for x in entries.values()))
    permitted = {
        "paired",
        "ct",
        "report",
        "clinical",
        "qsofa",
        "early",
        "late",
        "unaligned",
        "fine_tune",
        "no_context",
        *d.memory_controls,
        *(f"k{k}" for k in d.context_sizes if k != d.reported.context),
    }
    if models - permitted:
        raise ValueError("Unknown model in recorded panel")
    if any("paired" not in x for x in entries.values()):
        raise ValueError("Missing primary score in recorded panel")
    results = AnalysisSet()
    for name in sorted(models):
        values = {}
        for group in EVALUATIONS:
            selected = cohort.select(group)
            present = sum(name in entries[r.key] for r in selected)
            if present and present != len(selected):
                raise ValueError("Incomplete model panel within an evaluation setting")
            if present:
                probabilities = np.array([entries[r.key][name] for r in selected])
                values[group] = Observations(labels(selected), probabilities)
        if "internal" in values:
            results.scores[name] = Scores.lock(values, d)
        elif name in {*d.memory_controls, "unaligned"} or name.startswith("k"):
            results.rank_only[name] = values
        else:
            raise ValueError("Internal comparator scores required for threshold selection")
    return results


def mapped(
    cohort: Cohort, d: Design, predictors: Mapping[str, Sequence[float] | Sequence[list[float]]]
) -> Scores:
    training = cohort.select(*DERIVATION)
    link = LogisticLink.fit(np.array(predictors["derivation"]), labels(training))
    values = {}
    for group in EVALUATIONS:
        rows = cohort.select(group)
        if group in predictors and rows:
            prob = link.probabilities(np.array(predictors[group]))
            values[group] = Observations(labels(rows), prob)
    return Scores.lock(values, d)


def groups(cohort: Cohort) -> dict[str, list[Exam]]:
    selections = {"derivation": cohort.select(*DERIVATION)}
    for name in EVALUATIONS:
        subset = cohort.select(name)
        if subset:
            selections[name] = subset
    return selections


def clinical_controls(cohort: Cohort, d: Design) -> dict[str, Scores]:
    models = {}
    selected = groups(cohort)
    for name, fields in (
        ("clinical", ("sofa", "lactate", "norepinephrine", "icu_days")),
        ("qsofa", ("qsofa",)),
    ):
        if any(
            r.clinical.get(field) is None
            for rows in selected.values()
            for r in rows
            for field in fields
        ):
            continue
        raw = {}
        for group, rows in selected.items():
            if name == "clinical":
                raw[group] = [r.risk_inputs() for r in rows]
            else:
                raw[group] = [[number(r.clinical["qsofa"])] for r in rows]
        models[name] = mapped(cohort, d, raw)
    return models


@torch.no_grad()
def collect(rows: list[Exam], d: Design, variant: str) -> Encoding:
    if not rows:
        raise Unavailable("Empty evaluation cohort")
    kind = "paired" if variant.startswith("adapt_") else variant
    weights = parameters(d, variant)
    model = Aligner(d, kind)
    model.load_state_dict(weights)
    device = torch.device(d.engineering.device)
    model.to(device)
    model.eval()
    images = []
    texts = []
    logits = []
    for batch in batches(rows, d, kind):
        encoding: Encoding = model(batch.to(device))
        images.append(encoding.ct.cpu())
        texts.append(encoding.text.cpu())
        logits.append(encoding.logit.cpu())
    return Encoding(torch.cat(images), torch.cat(texts), torch.cat(logits))


def from_heads(cohort: Cohort, d: Design, heads: list[dict[str, float]]) -> Scores:
    predictors = {}
    for group, rows in groups(cohort).items():
        predictors[group] = [[head[r.key] for head in heads] for r in rows]
    return mapped(cohort, d, predictors)


def fit_site_scores(cohort: Cohort, d: Design) -> Scores:
    all_rows = cohort.select(*DERIVATION, *EVALUATIONS)
    head = {}
    for site in sorted({r.site for r in all_rows}):
        local = [r for r in all_rows if r.site == site]
        logits = collect(local, d, "adapt_" + site).logit
        head.update({r.key: float(value) for r, value in zip(local, logits, strict=True)})
    return from_heads(cohort, d, [head])


def assess_context(
    cohort: Cohort, d: Design, library: Library, k: int, control: str, name: str, out: AnalysisSet
) -> None:
    pool = Context(cohort, d)
    raw = {}
    for group, rows in groups(cohort).items():
        try:
            raw[group] = raw_scores(rows, pool, library, k, control, group == "derivation")
        except Unavailable as exc:
            out.blocked[name + "." + group] = str(exc)
    if "internal" not in raw or "derivation" not in raw:
        out.blocked[name] = "Cannot calibrate and lock threshold"
        return
    out.scores[name] = mapped(cohort, d, raw)


def analyze_models(cohort: Cohort, d: Design) -> AnalysisSet:
    results = AnalysisSet(clinical_controls(cohort, d))
    for missing in {"clinical", "qsofa"} - results.scores.keys():
        results.blocked[missing] = "Incomplete clinical attributes for matched comparison"
    rows = cohort.select(*DERIVATION, "bank", "additional", *EVALUATIONS)
    heads = {}
    for variant in d.fit_variants:
        try:
            encoded = collect(rows, d, variant)
            joint = Library.from_encoding(rows, encoded, "both")
            if variant in {"ct", "report", "early"}:
                heads[variant] = joint.head
                results.scores[variant] = from_heads(cohort, d, [joint.head])
            elif variant == "unaligned":
                assess_context(cohort, d, joint, d.reported.context, "local", variant, results)
            else:
                results.scores["no_context"] = from_heads(cohort, d, [joint.head])
                for k in d.context_sizes:
                    name = "paired" if k == d.reported.context else f"k{k}"
                    assess_context(cohort, d, joint, k, "local", name, results)
                for control in d.memory_controls:
                    library = Library.from_encoding(rows, encoded, control)
                    assess_context(
                        cohort, d, library, d.reported.context, control, control, results
                    )
        except Unavailable as exc:
            results.blocked[variant] = str(exc)
    if "ct" in heads and "report" in heads:
        results.scores["late"] = from_heads(cohort, d, [heads["ct"], heads["report"]])
    else:
        results.blocked["late"] = "Both modality classifiers required"
    try:
        results.scores["fine_tune"] = fit_site_scores(cohort, d)
    except Unavailable as exc:
        results.blocked["fine_tune"] = str(exc)
    return results


def score_coverage(results: AnalysisSet) -> dict[str, Any]:
    return {
        "settings": {key: list(s.values) for key, s in results.scores.items()},
        "discrimination_only": {key: list(s) for key, s in results.rank_only.items()},
        "unavailable": results.blocked,
    }
