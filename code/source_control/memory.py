from bisect import bisect_left
from dataclasses import dataclass
from itertools import islice

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from .accrual import DERIVATION, PROSPECTIVE, Cohort, Exam
from .alignment import Encoding
from .protocol import Design


class Unavailable(ValueError):
    def __init__(self, reason: str):
        super().__init__(reason)


@dataclass(frozen=True)
class Prototypes:
    attention: Tensor
    negative: Tensor
    positive: Tensor
    difference: Tensor


@torch.no_grad()
def attend(query: Tensor, examples: Tensor, labels: Tensor, temperature: float) -> Prototypes:
    if (
        examples.ndim != 2
        or labels.shape != (len(examples),)
        or query.shape != (examples.shape[1],)
    ):
        raise ValueError("Invalid context dimensions")
    if not torch.all((labels == 0) | (labels == 1)):
        raise ValueError("Expected binary context")
    if not labels.any() or labels.all():
        raise Unavailable("Context lacks an outcome class")
    if query.norm() == 0 or (examples.norm(dim=-1) == 0).any():
        raise Unavailable("Undefined cosine for zero embedding")
    bank = F.normalize(examples, dim=-1)
    q = F.normalize(query, dim=0)
    logits = bank @ q / temperature
    attention = logits.softmax(0)
    directions = []
    for outcome in (0, 1):
        use = labels == outcome
        weighted = logits[use].softmax(0) @ bank[use]
        if weighted.norm() < 1e-12:
            raise Unavailable("Degenerate prototype")
        directions.append(F.normalize(weighted, dim=0))
    negative, positive = directions
    return Prototypes(attention, negative, positive, q @ (positive - negative))


class Context:
    def __init__(self, cohort: Cohort, d: Design):
        self.design = d
        self.training = cohort.select(*DERIVATION)
        self.bank = cohort.select("bank")
        self.additional = cohort.select("additional")
        self.fixed: dict[tuple[str, bool, bool], list[Exam]] = {}
        self.timeline: dict[tuple[str, bool], list[Exam]] = {}
        self.events = [*self.training, *self.bank, *cohort.select(*PROSPECTIVE)]

    def chronology(self, query: Exam, other: bool, size: int) -> list[Exam]:
        key = (query.site, other)
        if key not in self.timeline:
            history = (r for r in self.events if (r.site != query.site) == other)
            self.timeline[key] = sorted(history, key=lambda r: (r.outcome_clock, r.key))
        timeline = self.timeline[key]
        stop = bisect_left(timeline, query.decision_clock, key=lambda r: r.outcome_clock)
        eligible = (
            timeline[i]
            for i in range(stop - 1, -1, -1)
            if timeline[i].decision_clock < query.decision_clock and timeline[i].key != query.key
        )
        return list(islice(eligible, size))

    def static_pool(self, query: Exam, other: bool, size: int) -> list[Exam]:
        expanded = query.site == "C" and not other and size > len(self.bank)
        key = (query.site, other, expanded)
        if key not in self.fixed:
            if query.site == "C" and not other:
                pool = [*self.bank, *self.additional] if expanded else self.bank
            else:
                pool = self.training
            source = (r for r in pool if (r.site != query.site) == other)
            self.fixed[key] = sorted(source, key=lambda r: (r.outcome_clock, r.key), reverse=True)
        return self.fixed[key]

    def select(
        self, query: Exam, size: int, other: bool = False, calibration: bool = False
    ) -> list[Exam]:
        if size < 2:
            raise ValueError("A local context needs both classes")
        if query.phase in PROSPECTIVE:
            selected = self.chronology(query, other, size)
        else:
            pool = self.static_pool(query, other, size)
            candidates = (
                r
                for r in pool
                if r.key != query.key and (not calibration or r.person != query.person)
            )
            selected = list(islice(candidates, size))
        if len(selected) != size:
            raise Unavailable("Insufficient distinct eligible context examinations")
        return selected


@dataclass
class Library:
    vectors: dict[str, Tensor]
    head: dict[str, float]

    @classmethod
    def from_encoding(cls, rows: list[Exam], encoded: Encoding, modality: str) -> "Library":
        x = encoded.joint(modality).detach().cpu().double()
        y = encoded.logit.detach().cpu().double()
        if (
            len(rows) != len(x)
            or len(rows) != len(y)
            or not x.isfinite().all()
            or not y.isfinite().all()
        ):
            raise ValueError("Invalid representation table")
        return cls(
            {r.key: x[i] for i, r in enumerate(rows)},
            {r.key: float(y[i]) for i, r in enumerate(rows)},
        )

    def contrast(
        self, query: Exam, selected: list[Exam], temp: float, permutation: int | None
    ) -> float:
        keys = [r.key for r in selected]
        if len(set(keys)) != len(keys) or query.key in keys:
            raise ValueError("Context overlap")
        labels = torch.tensor([r.label for r in selected])
        if permutation is not None:
            index = np.random.default_rng(permutation).permutation(len(labels))
            labels = labels[index]
        examples = torch.stack([self.vectors[k] for k in keys])
        return float(attend(self.vectors[query.key], examples, labels, temp).difference)

    def global_score(self, query: Exam, training: list[Exam], calibration: bool) -> float:
        rows = [r for r in training if not calibration or r.person != query.person]
        centers = []
        for outcome in (0, 1):
            vectors = [self.vectors[r.key] for r in rows if r.label == outcome]
            if not vectors:
                raise Unavailable("Missing global class")
            normalized = F.normalize(torch.stack(vectors), dim=1)
            centers.append(F.normalize(normalized.mean(0), dim=0))
        return float(F.normalize(self.vectors[query.key], dim=0) @ (centers[1] - centers[0]))


def raw_scores(
    rows: list[Exam],
    memory: Context,
    library: Library,
    size: int,
    control: str,
    calibration: bool = False,
) -> list[float]:
    d = memory.design
    result = []
    for query in rows:
        if size == 0:
            value = library.global_score(query, memory.training, calibration)
        else:
            selected = memory.select(
                query, size, other=control == "other_site", calibration=calibration
            )
            seed = d.engineering.seed if control == "permuted" else None
            value = library.contrast(query, selected, d.reported.attention_temperature, seed)
        result.append(value)
    return result
