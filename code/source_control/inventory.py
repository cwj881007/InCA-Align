import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .accrual import DERIVATION, EVALUATIONS, Cohort, Exam
from .inputs import WordPieces, sentences, word_units
from .learning import signature
from .memory import Context, Unavailable
from .protocol import Design
from .statistics import quartiles


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inspect_encoder(folder: Path, limit: int) -> dict[str, Any]:
    config = json.loads((folder / "config.json").read_text(encoding="utf8"))
    if config["model_type"] != "bert":
        raise ValueError("Invalid encoder family")
    if config["max_position_embeddings"] < limit:
        raise ValueError("Token budget exceeds available positions")
    vocabulary = (folder / "vocab.txt").read_text(encoding="utf8").splitlines()
    if len(vocabulary) > config["vocab_size"] or len(vocabulary) != len(set(vocabulary)):
        raise ValueError("Invalid wordpiece vocabulary")
    return {
        "vocabulary": len(vocabulary),
        "embedding_rows": config["vocab_size"],
        "hidden": config["hidden_size"],
        "layers": config["num_hidden_layers"],
        "digests": {
            name: digest(folder / name)
            for name in ("vocab.txt", "config.json", "pytorch_model.bin")
        },
    }


@dataclass
class VolumeInventory:
    source_bytes: int = 0
    voxels: int = 0
    ranges: list[tuple[float, float]] = field(default_factory=list)
    blocks: list[int] = field(default_factory=list)
    cropped: int = 0
    padded: int = 0

    def include(self, r: Exam, d: Design) -> None:
        path, spacing = r.image_source()
        a = np.load(path, mmap_mode="r", allow_pickle=False)
        if a.ndim != 3 or min(a.shape) < 1 or a.dtype.kind not in "iuf":
            raise ValueError("Invalid CT volume")
        low, high = float(a.min()), float(a.max())
        if not math.isfinite(low) or not math.isfinite(high):
            raise ValueError("Nonfinite HU values")
        self.ranges.append((low, high))
        self.source_bytes += path.stat().st_size
        target = d.reported.spacing_xyz
        shape = [
            max(1, round(n * s / t)) for n, s, t in zip(a.shape[::-1], spacing, target, strict=True)
        ]
        self.voxels += math.prod(shape)
        self.blocks.append(math.ceil(shape[-1] / d.reported.slices))
        height, width = d.engineering.field
        if shape[0] > width or shape[1] > height:
            self.cropped += 1
        if shape[0] < width or shape[1] < height or shape[2] % d.reported.slices:
            self.padded += 1

    def summary(self, d: Design) -> dict[str, Any]:
        per_block = math.prod(d.engineering.field) * d.reported.slices * 4
        worst = sum(sorted(self.blocks, reverse=True)[: d.reported.batch])
        return {
            "examinations": len(self.blocks),
            "source_bytes": self.source_bytes,
            "resampled_voxels": self.voxels,
            "min_hu": min(low for low, _ in self.ranges),
            "max_hu": max(high for _, high in self.ranges),
            "cropped": self.cropped,
            "padded": self.padded,
            "blocks": quartiles(self.blocks),
            "maximum_batch_input_bytes_float32": per_block * worst,
            "processed_bytes_float32": per_block * sum(self.blocks),
        }


@dataclass
class ReportInventory:
    lengths: list[int] = field(default_factory=list)
    truncated: int = 0
    unknown: int = 0
    sentences: int = 0

    def include(self, text: str, tokenizer: WordPieces) -> None:
        ids, groups = tokenizer.tokenize(text)
        self.lengths.append(len(ids))
        self.unknown += int(ids.eq(tokenizer.unk).sum())
        self.sentences += int(groups.max()) + 1
        if len(ids) == tokenizer.limit:
            extended = tokenizer.limit + 1

            count = 2
            for line in sentences(text):
                for word in word_units(line):
                    count += len(tokenizer.encode_word(word))
                    if count >= extended:
                        self.truncated += 1
                        return

    def summary(self) -> dict[str, Any]:
        return {
            "retained_tokens": quartiles(self.lengths),
            "unknown": self.unknown,
            "retained_sentences": self.sentences,
            "truncated": self.truncated,
        }


def file_inventory(cohort: Cohort, d: Design) -> dict[str, Any]:
    encoder = Path(d.engineering.bert)
    metadata = inspect_encoder(encoder, d.reported.token_limit)
    words = WordPieces(encoder, d.reported.token_limit)
    ct = VolumeInventory()
    reports = ReportInventory()
    hashes = hashlib.sha256()
    seen = set()
    for group in sorted(cohort.groups):
        for r in cohort.select(group):
            checksum = digest(r.image_source()[0])
            if checksum in seen:
                raise ValueError("Byte-identical series under different examination codes")
            seen.add(checksum)
            hashes.update(bytes.fromhex(checksum))
            ct.include(r, d)
            reports.include(r.report, words)
    return {
        "encoder": metadata,
        "volumes": ct.summary(d),
        "reports": reports.summary(),
        "combined_ct_sha256": hashes.hexdigest(),
        "manifest_sha256": signature(d),
    }


def support_accounting(
    pool: Context, rows: list[Exam], size: int, calibration: bool
) -> dict[str, Any]:
    outcomes: Counter[str] = Counter()
    counts = []
    for r in rows:
        try:
            bank = pool.select(r, size, calibration=calibration)
        except Unavailable:
            outcomes["insufficient"] += 1
            continue
        positives = sum(x.label for x in bank)
        counts.append(positives)
        if positives in (0, len(bank)):
            outcomes["one_class"] += 1
        else:
            outcomes["usable"] += 1
    return {
        "requested": size,
        "queries": len(rows),
        "availability": dict(outcomes),
        "events_per_context": quartiles(counts),
    }


def split_accounting(cohort: Cohort, d: Design) -> dict[str, Any]:
    pools = Context(cohort, d)
    derivation = cohort.select(*DERIVATION)
    internal = cohort.select("internal")
    people = {r.person for r in derivation}
    held = {r.person for r in internal}
    bank = {r.person for r in cohort.select("bank")}
    external = {r.person for r in cohort.select("external")}
    group_sizes = {}
    for group, rows in cohort.groups.items():
        group_sizes[group] = dict(Counter(r.site for r in rows))
    context = {"calibration": support_accounting(pools, derivation, d.reported.context, True)}
    for group in EVALUATIONS:
        cases = cohort.select(group)
        if cases:
            context[group] = support_accounting(pools, cases, d.reported.context, False)
    return {
        "accrual": cohort.summary(),
        "exams_by_site": group_sizes,
        "ab_patient_fraction": len(people) / len(people | held),
        "ab_patient_overlap": len(people & held),
        "c_bank_patient_overlap": len(bank & external),
        "context": context,
        "fit_batches": len(cohort.select("fit")) // d.reported.batch,
        "dropped_per_epoch": len(cohort.select("fit")) % d.reported.batch,
    }
