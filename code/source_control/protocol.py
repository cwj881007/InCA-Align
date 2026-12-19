import json
import math
import os
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import OmegaConf

from .confidentiality import aggregate_only


@dataclass(frozen=True)
class Reported:
    spacing_xyz: list[float]
    slices: int
    token_limit: int
    joint: int
    batch: int
    epochs: int
    lr: float
    decay: float
    temperature: float
    classification_weight: float
    attention_temperature: float
    context: int
    reserve: int
    derivation_fraction: float
    target_sensitivity: float
    auc_draws: int
    median_draws: int


@dataclass(frozen=True)
class Choices:
    hu_range: list[float]
    field: list[int]
    patch: list[int]
    window: list[int]
    channels: int
    layers: list[int]
    heads: list[int]
    mlp_ratio: int
    mask_fraction: float
    pretrain_epochs: int
    validation_fraction: float
    allow_resplit: bool
    patience: int
    seed: int
    precision: str
    workers: int
    device: str
    bert: str
    source: str
    output: str
    microblocks: int
    adapt_epochs: int
    adapt_lr: float


@dataclass(frozen=True)
class Monitoring:
    blocks: int
    days: int
    auroc_floor: float
    ppv_floor: float
    acknowledgement_minutes: int
    delay_hours: int
    mcid_minutes: int


@dataclass(frozen=True)
class Design:
    reported: Reported
    engineering: Choices
    rolling: Monitoring
    context_sizes: list[int]
    memory_controls: list[str]
    fit_variants: list[str]
    gradient_examples: int
    decision: dict[str, float]

    def thresholds(self) -> list[float]:
        start = self.decision["start"]
        stop = self.decision["stop"]
        step = self.decision["step"]
        n = round((stop - start) / step)
        return [round(start + i * step, 10) for i in range(n + 1)]

    def check(self) -> None:
        p, e = self.reported, self.engineering
        if type(e.allow_resplit) is not bool:
            raise ValueError("Resplitting requires an explicit Boolean")
        if not 0 < e.validation_fraction < 1 or not 0 < p.derivation_fraction < 1:
            raise ValueError("Invalid patient split")
        if not 0 < e.mask_fraction < 1 or p.batch < 2:
            raise ValueError("Need a partial mask and paired negatives")
        if (
            min(
                p.epochs,
                e.pretrain_epochs,
                e.adapt_epochs,
                e.patience,
                e.microblocks,
                p.auc_draws,
                p.median_draws,
            )
            < 1
        ):
            raise ValueError("Positive counts required")
        if (
            not 0 < p.target_sensitivity <= 1
            or min(p.lr, p.temperature, p.attention_temperature, e.adapt_lr) <= 0
        ):
            raise ValueError("Invalid operating or optimization parameter")
        if len(e.heads) != len(e.layers) or not e.layers or min(e.layers) < 1:
            raise ValueError("Each stage needs a depth and head count")
        for stage, heads in enumerate(e.heads):
            if heads < 1 or (e.channels * 2**stage) % heads:
                raise ValueError("Stage width must divide across heads")
        if len(e.hu_range) != 2 or e.hu_range[1] <= e.hu_range[0]:
            raise ValueError("Invalid HU window")
        if len(e.field) != 2 or len(e.patch) != 3 or len(e.window) != 3 or len(p.spacing_xyz) != 3:
            raise ValueError("Expected planar field and three spatial axes")
        if min(*p.spacing_xyz, *e.window, *e.patch, *e.field, p.slices) <= 0:
            raise ValueError("Voxel and patch dimensions must be positive")
        if any(n % step for n, step in zip([p.slices, *e.field], e.patch, strict=True)):
            raise ValueError("Patches must tile each block")
        if e.precision not in {"float32", "bfloat16", "float16"}:
            raise ValueError("Unsupported precision")
        if e.device == "cpu" and e.precision == "float16":
            raise ValueError("Use float32 or bfloat16 for CPU training")
        if p.context > p.reserve or p.context < 2 or p.token_limit < 3:
            raise ValueError("Invalid context or report budget")
        if p.context not in self.context_sizes or any(n < 0 or n == 1 for n in self.context_sizes):
            raise ValueError("Context grid must include the primary setting")
        if self.context_sizes != sorted(set(self.context_sizes)):
            raise ValueError("Use unique increasing context sizes")
        if e.workers < 0 or min(p.joint, e.channels, e.mlp_ratio) < 1:
            raise ValueError("Invalid worker count or hidden dimensions")
        if p.decay < 0 or p.classification_weight <= 0 or self.gradient_examples < 1:
            raise ValueError("Invalid penalty or adaptation count")
        if (
            not 0 < self.decision["start"] <= self.decision["stop"] < 1
            or self.decision["step"] <= 0
        ):
            raise ValueError("Invalid decision grid")
        if not set(self.fit_variants) <= {"paired", "ct", "report", "early", "unaligned"}:
            raise ValueError("Unsupported training variant")
        if not set(self.memory_controls) <= {"image", "text", "permuted", "other_site"}:
            raise ValueError("Unsupported memory control")
        if min(self.rolling.days, self.rolling.blocks, self.rolling.acknowledgement_minutes) <= 0:
            raise ValueError("Monitoring intervals must be positive")
        if not math.isclose(self.thresholds()[-1], self.decision["stop"]):
            raise ValueError("Decision grid misses its upper endpoint")


def read_design(overrides: list[str] | None = None, folder: Path = Path("design")) -> Design:
    data = OmegaConf.merge(
        OmegaConf.load(folder / "paired.yaml"), OmegaConf.load(folder / "contrasts.yaml")
    )
    OmegaConf.set_struct(data, True)
    data = OmegaConf.merge(data, OmegaConf.from_dotlist(overrides or []))
    params: Any = OmegaConf.to_container(data, resolve=True, throw_on_missing=True)
    design = Design(
        Reported(**params.pop("reported")),
        Choices(**params.pop("engineering")),
        Monitoring(**params.pop("rolling")),
        **params,
    )
    design.check()
    return design


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_json(path: Path, content: Any) -> None:
    aggregate_only(content)
    encoded = json.dumps(content, allow_nan=False, indent=2, ensure_ascii=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf8", dir=path.parent, delete=False
    ) as handle:
        handle.write(encoded + "\n")
    os.replace(handle.name, path)
