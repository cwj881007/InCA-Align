from pathlib import Path
from typing import Callable, NamedTuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn
from torch.distributed.nn.functional import all_gather

from .inputs import Batch
from .protocol import Design
from .reports import GroupAttention, ReportEncoder
from .windows import PortalSwin


class Encoding(NamedTuple):
    ct: Tensor
    text: Tensor
    logit: Tensor

    def joint(self, modality: str) -> Tensor:
        if modality == "image":
            return self.ct
        if modality == "text":
            return self.text
        return torch.cat((self.ct, self.text), dim=-1)


class Aligner(nn.Module):
    def __init__(self, d: Design, variant: str):
        super().__init__()
        if variant not in d.fit_variants:
            raise ValueError("Unknown fit variant")
        self.variant = variant
        size = d.reported.joint
        self.ct: PortalSwin | None = None
        self.text: ReportEncoder | None = None
        if variant != "report":
            self.ct = PortalSwin(d)
            self.pool = GroupAttention(self.ct.width)
            self.project = nn.Linear(self.ct.width, size)
        if variant != "ct":
            self.text = ReportEncoder(Path(d.engineering.bert), size)
        width = size if variant in {"ct", "report"} else 2 * size
        self.classifier = nn.Linear(width, 1)

    def forward(self, batch: Batch) -> Encoding:
        count = len(batch.labels)
        empty = batch.labels.new_empty(count, 0)
        z = t = empty
        if self.ct is not None:
            blocks = self.ct(batch.blocks)
            z = self.project(self.pool(blocks, batch.owner, count))
        if self.text is not None:
            t = self.text(batch.tokens, batch.sentence)
        logits = self.classifier(torch.cat((z, t), dim=1))
        return Encoding(z, t, logits.flatten())


def symmetric_loss(image: Tensor, report: Tensor, temperature: float) -> Tensor:
    if image.shape != report.shape or image.ndim != 2 or image.size(0) < 2 or image.size(1) == 0:
        raise ValueError("Matched nonempty image and text pairs required")
    z = F.normalize(image.float(), dim=-1)
    t = F.normalize(report.float(), dim=-1)
    logits = (z @ t.T) / temperature
    paired = torch.arange(len(z), device=z.device)
    return (F.cross_entropy(logits, paired) + F.cross_entropy(logits.T, paired)) / 2


def objective(
    result: Encoding, labels: Tensor, d: Design, variant: str, distributed: bool = False
) -> Tensor:
    classification = F.binary_cross_entropy_with_logits(result.logit.float(), labels.float())
    if variant in {"ct", "report", "early", "adapt"}:
        return classification
    auxiliary = d.reported.classification_weight * classification
    if variant == "unaligned":
        return auxiliary
    if variant != "paired":
        raise ValueError("Unsupported objective")
    z, t = result.ct, result.text
    if distributed and dist.is_initialized():
        gather: Callable[[Tensor], tuple[Tensor, ...]] = all_gather
        z = torch.cat(gather(z), dim=0)
        t = torch.cat(gather(t), dim=0)
    return symmetric_loss(z, t, d.reported.temperature) + auxiliary
