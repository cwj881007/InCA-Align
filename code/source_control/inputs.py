import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .accrual import Exam
from .protocol import Design


def prepare_ct(r: Exam, d: Design) -> Tensor:
    path, spacing = r.image_source()
    array = np.load(path, allow_pickle=False)
    if (
        array.ndim != 3
        or array.dtype.kind not in "iuf"
        or min(array.shape) < 1
        or not np.isfinite(array).all()
    ):
        raise ValueError("Expected finite HU values in z,y,x order")
    x = torch.tensor(array.astype(np.float32, copy=False))[None, None]
    target = [
        max(1, round(n * s / t))
        for n, s, t in zip(array.shape, spacing[::-1], d.reported.spacing_xyz[::-1], strict=True)
    ]
    if target != list(array.shape):
        x = F.interpolate(x, size=target, mode="trilinear", align_corners=False)
    low, high = d.engineering.hu_range
    x = x.clamp(low, high).sub(low).div(high - low)
    height, width = d.engineering.field
    top = max(0, (target[1] - height) // 2)
    left = max(0, (target[2] - width) // 2)
    x = x[..., top : top + height, left : left + width]
    dh, dw = height - x.size(-2), width - x.size(-1)
    depth = d.reported.slices
    x = F.pad(x, (dw // 2, dw - dw // 2, dh // 2, dh - dh // 2, 0, (-target[0]) % depth))
    return x.reshape(-1, 1, depth, height, width)


def sentences(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFC", text)
    boundaries = re.split(r"(?:[\r\n]+|(?<=[.?!])\s+)", normalized)
    return [s.strip() for s in boundaries if s.strip()]


def word_units(text: str) -> list[str]:
    cleaned = []
    for c in unicodedata.normalize("NFD", text.lower()):
        category = unicodedata.category(c)
        if c.isspace():
            cleaned.append(" ")
        elif category == "Mn" or category.startswith("C") or c == "\ufffd":
            continue
        elif category.startswith("P") or c in "$+<=>^|\x60~" or "\u4e00" <= c <= "\u9fff":
            cleaned.extend((" ", c, " "))
        else:
            cleaned.append(c)
    return "".join(cleaned).split()


class WordPieces:
    def __init__(self, directory: Path, limit: int):
        words = (directory / "vocab.txt").read_text(encoding="utf8").splitlines()
        self.index = {token: i for i, token in enumerate(words)}
        self.limit = limit
        self.unk = self.index["[UNK]"]
        self.start = self.index["[CLS]"]
        self.end = self.index["[SEP]"]
        if self.index["[PAD]"] != 0:
            raise ValueError("Expected padding index zero")

    def encode_word(self, word: str) -> list[int]:
        if len(word) > 100:
            return [self.unk]
        pieces = []
        start = 0
        while start < len(word):
            prefix = "##" if start else ""
            for end in range(len(word), start, -1):
                token = prefix + word[start:end]
                if token in self.index:
                    pieces.append(self.index[token])
                    start = end
                    break
            else:
                return [self.unk]
        return pieces

    def tokenize(self, text: str) -> tuple[Tensor, Tensor]:
        ids = [self.start]
        groups = [-1]
        sentence = 0
        for line in sentences(text):
            before = len(ids)
            for unit in word_units(line):
                remaining = self.limit - len(ids) - 1
                pieces = self.encode_word(unit)[:remaining]
                ids.extend(pieces)
                groups.extend([sentence] * len(pieces))
                if len(ids) == self.limit - 1:
                    break
            if len(ids) > before:
                sentence += 1
            if len(ids) == self.limit - 1:
                break
        if not sentence:
            raise ValueError("No report tokens for this examination")
        ids.append(self.end)
        groups.append(-1)
        return torch.tensor(ids), torch.tensor(groups)


@dataclass
class Pair:
    blocks: Tensor
    ids: Tensor
    groups: Tensor
    outcome: int


@dataclass
class Batch:
    blocks: Tensor
    owner: Tensor
    tokens: Tensor
    sentence: Tensor
    labels: Tensor

    def to(self, device: torch.device) -> "Batch":
        return Batch(
            self.blocks.to(device),
            self.owner.to(device),
            self.tokens.to(device),
            self.sentence.to(device),
            self.labels.to(device),
        )


class Examinations(Dataset[Pair]):
    def __init__(self, rows: list[Exam], design: Design, variant: str):
        self.rows = rows
        self.design = design
        self.image = variant != "report"
        self.tokenizer = (
            None
            if variant in {"ct", "masked"}
            else WordPieces(Path(design.engineering.bert), design.reported.token_limit)
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Pair:
        row = self.rows[index]
        if not row.report:
            raise ValueError("Abstentions cannot enter a scored batch")
        blocks = prepare_ct(row, self.design) if self.image else torch.empty(0)
        if self.tokenizer is None:
            ids = groups = torch.empty(0, dtype=torch.long)
        else:
            ids, groups = self.tokenizer.tokenize(row.report)
        return Pair(blocks, ids, groups, row.label)


def collate(rows: list[Pair]) -> Batch:
    counts = torch.tensor([len(row.blocks) for row in rows])
    owners = torch.repeat_interleave(torch.arange(len(rows)), counts)
    tokens = pad_sequence([r.ids for r in rows], batch_first=True, padding_value=0)
    sentences_by_token = pad_sequence([r.groups for r in rows], batch_first=True, padding_value=-1)
    return Batch(
        torch.cat([r.blocks for r in rows]),
        owners,
        tokens,
        sentences_by_token,
        torch.tensor([r.outcome for r in rows], dtype=torch.float32),
    )
