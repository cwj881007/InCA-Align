import argparse
import gc
import json
import math
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from source_control.accrual import Exam, load_cohort
from source_control.alignment import Encoding, objective
from source_control.confidentiality import aggregate_only
from source_control.inputs import Batch
from source_control.inventory import inspect_encoder
from source_control.learning import Runtime, Trainer, batches, load_state, run_file
from source_control.protocol import Design, read_design


def training_rows(d: Design, count: int) -> list[Exam]:
    if count < 2 or count > d.reported.batch:
        raise ValueError("Choose between two pairs and one complete training batch")
    cohort = load_cohort(d)
    if cohort.assignments not in {"recorded", "recorded_outer"}:
        raise ValueError("Original study assignments are required")
    available = cohort.select("fit")
    if len(available) < count:
        raise ValueError("Insufficient derivation pairs")
    held = {r.person for r in cohort.select("validation", "internal", "bank", "external")}
    rows = available[:count]
    if any(r.person in held or r.site == "C" for r in rows):
        raise ValueError("Development and evaluation patients overlap")
    for row in rows:
        path, spacing = row.image_source()
        if not path.is_file() or not row.report.strip() or min(spacing) <= 0:
            raise ValueError("Incomplete image and report linkage")
    return rows


def inspect_batch(b: Batch, rows: list[Exam], d: Design) -> None:
    if len(b.labels) != len(rows) or b.labels.tolist() != [r.label for r in rows]:
        raise ValueError("Endpoint order changed while forming the batch")
    shape = (1, d.reported.slices, *d.engineering.field)
    if tuple(b.blocks.shape[1:]) != shape or not torch.isfinite(b.blocks).all():
        raise ValueError("Unexpected CT block values or dimensions")
    if b.blocks.min() < 0 or b.blocks.max() > 1:
        raise ValueError("Processed intensity outside the configured scale")
    if len(b.owner) != len(b.blocks):
        raise ValueError("CT assignment length differs from the block count")
    if b.tokens.shape != b.sentence.shape or b.tokens.size(1) > d.reported.token_limit:
        raise ValueError("Report segmentation or token budget mismatch")
    for i, row in enumerate(rows):
        path, spacing = row.image_source()
        volume = np.load(path, allow_pickle=False, mmap_mode="r")
        depth = max(1, round(volume.shape[0] * spacing[2] / d.reported.spacing_xyz[2]))
        if int((b.owner == i).sum()) != math.ceil(depth / d.reported.slices):
            raise ValueError("Block count differs from source geometry")
        labels = b.sentence[i]
        ids = labels[labels >= 0].tolist()
        if not ids or sorted(set(ids)) != list(range(max(ids) + 1)):
            raise ValueError("Sentence assignment is incomplete")
        if ids != sorted(ids) or labels[0] != -1 or labels[-1] != -1:
            raise ValueError("Report boundaries are inconsistent")


def verify_objective(encoding: Encoding, labels: Tensor, d: Design) -> Tensor:
    n = len(labels)
    if (
        tuple(encoding.ct.shape) != (n, d.reported.joint)
        or encoding.text.shape != encoding.ct.shape
    ):
        raise ValueError("Modality projections disagree")
    if encoding.logit.shape != labels.shape:
        raise ValueError("One classification logit is required per examination")
    image = encoding.ct.detach().double().cpu().numpy()
    report = encoding.text.detach().double().cpu().numpy()
    dots = image @ report.T
    norms = np.outer(np.linalg.norm(image, axis=1), np.linalg.norm(report, axis=1))
    if np.any(norms <= 0):
        raise ValueError("Cosine normalization requires nonzero features")
    similarities = dots / (norms * d.reported.temperature)
    horizontal = np.logaddexp.reduce(similarities, axis=1)
    vertical = np.logaddexp.reduce(similarities, axis=0)
    reference = (horizontal + vertical - 2 * np.diag(similarities)).mean() / 2
    signed = encoding.logit.detach().double().cpu().numpy() * (1 - 2 * labels.cpu().numpy())
    reference += d.reported.classification_weight * np.logaddexp(0, signed).mean()
    loss = objective(encoding, labels, d, "paired")
    if not math.isfinite(reference) or not math.isclose(
        reference, loss.item(), rel_tol=2e-6, abs_tol=2e-6
    ):
        raise ValueError("Objective differs from the double precision calculation")
    return loss


def verify_update(trainer: Trainer, loss: Tensor) -> None:
    trainer.optimizer.zero_grad(set_to_none=True)
    torch.autograd.backward(loss)
    selected = {"ct.stem.weight", "text.bert.word.weight", "classifier.weight"}
    predictions = {}
    config = trainer.design.reported
    options = trainer.optimizer.param_groups[0]
    if options["weight_decay"] != config.decay or options["lr"] != config.lr:
        raise ValueError("Optimizer settings differ from the design")
    for name, p in trainer.base.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None or not torch.isfinite(p.grad).all():
            raise ValueError("Missing or nonfinite training gradient")
        if name in selected:
            grad = p.grad.detach().flatten()
            index = int(torch.argmax(grad.abs()))
            g = float(grad[index])
            initial = float(p.detach().flatten()[index])
            if not g:
                raise ValueError("No gradient reached a required branch")
            result = initial * (1 - config.lr * config.decay) - config.lr * g / (
                abs(g) + options["eps"]
            )
            predictions[name] = (index, initial, result)
    if predictions.keys() != selected:
        raise ValueError("A required training branch is missing")
    trainer.optimizer.step()
    trainer.progress.updates += 1
    for name, (index, initial, result) in predictions.items():
        value = float(trainer.base.get_parameter(name).detach().flatten()[index])
        if initial == value or not math.isclose(result, value, rel_tol=2e-6, abs_tol=1e-7):
            raise ValueError("Initial AdamW update differs from the independent formula")


def compare_state(a: Any, b: Any) -> None:
    if type(a) is not type(b):
        raise ValueError("State type changed on reload")
    if isinstance(a, Tensor):
        if a.dtype != b.dtype or not torch.equal(a.cpu(), b.cpu()):
            raise ValueError("Parameter or optimizer tensor changed")
    elif isinstance(a, dict):
        if a.keys() != b.keys():
            raise ValueError("State keys differ")
        for name in a:
            compare_state(a[name], b[name])
    elif isinstance(a, (list, tuple)):
        for left, right in zip(a, b, strict=True):
            compare_state(left, right)
    elif a != b:
        raise ValueError("Training metadata changed on reload")


def exercise(d: Design, count: int, target: Path) -> None:
    rows = training_rows(d, count)
    inspect_encoder(Path(d.engineering.bert), d.reported.token_limit)
    batch = next(iter(batches(rows, d, "paired")))
    inspect_batch(batch, rows, d)
    runtime = Runtime(0, 1, torch.device(d.engineering.device))
    trainer = Trainer(d, "paired", runtime)
    placed = batch.to(runtime.device)
    encoding = trainer.model(placed)
    loss = verify_objective(encoding, placed.labels, d)
    verify_update(trainer, loss)
    local = replace(d, engineering=replace(d.engineering, output=str(target)))
    trainer.design = local
    trainer.snapshot(False)
    path = run_file(local, "paired", "last")
    state = load_state(path)
    compare_state(trainer.base.state_dict(), state["weights"])
    compare_state(trainer.optimizer.state_dict(), state["optimizer"])
    if set(state["design"]["engineering"]) & {"bert", "source", "output"}:
        raise ValueError("Storage locations persisted in training state")
    del trainer, encoding, loss
    gc.collect()
    restored = Trainer(local, "paired", runtime, resume=True)
    compare_state(restored.base.state_dict(), state["weights"])
    compare_state(restored.optimizer.state_dict(), state["optimizer"])
    if restored.progress.updates != 1:
        raise ValueError("Recovery did not preserve the update count")


def review(count: int, overrides: list[str]) -> dict[str, Any]:
    d = read_design(overrides)
    if d.engineering.precision != "float32":
        raise ValueError("Independent numerical review requires float32")
    parent = Path(d.engineering.output)
    if not Path(d.engineering.source).is_file() or not run_file(d, "masked").is_file():
        return {
            "status": "BLOCKED",
            "reason": "Linked training data and fitted masked weights required",
        }
    with tempfile.TemporaryDirectory(dir=parent) as folder:
        exercise(d, count, Path(folder))
    return {"status": "PASS", "pairs": count, "updates": 1}


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--pairs", type=int, default=2)
    args.add_argument("--set", action="append", default=[])
    opts = args.parse_args()
    try:
        outcome = review(opts.pairs, opts.set)
    except (RuntimeError, OSError, ValueError, KeyError, TypeError, OverflowError):
        outcome = {"status": "FAIL", "reason": "Review input, objective, update or state recovery"}
    aggregate_only(outcome)
    print(json.dumps(outcome))
    raise SystemExit({"PASS": 0, "FAIL": 1, "BLOCKED": 2}[outcome["status"]])
