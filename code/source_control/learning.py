import hashlib
import logging
import math
import os
import random
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, cast

import numpy as np
import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.amp.grad_scaler import GradScaler
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Sampler

from .accrual import Cohort, Exam
from .alignment import Aligner, Encoding, objective
from .inputs import Batch, Examinations, collate
from .memory import Unavailable
from .protocol import Design, set_seed
from .windows import MaskedVolume

LOG = logging.getLogger("source_control")


@dataclass(frozen=True)
class Runtime:
    rank: int
    world: int
    device: torch.device

    @classmethod
    def start(cls, d: Design) -> "Runtime":
        world = int(os.environ.get("WORLD_SIZE", "1"))
        device = torch.device(d.engineering.device)
        if device.type == "cuda":
            local = int(os.environ.get("LOCAL_RANK", "0"))
            torch.cuda.set_device(local)
            device = torch.device("cuda", local)
        if d.reported.batch % world:
            raise ValueError("Global batch must divide across ranks")
        if world > 1:
            dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
        return cls(dist.get_rank() if world > 1 else 0, world, device)

    def close(self) -> None:
        if self.world > 1:
            dist.destroy_process_group()

    def wrap(self, model: nn.Module) -> nn.Module:
        model.to(self.device)
        if self.world == 1:
            return model
        ids = [self.device.index] if self.device.type == "cuda" else None
        return DistributedDataParallel(model, device_ids=ids, broadcast_buffers=False)

    def average(self, value: float) -> float:
        if self.world == 1:
            return value
        total = torch.tensor(value, device=self.device)
        dist.all_reduce(total)
        return float(total) / self.world

    def random_states(self) -> list[dict[str, Any]]:
        state = capture_rng(self.device)
        if self.world == 1:
            return [state]
        collected: list[dict[str, Any]] = [{} for _ in range(self.world)]
        dist.all_gather_object(collected, state)
        return collected


def capture_rng(device: torch.device) -> dict[str, Any]:
    state_tuple: Any = np.random.get_state()
    algorithm, keys, position, has_gaussian, cached = state_tuple
    state = {
        "cpu": torch.get_rng_state(),
        "host": random.getstate(),
        "numpy": (algorithm, keys.tolist(), position, has_gaussian, cached),
    }
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def restore_rng(state: dict[str, Any], device: torch.device) -> None:
    torch.set_rng_state(state["cpu"])
    random.setstate(state["host"])
    algorithm, keys, position, has_gaussian, cached = state["numpy"]
    np.random.set_state(
        (algorithm, np.array(keys, dtype=np.uint32), position, has_gaussian, cached)
    )
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


class PairedBatches(Sampler[list[int]]):
    def __init__(self, n: int, batch: int, runtime: Runtime, seed: int):
        self.count = n // batch
        self.n = n
        self.batch = batch
        self.rank = runtime.rank
        self.ranks = runtime.world
        self.seed = seed
        self.epoch = 0
        if not self.count:
            raise Unavailable("Fewer examinations than a full training batch")

    def __len__(self) -> int:
        return self.count

    def __iter__(self) -> Iterator[list[int]]:
        order = list(range(self.n))
        random.Random(self.seed + self.epoch).shuffle(order)
        for start in range(0, self.count * self.batch, self.batch):
            yield order[start + self.rank : start + self.batch : self.ranks]


def batches(
    rows: list[Exam], d: Design, variant: str, sampler: PairedBatches | None = None
) -> Iterable[Batch]:
    dataset = Examinations(rows, d, variant)
    indices: Iterable[list[int]]
    if sampler is not None:
        indices = sampler
    else:
        size = d.reported.batch
        groups = [list(range(i, min(i + size, len(rows)))) for i in range(0, len(rows), size)]
        if variant == "paired" and groups and len(groups[-1]) == 1:
            if len(groups) == 1:
                raise Unavailable("Validation requires at least two pairs")
            last = groups.pop()
            groups[-1].extend(last)
        indices = groups
    return cast(
        Iterable[Batch],
        DataLoader(
            dataset, batch_sampler=indices, collate_fn=collate, num_workers=d.engineering.workers
        ),
    )


def save_state(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        name = Path(stream.name)
        try:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            name.unlink(missing_ok=True)
            raise
    os.replace(name, path)


def load_state(path: Path) -> dict[str, Any]:
    contents: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=True)
    return contents


def run_file(d: Design, variant: str, which: str = "best") -> Path:
    return Path(d.engineering.output) / variant / (which + ".pt")


def signature(d: Design) -> str:
    with Path(d.engineering.source).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def training_specification(fields: dict[str, Any]) -> dict[str, Any]:
    content = dict(fields)
    content["engineering"] = {
        key: value
        for key, value in fields["engineering"].items()
        if key not in {"bert", "source", "output"}
    }
    return content


def parameters(d: Design, variant: str) -> dict[str, Tensor]:
    path = run_file(d, variant)
    if not path.exists():
        raise Unavailable(f"Missing fitted variant {variant}")
    data = load_state(path)
    if data["variant"] != variant or data["data"] != signature(d):
        raise ValueError("Weights refer to a different cohort or variant")
    if training_specification(data["design"]) != training_specification(asdict(d)):
        raise ValueError("Weights refer to a different design")
    weights: dict[str, Tensor] = data["weights"]
    return weights


def initialize(d: Design, variant: str, previous: bool) -> nn.Module:
    if variant == "masked":
        return MaskedVolume(d)
    adaptation = variant.startswith("adapt_")
    net = Aligner(d, "paired" if adaptation else variant)
    if not previous:
        if adaptation:
            net.load_state_dict(parameters(d, "paired"))
        elif net.ct is not None:
            masked = parameters(d, "masked")
            net.ct.load_state_dict(
                {
                    name.removeprefix("trunk."): value
                    for name, value in masked.items()
                    if name.startswith("trunk.")
                }
            )
    return net


def loss_for(m: nn.Module, b: Batch, d: Design, variant: str, distributed: bool) -> Tensor:
    if variant == "masked":
        loss: Tensor = m(b.blocks)
        return loss
    output: Encoding = m(b)
    return objective(output, b.labels, d, variant, distributed)


@dataclass
class Progress:
    epoch: int = 0
    updates: int = 0
    best: float = math.inf
    stale: int = 0


class Trainer:
    def __init__(self, d: Design, variant: str, runtime: Runtime, resume: bool = False):
        self.runtime = runtime
        self.variant = variant
        self.design = d
        self.fingerprint = signature(d)
        self.adapt = variant.startswith("adapt_")
        self.task = "adapt" if self.adapt else variant
        e = d.engineering
        self.limit = (
            e.adapt_epochs
            if self.adapt
            else e.pretrain_epochs if variant == "masked" else d.reported.epochs
        )
        set_seed(e.seed)
        self.base = initialize(d, variant, resume)
        self.model = runtime.wrap(self.base)
        self.optimizer = torch.optim.AdamW(
            self.base.parameters(),
            lr=e.adapt_lr if self.adapt else d.reported.lr,
            weight_decay=d.reported.decay,
        )
        self.dtype = {
            "float16": torch.float16,
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
        }[e.precision]
        self.scaler = GradScaler(runtime.device.type, enabled=self.dtype == torch.float16)
        self.progress = Progress()
        set_seed(e.seed + runtime.rank)
        if resume:
            self.resume()

    def resume(self) -> None:
        saved = load_state(run_file(self.design, self.variant, "last"))
        if (
            saved["data"] != self.fingerprint
            or saved["variant"] != self.variant
            or training_specification(saved["design"])
            != training_specification(asdict(self.design))
        ):
            raise ValueError("Resume design mismatch")
        if len(saved["rng"]) != self.runtime.world:
            raise ValueError("Rank count changed since state was written")
        self.base.load_state_dict(saved["weights"])
        self.optimizer.load_state_dict(saved["optimizer"])
        self.scaler.load_state_dict(saved["scaler"])
        self.progress = Progress(**saved["progress"])
        set_seed(saved["seed"])
        restore_rng(saved["rng"][self.runtime.rank], self.runtime.device)

    def snapshot(self, improved: bool) -> None:
        rng = self.runtime.random_states()
        if self.runtime.rank == 0:
            common = {
                "weights": self.base.state_dict(),
                "progress": asdict(self.progress),
                "design": training_specification(asdict(self.design)),
                "variant": self.variant,
                "data": self.fingerprint,
                "seed": self.design.engineering.seed,
            }
            if improved:
                save_state(run_file(self.design, self.variant), common)
            save_state(
                run_file(self.design, self.variant, "last"),
                {
                    **common,
                    "rng": rng,
                    "optimizer": self.optimizer.state_dict(),
                    "scaler": self.scaler.state_dict(),
                },
            )
        if self.runtime.world > 1:
            dist.barrier()

    def update(self, batch: Batch) -> float:
        self.model.train()
        b = batch.to(self.runtime.device)
        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            self.runtime.device.type, dtype=self.dtype, enabled=self.dtype != torch.float32
        ):
            loss = loss_for(self.model, b, self.design, self.task, self.runtime.world > 1)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        torch.autograd.backward(self.scaler.scale(loss))
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.progress.updates += 1
        return float(loss.detach())

    @torch.no_grad()
    def validate(self, loader: Iterable[Batch]) -> float:
        self.base.eval()
        total = 0.0
        n = 0
        for batch in loader:
            b = batch.to(self.runtime.device)
            value = loss_for(self.base, b, self.design, self.task, False)
            total += float(value) * len(b.labels)
            n += len(b.labels)
        if n == 0 or not math.isfinite(total):
            raise ValueError("Invalid validation set or objective")
        return total / n

    def rows(self, cohort: Cohort) -> list[Exam]:
        if self.adapt:
            site = self.variant.removeprefix("adapt_")
            pool = [r for r in cohort.select("adapt") if r.site == site]
            if len(pool) < self.design.gradient_examples:
                raise Unavailable("Independent target-site adaptation examples required")
            return pool[: self.design.gradient_examples]
        return cohort.select("fit")

    def fit(self, cohort: Cohort) -> Progress:
        d = self.design
        rows = self.rows(cohort)
        sampler = PairedBatches(len(rows), d.reported.batch, self.runtime, d.engineering.seed)
        train = batches(rows, d, self.task, sampler)
        valid = batches(cohort.select("validation"), d, self.task)
        progress = self.progress
        while progress.epoch < self.limit:
            if self.task in d.fit_variants:
                if progress.stale >= d.engineering.patience:
                    break
            sampler.epoch = progress.epoch
            losses = [self.update(b) for b in train]
            average = self.runtime.average(sum(losses) / len(losses))
            metric = self.validate(valid) if self.task not in {"masked", "adapt"} else average
            progress.epoch += 1
            improved = metric < progress.best or self.task in {"masked", "adapt"}
            if improved:
                progress.best = metric
                progress.stale = 0
            else:
                progress.stale += 1
            self.snapshot(improved)
            if self.runtime.rank == 0:
                LOG.info(
                    "%s epoch %d training %.6f selection %.6f",
                    self.task,
                    progress.epoch,
                    average,
                    metric,
                )
        return progress
