import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any, Iterator, Sequence

import numpy as np
import numpy.typing as npt
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from .memory import Unavailable
from .protocol import Design

Vector = npt.NDArray[np.float64]
Indices = npt.NDArray[np.int64]
Flags = npt.NDArray[np.bool_]


@dataclass(frozen=True)
class Observations:
    y: Vector
    p: Vector

    def __post_init__(self) -> None:
        if self.y.ndim != 1 or self.y.shape != self.p.shape or self.y.size == 0:
            raise ValueError("Nonempty paired observations required")
        if not np.isin(self.y, [0, 1]).all():
            raise ValueError("Nonbinary endpoint")
        if not np.isfinite(self.p).all() or self.p.min() < 0 or self.p.max() > 1:
            raise ValueError("Invalid probability")

    @property
    def distinct(self) -> bool:
        return bool(self.y.min() != self.y.max())

    def subset(self, idx: Indices) -> "Observations":
        return Observations(self.y[idx], self.p[idx])

    def flags(self, threshold: float) -> Flags:
        return self.p >= threshold

    def auc(self) -> float:
        if not self.distinct:
            raise Unavailable("AUROC requires both outcomes")
        return float(roc_auc_score(self.y, self.p))


def ratio(a: int, b: int) -> float | None:
    return a / b if b else None


def interval(values: Vector) -> list[float]:
    return [float(v) for v in np.quantile(values, [0.025, 0.975])]


def quartiles(values: Sequence[float]) -> dict[str, float | int | None]:
    if not len(values):
        return {"n": 0, "median": None, "q1": None, "q3": None}
    low, mid, high = np.quantile(values, [0.25, 0.5, 0.75])
    return {"n": len(values), "median": float(mid), "q1": float(low), "q3": float(high)}


def wilson(success: int, n: int) -> dict[str, Any]:
    if not 0 <= success <= n:
        raise ValueError("Invalid binomial counts")
    if n == 0:
        return {"numerator": 0, "denominator": 0, "rate": None, "ci": None}
    p = success / n
    z = NormalDist().inv_cdf(0.975)
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return {
        "numerator": success,
        "denominator": n,
        "rate": p,
        "ci": [max(0.0, center - radius), min(1.0, center + radius)],
    }


def operating_threshold(y: Vector, p: Vector, sensitivity: float) -> float:
    data = Observations(y, p)
    positives = np.sort(p[data.y == 1])[::-1]
    if not len(positives) or not 0 < sensitivity <= 1:
        raise Unavailable("Cannot set the operating sensitivity")
    return float(positives[math.ceil(sensitivity * len(positives)) - 1])


def confusion(y: Vector, flag: Flags) -> dict[str, Any]:
    if flag.shape != y.shape or flag.dtype != bool:
        raise ValueError("Flags must align with outcomes")
    event = y == 1
    tp = int((event & flag).sum())
    fp = int((~event & flag).sum())
    fn = int(event.sum()) - tp
    tn = len(y) - tp - fn - fp
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "alerts": tp + fp,
        "per100": 100 * (tp + fp) / len(y),
        "sensitivity": wilson(tp, tp + fn),
        "specificity": wilson(tn, tn + fp),
        "ppv": wilson(tp, tp + fp),
        "npv": wilson(tn, tn + fn),
        "false_alerts_per1000": 1000 * fp / len(y),
        "misses_per1000": 1000 * fn / len(y),
    }


def sample_strata(
    y: Vector, count: int, rng: np.random.Generator
) -> Iterator[tuple[Indices, Indices]]:
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    if not len(pos) or not len(neg):
        raise Unavailable("Both strata required for bootstrap")
    for offset in range(0, count, 64):
        n = min(64, count - offset)
        yield rng.choice(pos, (n, len(pos))), rng.choice(neg, (n, len(neg)))


def batch_auc(p: Vector, pos: Indices, neg: Indices) -> Vector:
    result = np.empty(len(pos))
    for i, (a, b) in enumerate(zip(pos, neg, strict=True)):
        scores = np.sort(p[b])
        above = np.searchsorted(scores, p[a], "left")
        at_least = np.searchsorted(scores, p[a], "right")
        result[i] = (above + at_least).mean() / (2 * len(b))
    return result


def resampled_auc(
    data: Observations, draws: int, rng: np.random.Generator, paired: Vector | None = None
) -> Vector:
    chunks = []
    for pos, neg in sample_strata(data.y, draws, rng):
        values = batch_auc(data.p, pos, neg)
        if paired is not None:
            values -= batch_auc(paired, pos, neg)
        chunks.append(values)
    return np.concatenate(chunks)


def difference(
    first: Observations, second: Observations, paired: bool, d: Design
) -> dict[str, Any]:
    rng = np.random.default_rng(d.engineering.seed)
    count = d.reported.auc_draws
    if paired and not np.array_equal(first.y, second.y):
        raise ValueError("Paired samples must have identical aligned outcomes")
    values = resampled_auc(first, count, rng, second.p if paired else None)
    if not paired:
        values -= resampled_auc(second, count, rng)
    return {"difference": first.auc() - second.auc(), "ci": interval(values), "paired": paired}


def median_difference(after: list[float], before: list[float], d: Design) -> dict[str, Any]:
    if not after or not before:
        raise Unavailable("Both periods need durations")
    rng = np.random.default_rng(d.engineering.seed)
    groups = []
    for data in (after, before):
        pieces = []
        for start in range(0, d.reported.median_draws, 128):
            n = min(d.reported.median_draws - start, 128)
            samples = rng.choice(data, size=(n, len(data)))
            pieces.append(np.median(samples, axis=1))
        groups.append(np.concatenate(pieces))
    change = float(np.median(after) - np.median(before))
    baseline = float(np.median(before))
    return {
        "difference": change,
        "ci": interval(groups[0] - groups[1]),
        "reduction": -change / baseline if baseline else None,
    }


@dataclass
class LogisticLink:
    intercept: float
    slopes: Vector

    @classmethod
    def fit(cls, x: Vector, y: Vector) -> "LogisticLink":
        if len(np.unique(y)) < 2 or len(y) != len(x):
            raise Unavailable("Logistic fit requires paired values and both classes")
        features = x.reshape(len(y), -1)
        if not np.isfinite(features).all():
            raise ValueError("Nonfinite calibration input")
        model = LogisticRegression(C=1e8, solver="lbfgs", tol=1e-10, max_iter=1000)
        model.fit(features, y)
        if max(model.n_iter_) >= 1000:
            raise Unavailable("Logistic fit did not converge")
        return cls(float(model.intercept_[0]), np.asarray(model.coef_[0], dtype=float))

    def probabilities(self, x: Vector) -> Vector:
        logits = x.reshape(len(x), -1) @ self.slopes + self.intercept
        return np.asarray(expit(logits), dtype=np.float64)


def calibration(data: Observations) -> dict[str, Any]:
    true, p = data.y, data.p
    predicted = logit(np.clip(p, 1e-7, 1 - 1e-7))
    slope = intercept = offset = None
    if data.distinct:
        left, right = -64.0, 64.0
        for _ in range(80):
            middle = (left + right) / 2
            if expit(predicted + middle).mean() < true.mean():
                left = middle
            else:
                right = middle
        offset = (left + right) / 2
        if np.ptp(predicted) > 0:
            fitted = LogisticLink.fit(predicted, true)
            slope = float(fitted.slopes[0])
            intercept = fitted.intercept
    bins = []
    for indices in np.array_split(np.argsort(p, kind="stable"), min(len(p), 5)):
        bins.append(
            {
                "n": len(indices),
                "observed": float(true[indices].mean()),
                "predicted": float(p[indices].mean()),
            }
        )
    return {
        "slope": slope,
        "intercept": intercept,
        "offset_intercept": offset,
        "observed_minus_predicted": float((true - p).mean()),
        "brier": float(np.mean((true - p) ** 2)),
        "quintiles": bins,
    }


def benefit(data: Observations, threshold: float) -> dict[str, float]:
    if not 0 <= threshold < 1:
        raise ValueError("Expected threshold below one")
    odds = threshold / (1 - threshold)
    flagged = data.flags(threshold)
    utility = data.y - (1 - data.y) * odds
    return {
        "threshold": threshold,
        "model": float(np.mean(utility * flagged)),
        "all": float(utility.mean()),
        "none": 0.0,
    }


def discrimination(data: Observations, d: Design) -> dict[str, Any]:
    values: dict[str, Any] = {
        "n": len(data.y),
        "events": int(data.y.sum()),
        "auroc": None,
        "ci": None,
        "ap": None,
    }
    if data.y.any():
        values["ap"] = float(average_precision_score(data.y, data.p))
    if data.distinct:
        rng = np.random.default_rng(d.engineering.seed)
        values["auroc"] = data.auc()
        values["ci"] = interval(resampled_auc(data, d.reported.auc_draws, rng))
    return values


def performance(data: Observations, threshold: float, d: Design) -> dict[str, Any]:
    values = discrimination(data, d)
    values["operating"] = confusion(data.y, data.flags(threshold))
    values["threshold"] = threshold
    values["calibration"] = calibration(data)
    values["net_benefit"] = benefit(data, threshold) if threshold < 1 else None
    values["curve"] = [benefit(data, t) for t in d.thresholds()]
    if data.distinct:
        fpr, tpr, _ = roc_curve(data.y, data.p)
        values["roc"] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
    return values
