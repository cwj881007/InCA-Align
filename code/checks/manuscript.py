import argparse
import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from checks.read_published import compare, page
from source_control.protocol import read_design


def normalized(text: str) -> str:
    joined = re.sub(r"(?<=\w)-\n(?=\w)", "", text)
    return " ".join(joined.split())


@dataclass
class Methods:
    pages: dict[int, str]
    observed: dict[str, Any] = field(default_factory=dict)
    anchors: dict[str, list[int]] = field(default_factory=dict)
    page_for: dict[str, int] = field(default_factory=dict)

    @classmethod
    def load(cls, document: Path) -> "Methods":
        return cls({n: page(document, n) for n in (6, 11, 12, 13, 17, 18, 19, 20, 21)})

    def locate(self, number: int, pattern: str) -> re.Match[str]:
        match = re.search(pattern, normalized(self.pages[number]), re.I)
        if not match:
            raise ValueError(f"Method detail missing from page {number}")
        return match

    def record(self, key: str, value: Any, number: int) -> None:
        if key in self.observed:
            raise ValueError("Repeated protocol setting")
        self.observed[key] = value
        self.page_for[key] = number

    def quantity(self, key: str, number: int, pattern: str, divisor: int = 1) -> None:
        digits = self.locate(number, pattern).group(1).replace(",", "")
        self.record(key, float(digits) / divisor, number)

    def anchor(self, claim: str, number: int, *patterns: str) -> None:
        for pattern in patterns:
            self.locate(number, pattern)
        self.anchors.setdefault(claim, []).append(number)

    def population(self) -> None:
        self.anchor(
            "accrual",
            17,
            r"aged 18 years or older",
            r"at least 6 h before imaging",
            r"Sepsis-3",
            r"1 January 2019",
            r"30 September 2025",
        )
        self.anchor("patients", 17, r"split 80/20 by patient", r"reserved as the site context bank")
        self.anchor(
            "endpoint",
            17,
            r"within 24 h after the index CT",
            r"percutaneous drainage",
            r"surgical exploration",
            r"third adjudicating",
        )
        self.anchor(
            "missing", 17, r"without a linked report at scoring time", r"counted as abstentions"
        )
        self.quantity("reported.derivation_fraction", 17, r"split (\d+)/\d+ by patient", 100)
        self.quantity(
            "reported.reserve", 17, r"(\d+) examinations reserved as the site context bank"
        )
        self.anchor("geometry", 17, r"portal-venous phase CT volume")
        values = self.locate(17, r"resampled to ([\d.]+) × ([\d.]+) × ([\d.]+) mm").groups()
        self.record("reported.spacing_xyz", [float(v) for v in values], 17)
        self.quantity("reported.slices", 17, r"divided into (\d+)-slice blocks")
        self.quantity("reported.token_limit", 17, r"truncated at (\d+) tokens")
        self.anchor(
            "baseline",
            17,
            r"Baseline clinical characteristics",
            r"lactate",
            r"days in intensive care",
        )

    def encoders(self) -> None:
        self.anchor(
            "language",
            18,
            r"PubMedBERT",
            r"token to sentence",
            r"sentence to report embeddings by attention",
        )
        self.anchor("pretraining", 18, r"masked volume modelling on the derivation-site CT")
        self.anchor(
            "vision",
            18,
            r"3D Swin-style transformer",
            r"hierarchical attention",
            r"attention pooling across blocks",
        )
        self.anchor("alignment", 18, r"symmetric InfoNCE", r"cos\(zi , ti \)", r"cos\(ti , zi \)")
        self.anchor(
            "classification",
            18,
            r"classification head on the concatenated",
            r"binary cross-entropy",
        )
        self.anchor("optimization", 18, r"AdamW", r"early stopping on a validation subset")
        self.anchor("calibration_link", 18, r"logistic link fitted on the derivation split")
        self.quantity("reported.joint", 18, r"(\d+)-dimensional joint space")
        self.quantity("reported.batch", 18, r"batch of (\d+) paired examinations")
        self.quantity("reported.temperature", 18, r"temperature τ = ([\d.]+\d)")
        self.quantity(
            "reported.classification_weight", 18, r"plus ([\d.]+) times the classification"
        )
        self.quantity("reported.decay", 18, r"weight decay ([\d.]+)")
        self.quantity("reported.epochs", 18, r"(\d+) epochs with early stopping")
        exponent = self.locate(18, r"learning rate 10[−-](\d+)").group(1)
        self.record("reported.lr", 10.0 ** -int(exponent), 18)
        batch = self.locate(18, r"batch size (\d+) and \d+ epochs").group(1)
        if self.observed["reported.batch"] != int(batch):
            raise ValueError("Inconsistent training and contrastive batch sizes")

    def adaptation(self) -> None:
        self.anchor(
            "prototypes",
            19,
            r"L2-normalised concatenation",
            r"unit length",
            r"prototype minus its similarity",
            r"No gradient update",
        )
        self.anchor("support", 19, r"most recent adjudicated", r"never including the query itself")
        self.anchor("site_gradient", 19, r"gradient fine-tuning")
        self.anchor(
            "comparators",
            19,
            r"report-only PubMedBERT",
            r"late fusion by logistic combination",
            r"qSOFA",
            r"same examinations and endpoint",
        )
        self.anchor(
            "components",
            19,
            r"no contrastive alignment loss",
            r"image-only context memory",
            r"negative control",
        )
        self.quantity("reported.context", 19, r"context memory of (\d+) labelled")
        self.quantity("reported.attention_temperature", 19, r"temperature ([\d.]+)\)")
        self.quantity("gradient_examples", 19, r"gradient fine-tuning on (\d+) labelled")
        self.anchor(
            "sweep", 11, r"Context size k", r"Site-held-out external", r"Prospective silent-mode"
        )
        support = self.pages[11].split("a Support-set size")[1].split("b Ablations")[0]
        sizes = [int(k) for k in re.findall(r"^(\d+)\s+0\.\d+", support, re.M)]
        if not sizes or max(sizes) != int(self.locate(19, r"context size 0 to (\d+)").group(1)):
            raise ValueError("Support grid does not agree across the table and methods")
        self.record("context_sizes", sizes, 11)
        components = {
            "other_site": "Context set drawn from other",
            "text": "Text-only context memory",
            "image": "Image-only context memory",
            "permuted": "Label-permuted context set",
        }
        present = [key for key, title in components.items() if title in self.pages[11]]
        self.record("memory_controls", sorted(present), 11)

    def analysis(self) -> None:
        self.anchor("ranking", 20, r"95% bootstrap percentile intervals", r"average precision")
        self.anchor(
            "threshold", 20, r"exported unchanged", r"Wilson intervals", r"per 100 examinations"
        )
        self.anchor(
            "calibration",
            20,
            r"slope and intercept of logistic recalibration",
            r"calibration-in-the-large",
            r"Brier score",
        )
        self.anchor("decision", 20, r"Net benefit", r"treating none")
        self.anchor("differences", 20, r"Paired AUROC differences", r"independent cohorts")
        self.anchor("differences", 21, r"AUROC of at least 0.85", r"against the best comparator")
        self.anchor(
            "time", 20, r"Differences in medians", r"minimum clinically important difference"
        )
        self.quantity("reported.target_sensitivity", 20, r"score giving (\d+)% sensitivity", 100)
        self.quantity("reported.auc_draws", 20, r"intervals from ([\d,]+) resamples")
        self.quantity("reported.median_draws", 20, r"medians were estimated with ([\d,]+)")
        grid = self.locate(
            20, r"thresholds from ([\d.]+) to ([\d.]+) in increments of ([\d.]+)"
        ).groups()
        for key, value in zip(("start", "stop", "step"), grid, strict=True):
            self.record("decision." + key, float(value), 20)
        self.anchor("equity", 13, r"Age ≥65", r"SOFA ≥9", r"Lactate ≥4", r"Deprivation Q5")
        self.anchor("equity", 21, r"not adjusted for multiplicity")
        self.anchor(
            "derived",
            21,
            r"examination-?level clinical variables",
            r"workflow timestamps",
            r"outcome labels",
            r"on reasonable request",
        )

    def prospective(self) -> None:
        self.anchor(
            "safety", 20, r"near-miss", r"permanent harm", r"running cost", r"wrong-patient linkage"
        )
        self.anchor(
            "arms", 6, r"alerted and acknowledged within", r"triage flagged it", r"team caught"
        )
        self.anchor("monitoring", 20, r"six consecutive two-week blocks")
        self.quantity("rolling.acknowledgement_minutes", 20, r"acknowledgement within (\d+) min")
        self.quantity("rolling.auroc_floor", 20, r"rolling AUROC fell below ([\d.]+)")
        self.quantity("rolling.ppv_floor", 20, r"positive predictive value fell below ([\d.]+)")
        self.quantity(
            "rolling.mcid_minutes", 20, r"of (\d+) min in time to a source-control decision"
        )
        self.quantity("rolling.delay_hours", 12, r"after >(\d+) h, n")
        counts = self.locate(20, r"Monitoring used (\w+) consecutive (\w+)-week blocks")
        names = {"two": 2, "six": 6}
        self.record("rolling.blocks", names[counts.group(1)], 20)
        self.record("rolling.days", 7 * names[counts.group(2)], 20)

    def inspect(self) -> dict[str, Any]:
        self.population()
        self.encoders()
        self.adaptation()
        self.analysis()
        self.prospective()
        design = asdict(read_design())
        actual = {}
        for section in ("reported", "rolling", "decision"):
            for name, value in design[section].items():
                actual[section + "." + name] = value
        actual["memory_controls"] = sorted(design["memory_controls"])
        actual["gradient_examples"] = design["gradient_examples"]
        actual["context_sizes"] = design["context_sizes"]
        if actual.keys() != self.observed.keys():
            raise ValueError("Publication settings do not cover every reported configuration field")
        failed = []
        for key, expected in self.observed.items():
            value = actual[key]
            matched = (
                math.isclose(value, expected, rel_tol=1e-10)
                if isinstance(expected, float)
                else value == expected
            )
            if not matched:
                failed.append(key)
        return {
            "status": "FAIL" if failed else "PASS",
            "mismatches": failed,
            "setting_pages": self.page_for,
            "claim_pages": self.anchors,
        }


def inspect_paper(path: Path) -> dict[str, Any]:
    counts = compare(path)
    protocol = Methods.load(path).inspect()
    return {"counts": counts, "methods": protocol}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manuscript", type=Path)
    outcome = inspect_paper(parser.parse_args().manuscript)
    print(json.dumps(outcome))
    if outcome["methods"]["status"] != "PASS":
        raise SystemExit(1)
