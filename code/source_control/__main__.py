import argparse
import json
import logging
from pathlib import Path
from typing import Sequence

from .accrual import load_cohort
from .accrual_check import check_input, published_relations, reference
from .audit import summarize
from .comparisons import analyze_models, recorded_scores
from .derived import extract_table, read_derived
from .inventory import file_inventory, split_accounting
from .learning import Runtime, Trainer
from .memory import Unavailable
from .protocol import Design, read_design, save_json
from .reconcile import reconcile


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="source_control")
    root.add_argument("--set", action="append", default=[], metavar="FIELD=VALUE")
    sub = root.add_subparsers(dest="action", required=True)
    sub.add_parser("published-counts")
    inventory = sub.add_parser("inventory")
    inventory.add_argument("--derived", type=Path)
    inventory.add_argument("--read-volumes", action="store_true")
    fit = sub.add_parser("fit")
    fit.add_argument(
        "variant",
        choices=[
            "masked",
            "paired",
            "ct",
            "report",
            "early",
            "unaligned",
            "adapt_A",
            "adapt_B",
            "adapt_C",
            "panel",
        ],
    )
    fit.add_argument("--resume", action="store_true")
    audit = sub.add_parser("audit")
    source = audit.add_mutually_exclusive_group()
    source.add_argument("--recorded", type=Path)
    source.add_argument("--derived", type=Path)
    audit.add_argument("--charts", action="store_true")
    for action in (inventory, audit, fit):
        action.add_argument("--require-study", action="store_true")
    for action in (inventory, audit):
        action.add_argument("--columns", type=Path)
    return root


def train(d: Design, variant: str, resume: bool, require_study: bool = False) -> None:
    cohort = load_cohort(d)
    check_input(cohort, Path(d.engineering.output) / "training", require_study)
    runtime = Runtime.start(d)
    try:
        if variant == "panel":
            if resume:
                raise ValueError("Resume a named fit")
            tasks = ["masked", *d.fit_variants]
        else:
            tasks = [variant]
        for stage in tasks:
            Trainer(d, stage, runtime, resume).fit(cohort)
    finally:
        runtime.close()


def run(args: Sequence[str] | None = None) -> None:
    options = parser().parse_args(args)
    d = read_design(options.set)
    folder = Path(d.engineering.output)
    if options.action == "published-counts":
        reported = reference()
        summary = published_relations(reported)
        logging.info("%s", json.dumps({"reference": reported, "reconciliation": summary}, indent=2))
        if summary["status"] != "PASS":
            raise ValueError("Published counts disagree")
        return
    if options.action == "fit":
        train(d, options.variant, options.resume, options.require_study)
        return
    if options.columns and not options.derived:
        raise ValueError("Use --columns with --derived")
    if options.action == "inventory":
        if options.derived:
            if options.read_volumes:
                raise ValueError("Derived tables do not contain raw volumes")
            cohort, scores = extract_table(options.derived, options.columns)
            counts = {"accrual": cohort.summary(), "rows_with_probabilities": len(scores)}
        else:
            cohort = load_cohort(d)
            counts = split_accounting(cohort, d)
        counts["comparison"] = check_input(cohort, folder, options.require_study)["status"]
        if options.read_volumes:
            counts["files"] = file_inventory(cohort, d)
        save_json(folder / "inventory.json", counts)
        return
    if options.derived:
        cohort, panel = read_derived(options.derived, d, options.columns)
        name = "derived"
        check_input(cohort, folder / name, options.require_study)
    else:
        cohort = load_cohort(d)
        name = "recorded" if options.recorded else "fitted"
        check_input(cohort, folder / name, options.require_study)
        panel = (
            recorded_scores(options.recorded, cohort, d)
            if options.recorded
            else analyze_models(cohort, d)
        )
    save_json(folder / name / "blocked.json", panel.blocked)
    result = summarize(cohort, panel, d)
    reconcile(result)
    save_json(folder / name / "tables.json", result)
    if options.charts:
        from .charts import render

        render(cohort, result, folder / name / "figures", d)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        run()
    except Unavailable as problem:
        raise SystemExit(str(problem)) from None
    except OSError:
        raise SystemExit("Unable to open study files or write the requested output") from None
    except (ValueError, KeyError, TypeError, OverflowError) as problem:
        if type(problem) is ValueError and problem.__traceback__:
            trace = problem.__traceback__
            while trace.tb_next:
                trace = trace.tb_next
            if trace.tb_frame.f_globals.get("__package__") == "source_control":
                raise SystemExit(str(problem)) from None
        raise SystemExit("Invalid examination data or study settings") from None
