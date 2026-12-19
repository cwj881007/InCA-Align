import argparse
import ast
import hashlib
import io
import json
import logging
import re
import tokenize
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def relative(path: Path, folder: Path) -> str:
    return path.relative_to(folder).as_posix()


def file_inventory(root: Path) -> list[Path]:
    files = []
    for path in sorted(root.rglob("*")):
        if path.name in {".github", "workflows", "records", "runs", "resources", "__pycache__"}:
            raise ValueError("Local resources or working directories in distribution")
        if path.is_symlink():
            raise ValueError("Archive includes a symbolic link")
        if not path.is_file():
            continue
        if path.suffix.lower() == ".md" and path != root / "README.md":
            raise ValueError("Additional documentation file")
        if path.stat().st_nlink != 1:
            raise ValueError("Unexpected shared file")
        if path.suffix.lower() in {
            ".pt",
            ".npy",
            ".npz",
            ".bin",
            ".pyc",
            ".csv",
            ".tsv",
            ".jsonl",
            ".dcm",
            ".nii",
            ".gz",
            ".safetensors",
            ".xml",
            ".log",
        }:
            raise ValueError("Unexpected data, binary or documentation file")
        if path.suffix == ".py" and not path.is_relative_to(root / "code"):
            raise ValueError("Source outside the code tree")
        if path != root / "integrity_manifest.json":
            files.append(path)
    return files


def clean_text(path: Path) -> None:
    text = path.read_text(encoding="utf8")
    if "\x00" in text:
        raise ValueError("Nontext content")
    if re.search(r"(?<!\w)(?:[A-Za-z]:[\\/]|/(?:home|Users|opt|tmp|private|var|root|usr)/)", text):
        raise ValueError("Machine-specific location found")
    if re.search(r"\b[^\s@]+@[\w.-]+\.[A-Za-z]{2,}\b", text):
        raise ValueError("Contact address found")
    if re.search(r"-----BEGIN [A-Z ]*PRIVATE KEY-----", text):
        raise ValueError("Private key material found")
    if re.search(r"\b(?:ghp_|github_pat_|sk-)[a-zA-Z0-9_-]{24,}", text):
        raise ValueError("Credential pattern found")


def defined_names(tree: ast.Module) -> dict[str, int]:
    names = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            names[node.name] = node.lineno
            if isinstance(node, ast.ClassDef):
                for child in node.body:
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        names[node.name + "." + child.name] = child.lineno
    return names


def function_bodies(tree: ast.Module) -> Iterable[tuple[str, str]]:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if any(isinstance(x, ast.Pass) for x in node.body):
                raise ValueError("Empty statement in function")
            if len(node.body) == 1:
                only = node.body[0]
                if isinstance(only, ast.Expr) and isinstance(only.value, ast.Constant):
                    raise ValueError("Empty implementation")
            if len(node.body) >= 3:
                body = ast.Module(body=node.body, type_ignores=[])
                yield node.name, ast.dump(body, include_attributes=False)


def import_targets(tree: ast.Module) -> set[str]:
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level and node.module:
                imports.add(node.module.split(".")[0])
            elif node.module and node.module.startswith("source_control."):
                imports.add(node.module.split(".")[1])
    return imports


def reachable(edges: dict[str, set[str]]) -> set[str]:
    todo = ["__init__", "__main__"]
    visited = set()
    while todo:
        current = todo.pop()
        if current not in edges:
            raise ValueError("Unresolved source import")
        if current in visited:
            continue
        visited.add(current)
        todo.extend(edges[current] - visited)
    return visited


@dataclass
class Source:
    path: str
    symbols: dict[str, int]
    nonblank: int
    substantive: int
    dependencies: set[str]


def parse_source(root: Path, path: Path, seen: dict[str, str]) -> Source:
    text = path.read_text(encoding="utf8")
    tree = ast.parse(text)
    name = relative(path, root)
    nonblank = sum(bool(line.strip()) for line in text.splitlines())
    lines = set()
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type == tokenize.COMMENT:
            raise ValueError("Comment in source")
        if token.type in {tokenize.NAME, tokenize.STRING, tokenize.NUMBER}:
            lines.add(token.start[0])
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and isinstance(node.test, ast.Constant):
            raise ValueError("Constant branch in source")
        if (
            isinstance(node, ast.Raise)
            and isinstance(node.exc, ast.Name)
            and node.exc.id == "NotImplementedError"
        ):
            raise ValueError("Unimplemented operation")
    for function, body in function_bodies(tree):
        if body in seen:
            raise ValueError(f"Duplicate functions {seen[body]} and {function}")
        seen[body] = function
    return Source(name, defined_names(tree), nonblank, len(lines), import_targets(tree))


def validate_claims(root: Path, files: dict[str, Source]) -> dict[str, Any]:
    mapping = json.loads((root / "claim_to_code.json").read_text(encoding="utf8"))
    ids = set()
    resolved = {}
    for item in mapping["claims"]:
        ident = item["id"]
        if ident in ids or not item["location"] or not item["claim"]:
            raise ValueError("Missing or duplicated study reference")
        ids.add(ident)
        if not item["code"] or not item["checks"]:
            raise ValueError("Missing implementation or check")
        pairs = []
        for reference in [*item["code"], *item["checks"]]:
            path, method = reference.split(":")
            if path not in files or method not in files[path].symbols:
                raise ValueError(f"Unresolved symbol {reference}")
            pairs.append({"reference": reference, "line": files[path].symbols[method]})
        resolved[ident] = pairs
    return resolved


def review_report(root: Path, files: dict[str, Source]) -> None:
    report = json.loads((root / "verification_report.json").read_text(encoding="utf8"))
    accepted = {"PASS", "FAIL", "BLOCKED", "NOT_RUN"}
    if any(r["status"] not in accepted for r in report["checks"]):
        raise ValueError("Unknown check state")
    incomplete = any(r["status"] != "PASS" for r in report["checks"])
    if incomplete and report["status"] not in {"PARTIALLY_VERIFIED", "UNVERIFIED"}:
        raise ValueError("Unsupported verification level")
    if not report["checks"]:
        raise ValueError("Verification record is empty")
    by_name = {item["check"]: item for item in report["checks"]}
    if len(by_name) != len(report["checks"]):
        raise ValueError("Repeated check name")
    mapping = json.loads((root / "claim_to_code.json").read_text(encoding="utf8"))
    reference = json.loads((root / "code/design/accrual_reference.json").read_text(encoding="utf8"))
    digest = mapping["paper_sha256"]
    if digest != report["paper_sha256"] or digest != reference["paper_sha256"]:
        raise ValueError("Manuscript fingerprints differ")
    ids = {item["id"] for item in mapping["claims"]}
    if ids != set(report["method_pages"]):
        raise ValueError("Incomplete manuscript locators")
    if any(not pages or min(pages) < 1 for pages in report["method_pages"].values()):
        raise ValueError("Invalid method page range")
    for item in report["checks"]:
        if item["status"] in {"BLOCKED", "NOT_RUN"} and not item.get("reason"):
            raise ValueError("Missing limitation")
        if item["status"] == "FAIL" and not item.get("discrepancies"):
            raise ValueError("Missing discrepancy description")
        for symbol in item.get("references", []):
            path, method = symbol.split(":")
            if path not in files or method not in files[path].symbols:
                raise ValueError("Unresolved evidence symbol")
    readme = (root / "README.md").read_text(encoding="utf8")
    if not readme.startswith("# " + mapping["title"] + "\n"):
        raise ValueError("Publication title mismatch")
    if any(chr(0x4E00) <= c <= chr(0x9FFF) for c in readme):
        raise ValueError("Unexpected language in the project introduction")


def distinct_sequences(paths: list[Path]) -> int:
    seen = set()
    width = 8
    for path in paths:
        if path.suffix != ".py":
            continue
        lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
        for i in range(len(lines) - width + 1):
            window = tuple(lines[i : i + width])
            if window in seen:
                raise ValueError("Repeated source sequence")
            seen.add(window)
    return len(seen)


def manifest(root: Path) -> dict[str, Any]:
    paths = file_inventory(root)
    sources = {}
    files = {}
    edges = {}
    implementations: dict[str, str] = {}
    by_area: dict[str, int] = defaultdict(int)
    for path in paths:
        clean_text(path)
        name = relative(path, root)
        descriptor: dict[str, Any] = {"bytes": path.stat().st_size, "sha256": sha(path)}
        if path.suffix == ".py":
            parsed = parse_source(root, path, implementations)
            sources[name] = parsed
            if path.parent.name == "source_control":
                edges[path.stem] = parsed.dependencies
            descriptor["nonblank"] = parsed.nonblank
            descriptor["substantive"] = parsed.substantive
            by_area[path.parent.name] += parsed.substantive
        files[name] = descriptor
    missing = set(edges) - reachable(edges)
    if missing:
        raise ValueError("Unreferenced study modules")
    resolved = validate_claims(root, sources)
    review_report(root, sources)
    total = sum(by_area.values())
    if total < 4500:
        raise ValueError("Insufficient substantive Python lines")
    return {
        "algorithm": "SHA-256",
        "scope": "All distributed files except this index",
        "files": files,
        "python": {
            "substantive": total,
            "by_area": dict(by_area),
            "definition": "Unique physical lines with Python names, numeric literals or strings",
            "nonblank": sum(src.nonblank for src in sources.values()),
            "unique_eight_line_sequences": distinct_sequences(paths),
            "unreferenced_modules": sorted(missing),
        },
        "resolved_claims": resolved,
    }


def compare(expected: dict[str, Any], actual: dict[str, Any]) -> None:
    if expected == actual:
        return
    before = expected["files"]
    current = actual["files"]
    added = len(set(current) - set(before))
    missing = len(set(before) - set(current))
    changed = sum(before[k] != current[k] for k in before.keys() & current.keys())
    raise ValueError(
        f"Index mismatch with {added} added, {missing} absent and {changed} changed files"
    )


def run() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--create", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    path = root / "integrity_manifest.json"
    content = manifest(root)
    if args.create:
        path.write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    else:
        compare(json.loads(path.read_text(encoding="utf8")), content)
    clean_text(path)
    logging.info(
        "%d files, %d substantive Python lines",
        len(content["files"]),
        content["python"]["substantive"],
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run()
