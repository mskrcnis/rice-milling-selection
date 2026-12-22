"""Small standard-library I/O and fail-closed checks shared by the CLI."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform

CONTRACTS = Path(__file__).with_name("contracts")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if hasattr(value, "tolist"):
        return clean(value.tolist())
    return value


def digest(value) -> str:
    payload = json.dumps(clean(value), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(value), indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(temporary, path)


def require(condition, message: str) -> None:
    if not condition:
        raise ValueError(message)


def checked_files(directory: Path, records: dict) -> list[dict]:
    result = []
    for name, record in records.items():
        path = directory / name
        exists = path.is_file()
        actual = sha256(path) if exists else None
        result.append({"file": name, "present": exists, "sha256": actual,
                       "expected_sha256": record["sha256"],
                       "passed": actual == record["sha256"]})
    return result


def environment_check(name: str) -> dict:
    expected = read_json(CONTRACTS / "environments.json")[name]
    packages = []
    for package, version in expected["packages"].items():
        try:
            actual = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            actual = None
        packages.append({"package": package, "expected": version, "actual": actual,
                         "passed": actual == version})
    python_ok = platform.python_version() == expected["python"]
    return {"environment": name, "python": platform.python_version(),
            "expected_python": expected["python"], "python_passed": python_ok,
            "packages": packages, "passed": python_ok and all(x["passed"] for x in packages)}


def verify_prepared(directory: Path) -> dict:
    manifest = read_json(directory / "prepared_manifest.json")
    checks = checked_files(directory, manifest["files"])
    require(all(x["passed"] for x in checks), "Prepared input changed: " + str(checks))
    require(manifest["article_contract_passed"] is True, "Preparation did not pass the article identity contract")
    require(manifest["contract_sha256"] == sha256(CONTRACTS / "article_inputs.json"),
            "Prepared inputs use another article contract")
    return manifest


def preflight(raw: Path | None, prepared: Path | None, environment: str) -> dict:
    """File hashing and distribution metadata only: no third-party imports."""
    result = {"mode": "fit_free_preflight", "models_instantiated": 0, "fits": 0,
              "PCA_operations": 0, "prediction_calls": 0, "network_calls": 0,
              "environment": environment_check(environment)}
    if raw is not None:
        result["raw_sources"] = checked_files(raw, read_json(CONTRACTS / "sources.json")["files"])
    if prepared is not None:
        manifest_path = prepared / "prepared_manifest.json"
        if manifest_path.exists():
            manifest = read_json(manifest_path)
            result["prepared_files"] = checked_files(prepared, manifest["files"])
            result["prepared_contract_passed"] = manifest.get("article_contract_passed") is True
            result["prepared_contract_current"] = manifest.get("contract_sha256") == sha256(CONTRACTS / "article_inputs.json")
        else:
            result["prepared_files"] = [{"file": "prepared_manifest.json", "passed": False}]
    checks = result.get("raw_sources", []) + result.get("prepared_files", [])
    result["passed"] = (result["environment"]["passed"] and all(x["passed"] for x in checks)
                        and result.get("prepared_contract_passed", True)
                        and result.get("prepared_contract_current", True))
    result["scope"] = "Input/version checks are not evidence of a successful refit."
    return result
