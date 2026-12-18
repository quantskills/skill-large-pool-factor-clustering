from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_large_pool.py"


def prepare(tmp_path: Path) -> tuple[Path, Path]:
    curves = tmp_path / "curves.csv"
    manifest = tmp_path / "manifest.json"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "examples/generate_smoke_curves.py"),
            "--output-file",
            str(curves),
            "--manifest-file",
            str(manifest),
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    return curves, manifest


def run_cli(tmp_path: Path, output_name: str) -> Path:
    curves, manifest = prepare(tmp_path)
    output = tmp_path / output_name
    command = [
        sys.executable,
        str(SCRIPT),
        "--curves",
        str(curves),
        "--manifest",
        str(manifest),
        "--output-dir",
        str(output),
        "--train-start",
        "2022-12-20",
        "--train-end",
        "2023-01-12",
        "--n-clusters",
        "3",
        "--method",
        "average_linkage",
        "--memory-budget-mib",
        "256",
        "--random-state",
        "7",
    ]
    result = subprocess.run(command, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    return output


def test_smoke_is_deterministic_and_emits_ranked_envelope(tmp_path: Path) -> None:
    first = run_cli(tmp_path / "first", "out")
    second = run_cli(tmp_path / "second", "out")
    first_output = first / "average_linkage" / "k_3"
    second_output = second / "average_linkage" / "k_3"
    envelope_a = json.loads((first_output / "ranked_factor_set.json").read_text(encoding="utf-8"))
    envelope_b = json.loads((second_output / "ranked_factor_set.json").read_text(encoding="utf-8"))
    assert envelope_a["$contract"]["profile"] == "ranked-factor-set"
    stable_a = [
        {key: value for key, value in record.items() if key != "lineage"}
        for record in envelope_a["payload"]["records"]
    ]
    stable_b = [
        {key: value for key, value in record.items() if key != "lineage"}
        for record in envelope_b["payload"]["records"]
    ]
    assert stable_a == stable_b
    assignments_a = pd.read_csv(first_output / "cluster_assignments.csv")
    assignments_b = pd.read_csv(second_output / "cluster_assignments.csv")
    pd.testing.assert_frame_equal(assignments_a, assignments_b)
    assert assignments_a["representative"].sum() == 3
    preflight_a = json.loads((first / "resource_preflight.json").read_text(encoding="utf-8"))
    preflight_b = json.loads((second / "resource_preflight.json").read_text(encoding="utf-8"))
    assert preflight_a == preflight_b
    assert preflight_a[0]["method"] == "average_linkage"
    assert preflight_a[0]["within_budget"] is True
    metadata = json.loads((first_output / "method_metadata.json").read_text(encoding="utf-8"))
    resources = metadata["curve_audit"]["resources"]
    assert resources["declared_budget_bytes"] == 256 * 1024 ** 2
    assert resources["within_budget"] is True
    assert len(resources["resource_preflight_sha256"]) == 64


def test_resource_budget_failure_is_audited_before_fit(tmp_path: Path) -> None:
    curves, manifest = prepare(tmp_path)
    output = tmp_path / "out"
    result = subprocess.run([
        sys.executable,
        str(SCRIPT),
        "--curves",
        str(curves),
        "--manifest",
        str(manifest),
        "--output-dir",
        str(output),
        "--train-start",
        "2022-12-20",
        "--train-end",
        "2023-01-12",
        "--n-clusters",
        "3",
        "--method",
        "spectral",
        "--memory-budget-mib",
        "0.000001",
    ], text=True, capture_output=True)
    assert result.returncode == 2
    assert "exceed declared memory budget" in result.stderr
    preflight = json.loads((output / "resource_preflight.json").read_text(encoding="utf-8"))
    assert preflight[0]["method"] == "spectral"
    assert preflight[0]["within_budget"] is False
    assert not (output / "spectral").exists()


def test_method_and_budget_must_be_explicit(tmp_path: Path) -> None:
    curves, manifest = prepare(tmp_path)
    common = [
        sys.executable,
        str(SCRIPT),
        "--curves",
        str(curves),
        "--manifest",
        str(manifest),
        "--output-dir",
        str(tmp_path / "out"),
        "--train-start",
        "2022-12-20",
        "--train-end",
        "2023-01-12",
        "--n-clusters",
        "3",
    ]
    no_method = subprocess.run(common + ["--memory-budget-mib", "256"], text=True, capture_output=True)
    assert no_method.returncode == 2
    assert "--method" in no_method.stderr
    no_budget = subprocess.run(common + ["--method", "ward"], text=True, capture_output=True)
    assert no_budget.returncode == 2
    assert "--memory-budget-mib" in no_budget.stderr
