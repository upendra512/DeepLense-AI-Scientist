"""Fork-only characterization of existing output collisions. No production edits."""

import asyncio
import json
import sys
from itertools import combinations
from pathlib import Path
from runpy import run_path

import pytest

from scripts import run_multi_seed as script

_helpers = run_path(str(Path(__file__).with_name("test_run_multi_seed_guard.py")))
_install = _helpers["_install_fake_backends"]
_outputs = ("README.md", "experiment_a_full.json", "experiment_b_full.json")
_markers = ("manifest.json", "seed_summary.json", "experiment_a", "experiment_b")


_sets = [group for n in range(1, 4) for group in combinations(_outputs, n)]


async def _fake_b(args, classes, train_ref, val_ref, llm, llm_id, art_root):
    return [{
        "run_id": "expB_run0_seed7", "seed": 7, "architecture": "cnn",
        "best_architecture": "cnn", "architecture_changed": False,
        "iterations": 1, "best_iteration": 0, "winner_params_m": 1.0,
        "val_accuracy": 0.8, "val_macro_auc": 0.9, "gap": 0.1,
        "stop_reason": "complete", "search_seconds": 1.0, "tuning_seconds": 1.0,
        "test": {"test_accuracy": 0.8, "test_macro_auc": 0.9},
    }]


def _run(monkeypatch, base, tag, mode="a"):
    _install(monkeypatch, script)
    monkeypatch.setattr(script, "experiment_b", _fake_b)
    argv = [
        "run_multi_seed.py", "--data-root", "unused", "--test-root", "unused",
        "--artifact-root", str(base), "--seeds", "7", "--pipeline-runs", "1",
    ]
    if mode != "both":
        argv.append("--skip-b" if mode == "a" else "--skip-a")
    if tag:
        argv.extend(["--tag", tag])
    monkeypatch.setattr(sys, "argv", argv)
    return asyncio.run(script.main())


@pytest.mark.parametrize("tag", ["", "batch"])
@pytest.mark.parametrize("targets", _sets, ids=lambda group: "+".join(group))
@pytest.mark.parametrize("mode", ["a", "b", "both"])
def test_reproduce_replacement(monkeypatch, tmp_path, tag, targets, mode):
    base = tmp_path / "campaign"
    root = base / tag
    root.mkdir(parents=True)
    for filename in targets:
        (root / filename).write_bytes(b'[{"previous": true}]')
    if tag:
        (base / "README.md").write_bytes(b"parent")
    assert _run(monkeypatch, base, tag, mode) == 0
    manifest = json.loads((root / "manifest.json").read_bytes())
    assert manifest["protocol"]["skip_a"] == (mode == "b")
    assert manifest["protocol"]["skip_b"] == (mode == "a")
    assert (root / "README.md").read_text(encoding="utf-8") == script.MANIFEST_README
    for experiment in ("a", "b"):
        rows = json.loads((root / f"experiment_{experiment}_full.json").read_bytes())
        if mode in (experiment, "both"):
            assert rows and all(row["seed"] == 7 for row in rows)
        else:
            assert rows == []
    for filename in targets:
        assert (root / filename).read_bytes() != b'[{"previous": true}]'
    if tag:
        assert (base / "README.md").read_bytes() == b"parent"


@pytest.mark.parametrize("tag", ["", "batch"])
@pytest.mark.parametrize("marker", _markers)
def test_guard_preserves_all_outputs(monkeypatch, tmp_path, tag, marker):
    base = tmp_path / "campaign"
    root = base / tag
    root.mkdir(parents=True)
    for filename in _outputs:
        (root / filename).write_bytes(b"original")
    if marker.endswith(".json"):
        (root / marker).write_bytes(b"{}")
    else:
        (root / marker).mkdir()
    before = set(root.iterdir())
    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, base, tag)
    assert exc.value.code == 2
    assert set(root.iterdir()) == before
    for filename in _outputs:
        assert (root / filename).read_bytes() == b"original"


@pytest.mark.parametrize("tag", ["", "batch"])
@pytest.mark.parametrize("state", ["missing", "empty", "unrelated"])
def test_controls(monkeypatch, tmp_path, tag, state):
    base = tmp_path / "campaign"
    root = base / tag
    if state != "missing":
        root.mkdir(parents=True)
    if state == "unrelated":
        (root / "notes.txt").write_bytes(b"keep me")
    assert _run(monkeypatch, base, tag) == 0
    assert (root / "manifest.json").is_file()
    if state == "unrelated":
        assert (root / "notes.txt").read_bytes() == b"keep me"
