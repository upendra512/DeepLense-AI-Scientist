"""Fork-only characterization of existing output collisions. No production edits."""

import asyncio
import json
import sys
from pathlib import Path
from runpy import run_path

import pytest

from scripts import run_multi_seed as script

_helpers = run_path(str(Path(__file__).with_name("test_run_multi_seed_guard.py")))
_install = _helpers["_install_fake_backends"]
_outputs = ("README.md", "experiment_a_full.json", "experiment_b_full.json")
_markers = ("manifest.json", "seed_summary.json", "experiment_a", "experiment_b")


def _run(monkeypatch, base, tag):
    _install(monkeypatch, script)
    argv = [
        "run_multi_seed.py", "--data-root", "unused", "--test-root", "unused",
        "--artifact-root", str(base), "--seeds", "7", "--skip-b",
    ]
    if tag:
        argv.extend(["--tag", tag])
    monkeypatch.setattr(sys, "argv", argv)
    return asyncio.run(script.main())


@pytest.mark.parametrize("tag", ["", "batch"])
@pytest.mark.parametrize("name", [*_outputs, "all"])
def test_reproduce_replacement(monkeypatch, tmp_path, tag, name):
    base = tmp_path / "campaign"
    root = base / tag
    root.mkdir(parents=True)
    targets = _outputs if name == "all" else [name]
    for filename in targets:
        (root / filename).write_bytes(b'[{"previous": true}]')
    if tag:
        (base / "README.md").write_bytes(b"parent")
    assert _run(monkeypatch, base, tag) == 0
    assert (root / "README.md").read_text(encoding="utf-8") == script.MANIFEST_README
    rows = json.loads((root / "experiment_a_full.json").read_bytes())
    assert rows and all(row["seed"] == 7 for row in rows)
    assert json.loads((root / "experiment_b_full.json").read_bytes()) == []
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
