"""Fork-only observations of multi-seed range handling on upstream main."""

import asyncio
import sys

import numpy as np
import pytest
import torch

from scripts import run_multi_seed as script


@pytest.mark.parametrize("seed", [0, 2**32, 2**64 - 1])
def test_torch_seed_upper_boundary_control(seed):
    # Restore RNG state so the probe does not affect any other test.
    with torch.random.fork_rng(devices=[]):
        generator = torch.Generator(device="cpu").manual_seed(seed)
        assert generator.initial_seed() == seed


@pytest.mark.parametrize("seed", [2**64, 2**65])
def test_out_of_range_seed_leaves_partial_campaign(monkeypatch, tmp_path, capsys, seed):
    classes = ("no_sub", "cdm", "axion")
    for split in ("train", "val", "test"):
        folder = tmp_path / split
        folder.mkdir()
        for name in classes:
            np.save(folder / f"{name}_0.npy", np.zeros((32, 32), dtype=np.float32))

    # No model requests. Real main, experiment A, dataset loading, training
    # backend and seed initialization are used.
    monkeypatch.setattr(script, "build_llm", lambda: None)
    monkeypatch.setattr(script, "_llm_model_id", lambda: "offline")
    monkeypatch.setattr(script, "ExperimentPlanner", lambda **kwargs: None)
    monkeypatch.setattr(script, "ReActPlannerStrategy", lambda planner: None)
    monkeypatch.setattr(script, "_device", lambda torch: torch.device("cpu"))
    root = tmp_path / "artifacts"
    args = [
        "run_multi_seed.py", "--data-root", str(tmp_path),
        "--test-root", str(tmp_path / "test"), "--artifact-root", str(root),
        "--skip-b", "--tune-epochs", "1", "--tune-iterations", "1",
    ]
    monkeypatch.setattr(sys, "argv", args + ["--seeds", str(seed)])
    with pytest.raises(ValueError, match="Overflow when unpacking long long"):
        asyncio.run(script.main())
    run_dirs = list((root / "experiment_a").iterdir())
    assert len(run_dirs) == 1
    assert (run_dirs[0] / "config.json").is_file()
    assert (run_dirs[0] / "train_log.txt").is_file()
    assert not (root / "manifest.json").exists()
    assert not list(root.rglob("*.pt"))
    assert script.GUARD.evaluations == 0
    saved = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}

    # A corrected invocation cannot use the same directory.
    monkeypatch.setattr(sys, "argv", args + ["--seeds", "0"])
    with pytest.raises(SystemExit) as exc:
        asyncio.run(script.main())
    assert exc.value.code == 2
    assert "Refusing to overwrite" in capsys.readouterr().err
    assert saved == {
        p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()
    }


def test_malformed_seed_token_raises_raw_value_error(monkeypatch, tmp_path):
    root = tmp_path / "artifacts"
    monkeypatch.setattr(sys, "argv", [
        "run_multi_seed.py", "--data-root", str(tmp_path),
        "--test-root", str(tmp_path / "test"), "--artifact-root", str(root),
        "--seeds", "0,not-an-integer",
    ])
    with pytest.raises(ValueError, match="invalid literal"):
        asyncio.run(script.main())
    assert not root.exists()
