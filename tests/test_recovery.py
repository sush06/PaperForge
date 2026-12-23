import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

from paperforge.recovery import restore, snapshot, timing


def test_timing():
    row = timing([{"seconds": 3}], 5, 10, 4)
    assert row["eta_s"] == 32
    assert row["examples_per_s"] == 0.8


def test_launcher_ignores_shadow_package(tmp_path, monkeypatch):
    (tmp_path / "paperforge.py").write_text("raise RuntimeError('stale')")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    launcher = Path("scripts/launch.py").resolve()
    run = subprocess.run([sys.executable, str(launcher), "training", "--help"],
                         capture_output=True, text=True, check=True)
    assert "--resume" in run.stdout and "pilot" in run.stdout


def test_resume_matches_uninterrupted(tmp_path):
    torch = pytest.importorskip("torch")
    model = torch.nn.Sequential(torch.nn.Dropout(0.3), torch.nn.Linear(8, 1))
    params = dict(model.named_parameters())
    opt = torch.optim.AdamW(model.parameters())
    scaler = torch.cuda.amp.GradScaler(enabled=False)

    def step():
        opt.zero_grad()
        model(torch.rand(4, 8)).sum().backward()
        opt.step()
        return [p.detach().clone() for p in model.parameters()], random.random()

    step()
    history = [{"step":1, "seconds":2}]
    info = {"experiment":"E1"}
    snapshot(tmp_path, info, history, params, opt, scaler)
    expected, rand = step()
    (tmp_path / "loss.jsonl").write_text("partial")
    (tmp_path / "resume.tmp").write_bytes(b"partial")
    with pytest.raises(ValueError):
        restore(tmp_path, {"experiment":"E2"}, params, opt, scaler)
    assert restore(tmp_path, info, params, opt, scaler) == history
    assert json.loads((tmp_path / "loss.jsonl").read_text()) == history[0]
    actual, resumed_rand = step()
    assert rand == resumed_rand
    assert all(torch.equal(a,b) for a,b in zip(actual,expected))
