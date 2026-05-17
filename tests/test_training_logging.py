from pathlib import Path
from types import SimpleNamespace

import yaml

from grpo_gsm8k.training_logging import JsonlMetricsCallback, _sanitize_for_json


class DummyControl:
    pass


def test_sanitize_for_json_handles_paths_and_nested_values():
    payload = {"path": Path("demo"), "items": [1, Path("x")], "flag": True}
    sanitized = _sanitize_for_json(payload)
    assert sanitized == {"path": "demo", "items": [1, "x"], "flag": True}


def test_jsonl_metrics_callback_writes_log_and_snapshot(tmp_path):
    callback = JsonlMetricsCallback(tmp_path)
    state = SimpleNamespace(global_step=7, epoch=0.5)
    callback.on_log(None, state, DummyControl(), logs={"loss": 0.1, "reward": 1.5})

    log_path = tmp_path / "training_log.jsonl"
    latest_path = tmp_path / "latest_metrics.yaml"
    assert log_path.exists()
    assert latest_path.exists()

    log_line = log_path.read_text(encoding="utf-8").strip()
    assert '"global_step": 7' in log_line
    snapshot = yaml.safe_load(latest_path.read_text(encoding="utf-8"))
    assert snapshot["global_step"] == 7
    assert snapshot["logs"]["reward"] == 1.5
