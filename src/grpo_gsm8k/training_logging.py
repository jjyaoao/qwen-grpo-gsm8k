from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from transformers import TrainerCallback


def _sanitize_for_json(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _sanitize_for_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_for_json(item) for item in value]
    return str(value)


class JsonlMetricsCallback(TrainerCallback):
    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.output_dir / "training_log.jsonl"
        self.latest_metrics_path = self.output_dir / "latest_metrics.yaml"

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return control

        payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "global_step": state.global_step,
            "epoch": state.epoch,
            "logs": _sanitize_for_json(logs),
        }

        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")

        with self.latest_metrics_path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(payload, handle, allow_unicode=True, sort_keys=False)

        return control
