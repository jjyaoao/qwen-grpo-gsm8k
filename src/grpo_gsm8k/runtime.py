from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path

from .config import ProjectConfig


def prepare_local_dirs(project_root: Path) -> dict[str, Path]:
    local_root = project_root / ".local"
    paths = {
        "local_root": local_root,
        "tmp": local_root / "tmp",
        "hf_home": local_root / "huggingface",
        "hub": local_root / "huggingface" / "hub",
        "datasets": local_root / "huggingface" / "datasets",
        "transformers": local_root / "huggingface" / "transformers",
        "torch": local_root / "torch",
        "wandb": local_root / "wandb",
        "wandb_cache": local_root / "wandb" / "cache",
        "wandb_artifacts": local_root / "wandb" / "artifacts",
        "wandb_config": local_root / "wandb" / "config",
        "wandb_data": local_root / "wandb" / "data",
        "swanlab": local_root / "swanlab",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)

    os.environ["TMP"] = str(paths["tmp"])
    os.environ["TEMP"] = str(paths["tmp"])
    os.environ["TMPDIR"] = str(paths["tmp"])
    os.environ["HF_HOME"] = str(paths["hf_home"])
    os.environ["HF_HUB_CACHE"] = str(paths["hub"])
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(paths["hub"])
    os.environ["HF_DATASETS_CACHE"] = str(paths["datasets"])
    os.environ["TORCH_HOME"] = str(paths["torch"])
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    return paths


def resolve_report_to(report_to: str | list[str] | None, backend: str) -> list[str] | str | None:
    backend = backend.lower()
    if backend not in {"none", "disabled"}:
        return backend
    if report_to is None:
        return []
    if isinstance(report_to, str):
        if report_to in {"auto", "none", "disabled"}:
            return []
        return report_to
    return report_to


def setup_monitoring(config: ProjectConfig, paths: dict[str, Path]) -> str:
    monitoring = config.monitoring
    backend = monitoring.backend.lower()
    if backend in {"none", "disabled"}:
        os.environ["WANDB_MODE"] = "disabled"
        return "none"

    if backend == "wandb":
        mode = monitoring.mode.lower()
        os.environ["WANDB_PROJECT"] = monitoring.project
        os.environ["WANDB_NAME"] = monitoring.run_name
        os.environ["WANDB_DIR"] = str(paths["wandb"])
        os.environ["WANDB_CACHE_DIR"] = str(paths["wandb_cache"])
        os.environ["WANDB_ARTIFACT_DIR"] = str(paths["wandb_artifacts"])
        os.environ["WANDB_CONFIG_DIR"] = str(paths["wandb_config"])
        os.environ["WANDB_DATA_DIR"] = str(paths["wandb_data"])
        os.environ["WANDB_MODE"] = "offline" if mode in {"offline", "local"} else "online"
        return "wandb"

    if backend == "swanlab":
        try:
            import swanlab
        except ImportError as exc:
            raise RuntimeError(
                "Monitoring backend 'swanlab' was requested, but SwanLab is not installed. "
                "Run `pip install -r requirements-train.txt` or switch monitoring.backend to 'wandb'."
            ) from exc

        swanlab.init(
            project=monitoring.project,
            experiment_name=monitoring.run_name,
            config=asdict(config),
            logdir=str(paths["swanlab"]),
            mode=monitoring.mode,
        )
        return "swanlab"

    raise ValueError(f"Unsupported monitoring backend: {monitoring.backend}")


def finish_monitoring(backend: str) -> None:
    if backend != "swanlab":
        return
    try:
        import swanlab
    except ImportError:
        return
    finish = getattr(swanlab, "finish", None)
    if callable(finish):
        finish()
