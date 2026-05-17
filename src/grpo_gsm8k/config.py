from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ProjectSection:
    output_dir: str = "outputs/grpo-gsm8k-minimal"
    seed: int = 42


@dataclass
class ModelSection:
    name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    load_in_4bit: bool = True
    torch_dtype: str = "float16"
    trust_remote_code: bool = False


@dataclass
class LoraSection:
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )


@dataclass
class DataSection:
    dataset_name: str = "openai/gsm8k"
    dataset_config: str = "main"
    train_split: str = "train"
    eval_split: str = "test"
    train_size: int = 1000
    eval_size: int = 100
    seed: int = 42


@dataclass
class TrainerSection:
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    num_generations: int = 4
    max_prompt_length: int = 256
    max_completion_length: int = 160
    learning_rate: float = 7e-6
    max_steps: int = 100
    logging_steps: int = 5
    save_steps: int = 50
    save_total_limit: int = 2
    warmup_ratio: float = 0.1
    gradient_checkpointing: bool = True
    fp16: bool = True
    bf16: bool = False
    report_to: str | list[str] = "auto"
    logging_first_step: bool = True
    optim: str = "adamw_torch"
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 0
    beta: float = 0.0


@dataclass
class RewardSection:
    mode: str = "reference_xml"
    weights: dict[str, float] = field(
        default_factory=lambda: {
            "correctness_reward": 1.0,
            "numeric_distance_reward": 0.0,
            "xmlcount_reward": 1.0,
            "soft_format_reward": 1.0,
            "strict_format_reward": 1.0,
            "int_reward": 1.0,
            "duplicate_tag_penalty": 1.0,
        }
    )


@dataclass
class MonitoringSection:
    backend: str = "swanlab"
    mode: str = "local"
    project: str = "grpo-gsm8k"
    run_name: str = "qwen2.5-0.5b-grpo-minimal"


@dataclass
class SFTSection:
    output_dir: str = "outputs/sft-xml-warmstart"
    train_size: int = 500
    max_prompt_length: int = 256
    max_completion_length: int = 192
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    learning_rate: float = 1.0e-4
    max_steps: int = 200
    logging_steps: int = 5
    save_steps: int = 50
    save_total_limit: int = 2
    warmup_ratio: float = 0.05
    gradient_checkpointing: bool = True
    fp16: bool = True
    bf16: bool = False
    optim: str = "adamw_torch"


@dataclass
class EvaluationSection:
    generation_max_new_tokens: int = 160
    batch_size: int = 2
    do_sample: bool = False
    temperature: float = 0.0


@dataclass
class ProjectConfig:
    project: ProjectSection = field(default_factory=ProjectSection)
    model: ModelSection = field(default_factory=ModelSection)
    lora: LoraSection = field(default_factory=LoraSection)
    data: DataSection = field(default_factory=DataSection)
    trainer: TrainerSection = field(default_factory=TrainerSection)
    reward: RewardSection = field(default_factory=RewardSection)
    monitoring: MonitoringSection = field(default_factory=MonitoringSection)
    sft: SFTSection = field(default_factory=SFTSection)
    evaluation: EvaluationSection = field(default_factory=EvaluationSection)


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a mapping at the top level: {path}")
    return data


def _build_dataclass(cls, payload: dict[str, Any] | None):
    payload = payload or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Expected mapping for {cls.__name__}, got {type(payload).__name__}")
    return cls(**payload)


def load_config(path: str | Path) -> ProjectConfig:
    config_path = Path(path)
    raw = _load_yaml(config_path)
    return ProjectConfig(
        project=_build_dataclass(ProjectSection, raw.get("project")),
        model=_build_dataclass(ModelSection, raw.get("model")),
        lora=_build_dataclass(LoraSection, raw.get("lora")),
        data=_build_dataclass(DataSection, raw.get("data")),
        trainer=_build_dataclass(TrainerSection, raw.get("trainer")),
        reward=_build_dataclass(RewardSection, raw.get("reward")),
        monitoring=_build_dataclass(MonitoringSection, raw.get("monitoring")),
        sft=_build_dataclass(SFTSection, raw.get("sft")),
        evaluation=_build_dataclass(EvaluationSection, raw.get("evaluation")),
    )


