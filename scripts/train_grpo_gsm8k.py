from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from grpo_gsm8k.runtime import finish_monitoring, prepare_local_dirs, resolve_report_to, setup_monitoring

LOCAL_PATHS = prepare_local_dirs(ROOT)

import torch
import yaml
from peft import AutoPeftModelForCausalLM, LoraConfig, TaskType
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

from grpo_gsm8k.config import ProjectConfig, load_config
from grpo_gsm8k.data import load_train_eval_datasets
from grpo_gsm8k.rewards import default_reward_functions
from grpo_gsm8k.training_logging import JsonlMetricsCallback


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Qwen2.5-0.5B with GRPO on GSM8K.")
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "grpo_gsm8k_minimal.yaml"),
        help="Path to YAML config.",
    )
    parser.add_argument(
        "--model-path",
        default=None,
        help="Optional model or adapter path to warm-start GRPO from.",
    )
    return parser.parse_args()


def ensure_cuda_ready(config: ProjectConfig) -> None:
    if config.model.load_in_4bit and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available in this Python environment. "
            "Create the dedicated GPU environment first, then retry."
        )


def resolve_torch_dtype(dtype_name: str) -> torch.dtype:
    try:
        return getattr(torch, dtype_name)
    except AttributeError as exc:
        raise ValueError(f"Unsupported torch dtype: {dtype_name}") from exc


def maybe_build_quantization_config(config: ProjectConfig) -> BitsAndBytesConfig | None:
    if not config.model.load_in_4bit:
        return None
    compute_dtype = resolve_torch_dtype(config.model.torch_dtype)
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )


def is_adapter_path(model_name_or_path: str | Path) -> bool:
    return (Path(model_name_or_path) / "adapter_config.json").exists()


def load_tokenizer(model_name_or_path: str, trust_remote_code: bool) -> AutoTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        trust_remote_code=trust_remote_code,
        cache_dir=str(LOCAL_PATHS["hub"]),
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer

def attach_lm_head_dtype_hook(model) -> None:
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None or getattr(lm_head, "_codex_dtype_hook_installed", False):
        return

    def _cast_inputs(module, inputs):
        if not inputs or not hasattr(module, "weight"):
            return None
        hidden_states = inputs[0]
        target_dtype = module.weight.dtype
        if hidden_states.dtype != target_dtype:
            return (hidden_states.to(target_dtype),) + tuple(inputs[1:])
        return None

    lm_head.register_forward_pre_hook(_cast_inputs)
    lm_head._codex_dtype_hook_installed = True


def load_training_model(model_name_or_path: str, config: ProjectConfig):
    quantization_config = maybe_build_quantization_config(config)
    dtype = resolve_torch_dtype(config.model.torch_dtype)
    model_kwargs = {
        "trust_remote_code": config.model.trust_remote_code,
        "low_cpu_mem_usage": True,
        "cache_dir": str(LOCAL_PATHS["hub"]),
    }
    if quantization_config is not None:
        model_kwargs["quantization_config"] = quantization_config
        model_kwargs["torch_dtype"] = dtype
        if torch.cuda.is_available():
            model_kwargs["device_map"] = {"": 0}
    elif torch.cuda.is_available():
        model_kwargs["torch_dtype"] = dtype

    if is_adapter_path(model_name_or_path):
        model = AutoPeftModelForCausalLM.from_pretrained(model_name_or_path, is_trainable=True, **model_kwargs)
        model.config.use_cache = False
        attach_lm_head_dtype_hook(model)
        return model, True

    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **model_kwargs)
    model.config.use_cache = False
    attach_lm_head_dtype_hook(model)
    return model, False
def build_trainer_args(config: ProjectConfig) -> Any:
    from trl import GRPOConfig

    output_dir = ROOT / config.project.output_dir
    reward_functions = default_reward_functions()
    reward_weights = [config.reward.weights.get(func.__name__, 0.0) for func in reward_functions]
    trainer = config.trainer
    return GRPOConfig(
        output_dir=str(output_dir),
        learning_rate=trainer.learning_rate,
        per_device_train_batch_size=trainer.per_device_train_batch_size,
        gradient_accumulation_steps=trainer.gradient_accumulation_steps,
        max_steps=trainer.max_steps,
        logging_steps=trainer.logging_steps,
        save_steps=trainer.save_steps,
        save_total_limit=trainer.save_total_limit,
        warmup_ratio=trainer.warmup_ratio,
        gradient_checkpointing=trainer.gradient_checkpointing,
        fp16=trainer.fp16,
        bf16=trainer.bf16,
        report_to=resolve_report_to(trainer.report_to, config.monitoring.backend),
        run_name=config.monitoring.run_name,
        logging_first_step=trainer.logging_first_step,
        optim=trainer.optim,
        max_prompt_length=trainer.max_prompt_length,
        max_completion_length=trainer.max_completion_length,
        num_generations=trainer.num_generations,
        temperature=trainer.temperature,
        top_p=trainer.top_p,
        top_k=None if trainer.top_k <= 0 else trainer.top_k,
        remove_unused_columns=False,
        reward_weights=reward_weights,
        beta=trainer.beta,
        seed=config.project.seed,
        logging_dir=str(output_dir / "logs"),
        save_only_model=True,
        eval_strategy="no",
        dataloader_num_workers=0,
        log_completions=True,
        num_completions_to_print=2,
    )


def build_lora_config(config: ProjectConfig) -> LoraConfig:
    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=config.lora.r,
        lora_alpha=config.lora.alpha,
        lora_dropout=config.lora.dropout,
        target_modules=config.lora.target_modules,
    )


def persist_run_config(config_path: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, output_dir / "used_config.yaml")


def main() -> None:
    args = parse_args()
    from trl import GRPOTrainer

    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    model_name_or_path = str(Path(args.model_path).resolve()) if args.model_path else config.model.name
    set_seed(config.project.seed)
    ensure_cuda_ready(config)
    tracking_backend = setup_monitoring(config, LOCAL_PATHS)

    try:
        train_dataset, eval_dataset = load_train_eval_datasets(config.data)
        tokenizer = load_tokenizer(model_name_or_path, config.model.trust_remote_code)
        model, warmstarted_from_adapter = load_training_model(model_name_or_path, config)
        trainer_args = build_trainer_args(config)
        reward_functions = default_reward_functions()
        lora_config = None if warmstarted_from_adapter else build_lora_config(config)

        trainer = GRPOTrainer(
            model=model,
            reward_funcs=reward_functions,
            args=trainer_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=tokenizer,
            peft_config=lora_config,
            callbacks=[JsonlMetricsCallback(trainer_args.output_dir)],
        )

        if hasattr(trainer.model, "print_trainable_parameters"):
            trainer.model.print_trainable_parameters()

        train_result = trainer.train()
        output_dir = Path(trainer_args.output_dir)
        persist_run_config(config_path, output_dir)
        trainer.save_model(output_dir)
        tokenizer.save_pretrained(output_dir)
        metrics_path = output_dir / "train_metrics.yaml"
        with metrics_path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(train_result.metrics, handle, sort_keys=True)

        print(f"Training finished. Artifacts saved to: {output_dir}")
        print(f"Workspace-local caches and logs live under: {LOCAL_PATHS['local_root']}")
        print(f"Structured training log: {output_dir / 'training_log.jsonl'}")
        print(f"Latest metrics snapshot: {output_dir / 'latest_metrics.yaml'}")
    finally:
        finish_monitoring(tracking_backend)


if __name__ == "__main__":
    main()








