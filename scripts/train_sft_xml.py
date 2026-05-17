from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from grpo_gsm8k.runtime import finish_monitoring, prepare_local_dirs, resolve_report_to, setup_monitoring

LOCAL_PATHS = prepare_local_dirs(ROOT)

import torch
import yaml
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
    set_seed,
)

from grpo_gsm8k.config import ProjectConfig, load_config
from grpo_gsm8k.data import load_sft_split
from grpo_gsm8k.training_logging import JsonlMetricsCallback


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Warm-start Qwen2.5-0.5B with XML-format SFT on GSM8K.")
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "grpo_gsm8k_minimal.yaml"),
        help="Path to YAML config.",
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


def load_sft_tokenizer(model_name_or_path: str, trust_remote_code: bool) -> AutoTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        trust_remote_code=trust_remote_code,
        cache_dir=str(LOCAL_PATHS["hub"]),
    )
    tokenizer.padding_side = "right"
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


def load_sft_model(config: ProjectConfig):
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
    model = AutoModelForCausalLM.from_pretrained(config.model.name, **model_kwargs)
    model.config.use_cache = False
    attach_lm_head_dtype_hook(model)
    return model
def tokenize_sft_example(example, tokenizer, config: ProjectConfig):
    prompt_ids = tokenizer(
        example["prompt"],
        add_special_tokens=False,
        truncation=True,
        max_length=config.sft.max_prompt_length,
    )["input_ids"]
    completion_ids = tokenizer(
        example["completion"],
        add_special_tokens=False,
        truncation=True,
        max_length=config.sft.max_completion_length,
    )["input_ids"]
    eos_token_id = tokenizer.eos_token_id
    input_ids = prompt_ids + completion_ids + [eos_token_id]
    labels = ([-100] * len(prompt_ids)) + completion_ids + [eos_token_id]
    attention_mask = [1] * len(input_ids)
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
    }


def build_sft_training_args(config: ProjectConfig) -> TrainingArguments:
    output_dir = ROOT / config.sft.output_dir
    sft = config.sft
    return TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=sft.per_device_train_batch_size,
        gradient_accumulation_steps=sft.gradient_accumulation_steps,
        learning_rate=sft.learning_rate,
        max_steps=sft.max_steps,
        logging_steps=sft.logging_steps,
        save_steps=sft.save_steps,
        save_total_limit=sft.save_total_limit,
        warmup_ratio=sft.warmup_ratio,
        gradient_checkpointing=sft.gradient_checkpointing,
        fp16=sft.fp16,
        bf16=sft.bf16,
        optim=sft.optim,
        report_to=resolve_report_to(config.trainer.report_to, config.monitoring.backend),
        logging_first_step=True,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        save_only_model=True,
        run_name=f"{config.monitoring.run_name}-sft",
    )


def build_lora_config(config: ProjectConfig) -> LoraConfig:
    return LoraConfig(
        task_type="CAUSAL_LM",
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
    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    set_seed(config.project.seed)
    ensure_cuda_ready(config)

    tracking_backend = setup_monitoring(config, LOCAL_PATHS)
    try:
        tokenizer = load_sft_tokenizer(config.model.name, config.model.trust_remote_code)
        train_dataset = load_sft_split(config.data, config.data.train_split, config.sft.train_size)
        tokenized_dataset = train_dataset.map(
            lambda row: tokenize_sft_example(row, tokenizer, config),
            remove_columns=train_dataset.column_names,
        )

        model = load_sft_model(config)
        if config.model.load_in_4bit:
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=config.sft.gradient_checkpointing)
        model = get_peft_model(model, build_lora_config(config))

        training_args = build_sft_training_args(config)
        data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, label_pad_token_id=-100, pad_to_multiple_of=8)
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_dataset,
            data_collator=data_collator,
            processing_class=tokenizer,
            callbacks=[JsonlMetricsCallback(training_args.output_dir)],
        )

        if hasattr(model, "print_trainable_parameters"):
            model.print_trainable_parameters()

        train_result = trainer.train()
        output_dir = Path(training_args.output_dir)
        persist_run_config(config_path, output_dir)
        trainer.save_model(output_dir)
        tokenizer.save_pretrained(output_dir)
        metrics_path = output_dir / "train_metrics.yaml"
        with metrics_path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(train_result.metrics, handle, sort_keys=True)

        print(f"SFT warm-start finished. Artifacts saved to: {output_dir}")
        print(f"Use this adapter for GRPO with: python scripts/train_grpo_gsm8k.py --config {config_path} --model-path {output_dir}")
    finally:
        finish_monitoring(tracking_backend)


if __name__ == "__main__":
    main()






