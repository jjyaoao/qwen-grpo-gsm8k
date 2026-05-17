from __future__ import annotations

import json
from pathlib import Path

import torch
from peft import AutoPeftModelForCausalLM
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from .config import ProjectConfig
from .rewards import score_completion
from .runtime import prepare_local_dirs


ROOT = Path(__file__).resolve().parents[2]
LOCAL_PATHS = prepare_local_dirs(ROOT)


def resolve_torch_dtype(dtype_name: str) -> torch.dtype:
    try:
        return getattr(torch, dtype_name)
    except AttributeError as exc:
        raise ValueError(f"Unsupported torch dtype: {dtype_name}") from exc


def maybe_quantization_config(config: ProjectConfig) -> BitsAndBytesConfig | None:
    if not config.model.load_in_4bit or not torch.cuda.is_available():
        return None
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=resolve_torch_dtype(config.model.torch_dtype),
    )


def is_adapter_path(model_name_or_path: str | Path) -> bool:
    return (Path(model_name_or_path) / "adapter_config.json").exists()


def load_tokenizer_for_eval(model_name_or_path: str, config: ProjectConfig) -> AutoTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        trust_remote_code=config.model.trust_remote_code,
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


def load_generation_model(model_name_or_path: str, config: ProjectConfig):
    model_kwargs = {
        "trust_remote_code": config.model.trust_remote_code,
        "low_cpu_mem_usage": True,
        "cache_dir": str(LOCAL_PATHS["hub"]),
    }
    quantization_config = maybe_quantization_config(config)
    dtype = resolve_torch_dtype(config.model.torch_dtype)
    if quantization_config is not None:
        model_kwargs["quantization_config"] = quantization_config
        model_kwargs["torch_dtype"] = dtype
        model_kwargs["device_map"] = {"": 0}
    elif torch.cuda.is_available():
        model_kwargs["torch_dtype"] = dtype
        model_kwargs["device_map"] = {"": 0}

    if is_adapter_path(model_name_or_path):
        model = AutoPeftModelForCausalLM.from_pretrained(model_name_or_path, **model_kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **model_kwargs)
    attach_lm_head_dtype_hook(model)
    model.eval()
    return model
def batched(iterable: list[dict], batch_size: int) -> list[list[dict]]:
    return [iterable[index : index + batch_size] for index in range(0, len(iterable), batch_size)]


def generate_records(
    model,
    tokenizer,
    records: list[dict],
    config: ProjectConfig,
    progress_desc: str | None = None,
) -> list[str]:
    device = next(model.parameters()).device
    completions: list[str] = []
    generation_kwargs = {
        "max_new_tokens": config.evaluation.generation_max_new_tokens,
        "do_sample": config.evaluation.do_sample,
        "temperature": config.evaluation.temperature if config.evaluation.do_sample else None,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    generation_kwargs = {key: value for key, value in generation_kwargs.items() if value is not None}
    batches = batched(records, config.evaluation.batch_size)

    with torch.inference_mode():
        iterator = tqdm(
            batches,
            desc=progress_desc or "Generating",
            leave=False,
            unit="batch",
        )
        for batch in iterator:
            prompts = [item["prompt"] for item in batch]
            encoded = tokenizer(prompts, padding=True, return_tensors="pt")
            encoded = {key: value.to(device) for key, value in encoded.items()}
            generated = model.generate(**encoded, **generation_kwargs)
            prompt_length = encoded["input_ids"].shape[1]
            new_tokens = generated[:, prompt_length:]
            completions.extend(tokenizer.batch_decode(new_tokens, skip_special_tokens=True))
    return completions


def summarize_rows(rows: list[dict], prefix: str) -> dict[str, float]:
    total = max(len(rows), 1)
    xml_ok = sum(1 for row in rows if row[f"{prefix}_xml_ok"])
    exact = sum(1 for row in rows if row[f"{prefix}_exact_match"])
    broken = sum(1 for row in rows if row[f"{prefix}_duplicate_or_broken_tags"])
    return {
        "xml_ok_rate": xml_ok / total,
        "exact_match_rate": exact / total,
        "broken_tag_rate": broken / total,
    }


def evaluate_completions(records: list[dict], completions: list[str], prefix: str) -> tuple[list[dict], dict[str, float]]:
    rows = []
    for record, completion in zip(records, completions):
        metrics = score_completion(completion, record["ground_truth"])
        rows.append(
            {
                "question": record["question"],
                "ground_truth": record["ground_truth"],
                f"{prefix}_completion": completion,
                f"{prefix}_predicted_answer": metrics["predicted_answer"],
                f"{prefix}_xml_ok": metrics["xml_ok"],
                f"{prefix}_exact_match": metrics["exact_match"],
                f"{prefix}_duplicate_or_broken_tags": metrics["duplicate_or_broken_tags"],
            }
        )
    summary = summarize_rows(rows, prefix)
    return rows, summary


def merge_row_dicts(*row_sets: list[dict]) -> list[dict]:
    merged = []
    for row_group in zip(*row_sets):
        current = {}
        for row in row_group:
            current.update(row)
        merged.append(current)
    return merged


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def release_model(model) -> None:
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()







