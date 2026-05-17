from __future__ import annotations

import re

from datasets import Dataset, load_dataset

from .config import DataSection
from .prompts import build_prompt


ANSWER_PATTERN = re.compile(r"####\s*(.+)")


def extract_gsm8k_answer(solution_text: str) -> str:
    match = ANSWER_PATTERN.search(solution_text)
    if not match:
        raise ValueError(f"Could not find GSM8K answer marker in: {solution_text!r}")
    return match.group(1).strip()


def extract_gsm8k_reasoning(solution_text: str) -> str:
    if "####" not in solution_text:
        raise ValueError(f"Could not split GSM8K solution into reasoning and answer: {solution_text!r}")
    reasoning = solution_text.split("####", 1)[0].strip()
    reasoning = reasoning.replace("<<", "(").replace(">>", ")")
    return reasoning


def build_xml_completion(reasoning: str, answer: str) -> str:
    return (
        "<reasoning>\n"
        f"{reasoning.strip()}\n"
        "</reasoning>\n"
        "<answer>\n"
        f"{answer.strip()}\n"
        "</answer>"
    )


def build_training_record(example: dict) -> dict:
    question = example["question"].strip()
    solution = example["answer"]
    ground_truth = extract_gsm8k_answer(solution)
    return {
        "prompt": build_prompt(question),
        "question": question,
        "ground_truth": ground_truth,
        "solution": solution,
    }


def build_sft_record(example: dict) -> dict:
    question = example["question"].strip()
    solution = example["answer"]
    answer = extract_gsm8k_answer(solution)
    reasoning = extract_gsm8k_reasoning(solution)
    return {
        "prompt": build_prompt(question),
        "completion": build_xml_completion(reasoning, answer),
        "question": question,
        "ground_truth": answer,
        "reasoning": reasoning,
    }


def load_prepared_split(data_config: DataSection, split: str, size: int | None = None) -> Dataset:
    dataset = load_dataset(data_config.dataset_name, data_config.dataset_config, split=split)
    if size is not None:
        size = min(size, len(dataset))
        dataset = dataset.shuffle(seed=data_config.seed).select(range(size))
    return dataset.map(build_training_record, remove_columns=dataset.column_names)


def load_sft_split(data_config: DataSection, split: str, size: int | None = None) -> Dataset:
    dataset = load_dataset(data_config.dataset_name, data_config.dataset_config, split=split)
    if size is not None:
        size = min(size, len(dataset))
        dataset = dataset.shuffle(seed=data_config.seed).select(range(size))
    return dataset.map(build_sft_record, remove_columns=dataset.column_names)


def load_train_eval_datasets(data_config: DataSection) -> tuple[Dataset, Dataset]:
    train_dataset = load_prepared_split(data_config, data_config.train_split, data_config.train_size)
    eval_dataset = load_prepared_split(data_config, data_config.eval_split, data_config.eval_size)
    return train_dataset, eval_dataset
