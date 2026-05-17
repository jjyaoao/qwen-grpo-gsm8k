from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Callable


STRICT_XML_PATTERN = re.compile(
    r"^\s*<reasoning>\n.+?\n</reasoning>\n<answer>\n.+?\n</answer>\s*$",
    re.DOTALL,
)
SOFT_XML_PATTERN = re.compile(
    r"<reasoning>.*?</reasoning>\s*<answer>.*?</answer>",
    re.DOTALL | re.IGNORECASE,
)
ANSWER_BLOCK_PATTERN = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)
NUMBER_PATTERN = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
PURE_NUMBER_PATTERN = re.compile(r"^-?\d+(?:\.\d+)?$")


def normalize_text(text: str) -> str:
    text = text.strip().replace("\r\n", "\n")
    text = re.sub(r"\s+", " ", text)
    return text


def canonicalize_number(text: str) -> str:
    cleaned = text.replace(",", "").replace("$", "").strip()
    if not cleaned:
        return cleaned
    try:
        normalized = format(Decimal(cleaned), "f")
    except InvalidOperation:
        return cleaned.lower()
    if "." in normalized:
        normalized = normalized.rstrip("0").rstrip(".")
    return normalized


def extract_answer_text(text: str) -> str:
    answer_match = ANSWER_BLOCK_PATTERN.search(text)
    if answer_match:
        return answer_match.group(1).strip()
    return normalize_text(text)


def extract_answer_candidate(text: str) -> str:
    candidate = extract_answer_text(text)
    if not candidate:
        return ""
    numbers = NUMBER_PATTERN.findall(candidate)
    if numbers:
        return canonicalize_number(numbers[-1])
    return candidate.lower()


def get_xml_tag_counts(text: str) -> dict[str, int]:
    return {
        "reasoning_open": len(re.findall(r"<reasoning>", text, flags=re.IGNORECASE)),
        "reasoning_close": len(re.findall(r"</reasoning>", text, flags=re.IGNORECASE)),
        "answer_open": len(re.findall(r"<answer>", text, flags=re.IGNORECASE)),
        "answer_close": len(re.findall(r"</answer>", text, flags=re.IGNORECASE)),
    }


def has_duplicate_or_broken_tags(text: str) -> bool:
    counts = get_xml_tag_counts(text)
    any_tag_present = any(counts.values())
    if not any_tag_present:
        return False
    if any(value > 1 for value in counts.values()):
        return True
    if counts["reasoning_open"] != counts["reasoning_close"]:
        return True
    if counts["answer_open"] != counts["answer_close"]:
        return True
    if counts["reasoning_open"] == 1 and counts["answer_open"] == 1:
        reasoning_pos = text.lower().find("<reasoning>")
        answer_pos = text.lower().find("<answer>")
        if answer_pos < reasoning_pos:
            return True
    return False


def correctness_reward(*, completions: list[str], ground_truth: list[str], **_: object) -> list[float]:
    scores = []
    for completion, gold in zip(completions, ground_truth):
        predicted = extract_answer_candidate(completion)
        target = extract_answer_candidate(gold)
        scores.append(2.0 if predicted == target and predicted else 0.0)
    return scores


def numeric_distance_reward(*, completions: list[str], ground_truth: list[str], **_: object) -> list[float]:
    scores = []
    for completion, gold in zip(completions, ground_truth):
        predicted = extract_answer_candidate(completion)
        target = extract_answer_candidate(gold)
        if not predicted or not target:
            scores.append(0.0)
            continue
        try:
            predicted_value = Decimal(predicted)
            target_value = Decimal(target)
        except InvalidOperation:
            scores.append(0.0)
            continue
        if predicted_value == target_value:
            scores.append(1.0)
            continue
        absolute_error = abs(predicted_value - target_value)
        scale = max(abs(target_value), Decimal("1"))
        relative_error = absolute_error / scale
        if relative_error <= Decimal("0.01"):
            scores.append(0.75)
        elif relative_error <= Decimal("0.05"):
            scores.append(0.5)
        elif relative_error <= Decimal("0.10"):
            scores.append(0.25)
        else:
            scores.append(0.0)
    return scores


def xmlcount_reward(*, completions: list[str], **_: object) -> list[float]:
    scores = []
    for completion in completions:
        lower = completion.lower()
        score = 0.0
        for tag in ("<reasoning>", "</reasoning>", "<answer>", "</answer>"):
            if tag in lower:
                score += 0.125
        scores.append(min(score, 0.5))
    return scores


def soft_format_reward(*, completions: list[str], **_: object) -> list[float]:
    return [0.5 if SOFT_XML_PATTERN.search(completion) else 0.0 for completion in completions]


def strict_format_reward(*, completions: list[str], **_: object) -> list[float]:
    return [0.5 if STRICT_XML_PATTERN.match(completion) else 0.0 for completion in completions]


def int_reward(*, completions: list[str], **_: object) -> list[float]:
    scores = []
    for completion in completions:
        answer_text = extract_answer_text(completion)
        answer_text = answer_text.replace(",", "").replace("$", "").strip()
        scores.append(0.5 if PURE_NUMBER_PATTERN.fullmatch(answer_text) else 0.0)
    return scores


def duplicate_tag_penalty(*, completions: list[str], **_: object) -> list[float]:
    return [-0.25 if has_duplicate_or_broken_tags(completion) else 0.0 for completion in completions]


def default_reward_functions() -> list[Callable]:
    return [
        correctness_reward,
        numeric_distance_reward,
        xmlcount_reward,
        soft_format_reward,
        strict_format_reward,
        int_reward,
        duplicate_tag_penalty,
    ]


def score_completion(completion: str, ground_truth: str) -> dict[str, object]:
    predicted = extract_answer_candidate(completion)
    target = extract_answer_candidate(ground_truth)
    return {
        "predicted_answer": predicted,
        "target_answer": target,
        "xml_ok": bool(STRICT_XML_PATTERN.match(completion)),
        "duplicate_or_broken_tags": has_duplicate_or_broken_tags(completion),
        "exact_match": bool(predicted and predicted == target),
    }
