# Task and Data Guide

This document explains what flows into the model, what comes out, and how the reward functions judge the result.

## Task

The model receives a GSM8K math word problem and should return only this structure:

```xml
<reasoning>
step-by-step reasoning
</reasoning>
<answer>
final answer only
</answer>
```

The task is therefore not only "solve the problem". It is "solve the problem while obeying a structured output contract".

## Raw GSM8K Shape

The project uses `openai/gsm8k` with the `main` config. Each raw example provides:

- `question`: the math word problem
- `answer`: reference reasoning plus a final answer marker like `#### 72`

The helper `extract_gsm8k_answer()` reads the text after `####` as the ground-truth final answer.

## GRPO Record Shape

For GRPO, `load_prepared_split()` converts each raw example into:

```json
{
  "prompt": "task instruction plus the question",
  "question": "original question text",
  "ground_truth": "final answer",
  "solution": "original GSM8K answer text"
}
```

During GRPO:

- the model receives `prompt`
- the model samples one or more completions
- reward functions read each completion
- correctness rewards compare the extracted answer against `ground_truth`

There is no target completion used for token-level supervised loss in this stage.

## SFT Record Shape

For SFT, `load_sft_split()` converts each raw example into:

```json
{
  "prompt": "task instruction plus the question",
  "completion": "<reasoning>...</reasoning><answer>...</answer>",
  "question": "original question text",
  "ground_truth": "final answer",
  "reasoning": "reference reasoning without the final #### marker"
}
```

During SFT:

- `input_ids` contain prompt tokens followed by completion tokens
- labels for the prompt are masked with `-100`
- loss is only computed on the completion

This teaches the model to continue from the prompt into the XML answer format.

## Reward Components

The reward functions live in `src/grpo_gsm8k/rewards.py`. The main signals are:

- `correctness_reward`: final answer matches the ground truth
- `numeric_distance_reward`: final number is close to the target
- `xmlcount_reward`: expected XML tags appear
- `soft_format_reward`: broad XML structure is present
- `strict_format_reward`: exact line-based XML format is present
- `int_reward`: answer content is an integer
- `duplicate_tag_penalty`: repeated or malformed tags are penalized

The YAML config controls each reward weight.

## Adapting to Another Task

To reuse the project for a different task, decide three things first:

1. What should the prompt look like?
2. What should a valid completion look like?
3. How should completions be scored?

The likely files to change are:

- `src/grpo_gsm8k/prompts.py` for prompt wording
- `src/grpo_gsm8k/data.py` for dataset mapping
- `src/grpo_gsm8k/rewards.py` for task-specific scoring
