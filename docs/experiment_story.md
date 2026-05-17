# Experiment Story

This project is a small-model RL learning experiment, not a leaderboard run.

The goal is to build a minimal loop that can be explained clearly:

- Use `Qwen/Qwen2.5-0.5B-Instruct` as the base model.
- Use `openai/gsm8k` as a compact math dataset.
- Require the model to answer with `<reasoning>` and `<answer>` XML tags.
- Compare pure GRPO against an SFT warm-start followed by GRPO.

## The Main Question

Can a small instruction model learn a structured answer format through GRPO alone?

The first answer from the experiment is: not reliably. Pure GRPO can produce text and sometimes hit the right final number, but it often fails to terminate cleanly or keep the requested XML structure. This makes it a useful negative baseline.

## Why Pure GRPO Struggles Here

The early pure GRPO runs showed symptoms like:

- completions reaching the maximum generation length
- `clipped_ratio` staying high
- format rewards remaining near zero
- weak separation between good and bad completions inside a group

That points to sparse or hard-to-reach reward signals. The model is not starting from behavior that already resembles the target output, so format rewards are difficult to obtain consistently.

## Why Add SFT First

The SFT stage teaches the model the response shell:

```xml
<reasoning>
...
</reasoning>
<answer>
...
</answer>
```

After that, GRPO has a better starting point. Instead of asking RL to discover both the format and the answer behavior from scratch, the experiment asks GRPO to refine a behavior that already roughly matches the expected interface.

## Experiment Matrix

The useful comparison is:

- `base`: original model with no tuning
- `pure_grpo`: GRPO directly from the base model
- `sft_only`: XML-format supervised warm-start
- `sft_grpo`: SFT warm-start followed by GRPO

This matrix makes the story easier to reason about: each row answers one specific question about what changed.

## Current Takeaway

For this small setup, `SFT warm-start + GRPO` is the more practical route. The pure GRPO run is still worth keeping as a baseline because it shows why initialization, prompt shape, and reward density matter.
