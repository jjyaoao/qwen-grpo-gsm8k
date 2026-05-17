PROMPT_TEMPLATE = """Solve the following math word problem.

Respond using only this exact XML structure:
<reasoning>
...
</reasoning>
<answer>
...
</answer>

Requirements:
- Put your reasoning inside <reasoning>.
- Put only the final answer inside <answer>.
- Do not output any text before <reasoning> or after </answer>.

Question:
{question}
"""


def build_prompt(question: str) -> str:
    return PROMPT_TEMPLATE.format(question=question.strip())
