from grpo_gsm8k.rewards import (
    correctness_reward,
    duplicate_tag_penalty,
    int_reward,
    numeric_distance_reward,
    score_completion,
    soft_format_reward,
    strict_format_reward,
    xmlcount_reward,
)


def test_correctness_reward_uses_reference_scale():
    rewards = correctness_reward(
        completions=["<answer>84</answer>", "<answer>10</answer>"],
        ground_truth=["84", "11"],
    )
    assert rewards == [2.0, 0.0]


def test_xmlcount_reward_caps_at_half_point():
    rewards = xmlcount_reward(
        completions=[
            "<reasoning>x</reasoning><answer>1</answer>",
            "<reasoning>x",
            "plain text",
        ]
    )
    assert rewards == [0.5, 0.125, 0.0]


def test_numeric_distance_reward_gives_partial_credit_for_near_numeric_answers():
    rewards = numeric_distance_reward(
        completions=[
            "<answer>100</answer>",
            "<answer>101</answer>",
            "<answer>104</answer>",
            "<answer>112</answer>",
            "<answer>abc</answer>",
        ],
        ground_truth=["100", "100", "100", "100", "100"],
    )
    assert rewards == [1.0, 0.75, 0.5, 0.0, 0.0]


def test_soft_and_strict_format_rewards_match_reference_intent():
    soft = soft_format_reward(
        completions=[
            "<reasoning>x</reasoning><answer>1</answer>",
            "<reasoning>x</reasoning>",
        ]
    )
    strict = strict_format_reward(
        completions=[
            "<reasoning>\nx\n</reasoning>\n<answer>\n1\n</answer>",
            "<reasoning>x</reasoning><answer>1</answer>",
        ]
    )
    assert soft == [0.5, 0.0]
    assert strict == [0.5, 0.0]


def test_int_reward_requires_pure_numeric_answer_text():
    rewards = int_reward(
        completions=[
            "<answer>84</answer>",
            "<answer>$84</answer>",
            "<answer>eighty four</answer>",
        ]
    )
    assert rewards == [0.5, 0.5, 0.0]


def test_duplicate_tag_penalty_flags_broken_structure_only():
    rewards = duplicate_tag_penalty(
        completions=[
            "<reasoning>x</reasoning><answer>1</answer>",
            "<answer>1</answer><answer>2</answer>",
            "plain text only",
        ]
    )
    assert rewards == [0.0, -0.25, 0.0]


def test_score_completion_reports_xml_and_match():
    metrics = score_completion(
        "<reasoning>\ncalc\n</reasoning>\n<answer>\n240\n</answer>",
        "240",
    )
    assert metrics["xml_ok"] is True
    assert metrics["exact_match"] is True
    assert metrics["predicted_answer"] == "240"
