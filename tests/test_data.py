from grpo_gsm8k.data import (
    build_sft_record,
    build_training_record,
    build_xml_completion,
    extract_gsm8k_answer,
    extract_gsm8k_reasoning,
)


def test_extract_gsm8k_answer_reads_hash_marker():
    assert extract_gsm8k_answer("We compute everything.\n#### 84") == "84"


def test_extract_gsm8k_reasoning_returns_prefix_before_hashes():
    reasoning = extract_gsm8k_reasoning("First compute 2+3=5.\n#### 5")
    assert reasoning == "First compute 2+3=5."


def test_build_xml_completion_wraps_reasoning_and_answer():
    xml = build_xml_completion("Reason here", "5")
    assert xml.startswith("<reasoning>\n")
    assert "</reasoning>\n<answer>\n5\n</answer>" in xml


def test_build_training_record_shapes_prompt_and_ground_truth():
    record = build_training_record(
        {
            "question": "If Ann has 2 apples and buys 3 more, how many apples does she have?",
            "answer": "She starts with 2 and adds 3.\n#### 5",
        }
    )
    assert "Question:" in record["prompt"]
    assert "If Ann has 2 apples" in record["prompt"]
    assert record["ground_truth"] == "5"
    assert record["question"].startswith("If Ann")


def test_build_sft_record_creates_xml_target():
    record = build_sft_record(
        {
            "question": "If Ann has 2 apples and buys 3 more, how many apples does she have?",
            "answer": "She starts with 2 and adds 3.\n#### 5",
        }
    )
    assert record["completion"].startswith("<reasoning>")
    assert "<answer>\n5\n</answer>" in record["completion"]
