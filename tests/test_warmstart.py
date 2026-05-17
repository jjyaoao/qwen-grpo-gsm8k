from grpo_gsm8k.data import build_sft_record


def test_build_sft_record_contains_xml_completion():
    row = build_sft_record(
        {
            "question": "A pack has 4 pencils and Sam buys 3 packs. How many pencils does he buy?",
            "answer": "Each pack has 4 pencils, so 3 packs have 12 pencils.\n#### 12",
        }
    )
    assert row["completion"].startswith("<reasoning>")
    assert row["ground_truth"] == "12"


def test_grpo_adapter_detection_uses_adapter_config_file(tmp_path):
    adapter_dir = tmp_path / "test-adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    from scripts.train_grpo_gsm8k import is_adapter_path

    assert is_adapter_path(adapter_dir) is True
