from grpo_gsm8k.evaluation import is_adapter_path


def test_is_adapter_path_detects_adapter_config(tmp_path):
    path = tmp_path / "adapter"
    path.mkdir(parents=True, exist_ok=True)
    (path / "adapter_config.json").write_text("{}", encoding="utf-8")
    assert is_adapter_path(path) is True


def test_is_adapter_path_false_for_regular_directory(tmp_path):
    path = tmp_path / "regular"
    path.mkdir(parents=True, exist_ok=True)
    assert is_adapter_path(path) is False
