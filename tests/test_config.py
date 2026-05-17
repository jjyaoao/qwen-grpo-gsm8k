from grpo_gsm8k.config import load_config
from grpo_gsm8k.runtime import resolve_report_to


def test_monitoring_section_is_loaded_from_yaml():
    config = load_config("configs/grpo_gsm8k_minimal.yaml")
    assert config.monitoring.backend == "swanlab"
    assert config.monitoring.mode == "local"
    assert config.monitoring.project == "grpo-gsm8k"


def test_updated_training_config_matches_reference_style_rewards():
    config = load_config("configs/grpo_gsm8k_minimal.yaml")
    assert config.trainer.max_prompt_length == 256
    assert config.trainer.max_completion_length == 160
    assert config.reward.weights["correctness_reward"] == 1.0
    assert config.reward.weights["xmlcount_reward"] == 1.0
    assert config.reward.weights["strict_format_reward"] == 1.0
    assert config.reward.weights["int_reward"] == 1.0
    assert config.sft.output_dir == "outputs/sft-xml-warmstart"
    assert config.sft.train_size == 500


def test_resolve_report_to_prefers_monitoring_backend():
    assert resolve_report_to("auto", "wandb") == "wandb"
    assert resolve_report_to("auto", "swanlab") == "swanlab"
    assert resolve_report_to("auto", "none") == []
