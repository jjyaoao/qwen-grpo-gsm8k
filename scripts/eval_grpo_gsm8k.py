from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from grpo_gsm8k.config import load_config
from grpo_gsm8k.data import load_prepared_split
from grpo_gsm8k.evaluation import (
    evaluate_completions,
    generate_records,
    load_generation_model,
    load_tokenizer_for_eval,
    merge_row_dicts,
    release_model,
    write_jsonl,
)
from grpo_gsm8k.runtime import prepare_local_dirs

LOCAL_PATHS = prepare_local_dirs(ROOT)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate base vs tuned model on GSM8K samples.")
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "grpo_gsm8k_minimal.yaml"),
        help="Path to YAML config.",
    )
    parser.add_argument("--checkpoint", required=True, help="Checkpoint or output directory to evaluate.")
    parser.add_argument("--num-samples", type=int, default=20, help="Number of eval samples to compare.")
    parser.add_argument("--split", default=None, help="Override eval split.")
    parser.add_argument("--label", default="tuned", help="Label for the evaluated checkpoint.")
    return parser.parse_args()


def write_outputs(eval_dir: Path, rows: list[dict], summaries: dict[str, dict[str, float]]) -> None:
    eval_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = eval_dir / "eval_samples.jsonl"
    write_jsonl(jsonl_path, rows)

    summary_json_path = eval_dir / "eval_summary.json"
    summary_json_path.write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")

    label = next(key for key in summaries if key != "base")
    summary_path = eval_dir / "eval_summary.md"
    lines = [
        "# GRPO GSM8K Evaluation",
        "",
        "## Base Model",
        f"- XML compliance: {summaries['base']['xml_ok_rate']:.2%}",
        f"- Exact match: {summaries['base']['exact_match_rate']:.2%}",
        f"- Broken tag rate: {summaries['base']['broken_tag_rate']:.2%}",
        "",
        f"## {label}",
        f"- XML compliance: {summaries[label]['xml_ok_rate']:.2%}",
        f"- Exact match: {summaries[label]['exact_match_rate']:.2%}",
        f"- Broken tag rate: {summaries[label]['broken_tag_rate']:.2%}",
        "",
        f"Detailed rows: {jsonl_path.name}",
        f"Machine-readable summary: {summary_json_path.name}",
        f"Workspace-local caches and logs: {LOCAL_PATHS['local_root']}",
    ]
    summary_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    config = load_config(Path(args.config).resolve())
    split = args.split or config.data.eval_split
    checkpoint_dir = Path(args.checkpoint).resolve()
    if not checkpoint_dir.exists():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_dir}")

    dataset = load_prepared_split(config.data, split, args.num_samples)
    records = [dataset[index] for index in range(len(dataset))]

    base_tokenizer = load_tokenizer_for_eval(config.model.name, config)
    base_model = load_generation_model(config.model.name, config)
    base_completions = generate_records(base_model, base_tokenizer, records, config)
    release_model(base_model)
    base_rows, base_summary = evaluate_completions(records, base_completions, "base")

    tuned_tokenizer = load_tokenizer_for_eval(str(checkpoint_dir), config)
    tuned_model = load_generation_model(str(checkpoint_dir), config)
    tuned_completions = generate_records(tuned_model, tuned_tokenizer, records, config)
    release_model(tuned_model)
    tuned_rows, tuned_summary = evaluate_completions(records, tuned_completions, args.label)

    rows = merge_row_dicts(base_rows, tuned_rows)
    summaries = {"base": base_summary, args.label: tuned_summary}
    eval_dir = checkpoint_dir / "eval"
    write_outputs(eval_dir, rows, summaries)
    print(f"Evaluation finished. Summary written to: {eval_dir}")
    print(f"Workspace-local caches and logs live under: {LOCAL_PATHS['local_root']}")


if __name__ == "__main__":
    main()
