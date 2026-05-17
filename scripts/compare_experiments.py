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
    parser = argparse.ArgumentParser(description="Compare multiple experiment runs on the same GSM8K samples.")
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "grpo_gsm8k_minimal.yaml"),
        help="Path to YAML config.",
    )
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        help="Run to compare, formatted as label=path. Repeat this flag for multiple runs.",
    )
    parser.add_argument("--num-samples", type=int, default=100, help="Number of eval samples to compare.")
    parser.add_argument("--split", default=None, help="Override eval split.")
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "outputs" / "experiment-comparison"),
        help="Directory where the comparison report will be written.",
    )
    return parser.parse_args()


def parse_run_spec(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise ValueError(f"Invalid run spec: {spec!r}. Expected label=path")
    label, raw_path = spec.split("=", 1)
    label = label.strip()
    path = Path(raw_path.strip()).resolve()
    if not label:
        raise ValueError(f"Invalid run spec: {spec!r}. Label cannot be empty")
    if not path.exists():
        raise FileNotFoundError(f"Run path does not exist: {path}")
    return label, path


def write_outputs(output_dir: Path, rows: list[dict], summaries: dict[str, dict[str, float]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows_path = output_dir / "comparison_rows.jsonl"
    summary_json_path = output_dir / "comparison_summary.json"
    summary_md_path = output_dir / "comparison_summary.md"

    write_jsonl(rows_path, rows)
    summary_json_path.write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")

    ordered_labels = list(summaries.keys())
    lines = [
        "# Experiment Comparison",
        "",
        "| Run | Exact Match | XML Compliance | Broken Tag Rate |",
        "| --- | ---: | ---: | ---: |",
    ]
    for label in ordered_labels:
        summary = summaries[label]
        lines.append(
            f"| {label} | {summary['exact_match_rate']:.2%} | {summary['xml_ok_rate']:.2%} | {summary['broken_tag_rate']:.2%} |"
        )

    lines.extend(
        [
            "",
            f"Detailed rows: {rows_path.name}",
            f"Machine-readable summary: {summary_json_path.name}",
            f"Workspace-local caches and logs: {LOCAL_PATHS['local_root']}",
        ]
    )
    summary_md_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    config = load_config(Path(args.config).resolve())
    split = args.split or config.data.eval_split
    output_dir = Path(args.output_dir).resolve()

    dataset = load_prepared_split(config.data, split, args.num_samples)
    records = [dataset[index] for index in range(len(dataset))]

    summaries: dict[str, dict[str, float]] = {}
    row_sets: list[list[dict]] = []
    total_runs = len(args.run) + 1

    print(f"[1/{total_runs}] Evaluating base model...")
    base_tokenizer = load_tokenizer_for_eval(config.model.name, config)
    base_model = load_generation_model(config.model.name, config)
    base_completions = generate_records(base_model, base_tokenizer, records, config, progress_desc="base")
    release_model(base_model)
    base_rows, base_summary = evaluate_completions(records, base_completions, "base")
    summaries["base"] = base_summary
    row_sets.append(base_rows)

    for index, spec in enumerate(args.run, start=2):
        label, path = parse_run_spec(spec)
        print(f"[{index}/{total_runs}] Evaluating {label}: {path}")
        tokenizer = load_tokenizer_for_eval(str(path), config)
        model = load_generation_model(str(path), config)
        completions = generate_records(model, tokenizer, records, config, progress_desc=label)
        release_model(model)
        rows, summary = evaluate_completions(records, completions, label)
        summaries[label] = summary
        row_sets.append(rows)

    merged_rows = merge_row_dicts(*row_sets)
    write_outputs(output_dir, merged_rows, summaries)
    print(f"Comparison finished. Summary written to: {output_dir}")
    print(f"Workspace-local caches and logs live under: {LOCAL_PATHS['local_root']}")


if __name__ == "__main__":
    main()



