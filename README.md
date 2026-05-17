# mini-grpo-gsm8k

Small, local GRPO experiments for teaching a 0.5B Qwen model to answer GSM8K problems with a simple XML response format.

This repository is meant to be an open, reproducible learning project rather than a full RLHF framework. It keeps the scope deliberately small:

- Base model: `Qwen/Qwen2.5-0.5B-Instruct`
- Dataset: `openai/gsm8k` (`main`)
- Training path: XML warm-start SFT, then GRPO
- Target hardware: one local Windows machine with an 8 GB GPU
- Main lesson: reward design and initialization matter a lot for small-model RL

## Why This Exists

The project demonstrates a compact post-training loop:

1. Load GSM8K math word problems.
2. Ask the model to respond in this XML shape:

   ```xml
   <reasoning>
   ...
   </reasoning>
   <answer>
   ...
   </answer>
   ```

3. Warm-start the model with SFT so it learns the response shell.
4. Continue with GRPO using correctness and format rewards.
5. Compare `base`, `pure_grpo`, `sft_only`, and `sft_grpo` runs.

The pure GRPO baseline is intentionally useful even when it performs poorly: it shows how a small model can produce non-empty outputs without reliably learning the required structure.

## Repository Layout

```text
configs/                  YAML experiment configs
docs/                     experiment notes and task/data explanations
scripts/train_sft_xml.py  SFT warm-start entrypoint
scripts/train_grpo_gsm8k.py
scripts/eval_grpo_gsm8k.py
scripts/compare_experiments.py
src/grpo_gsm8k/           data, prompts, rewards, config, evaluation helpers
tests/                    unit tests for config, data, reward, and logging logic
```

Local downloads and generated artifacts are intentionally not tracked:

```text
.local/   Hugging Face cache, dataset cache, SwanLab/W&B local files
outputs/  adapters, checkpoints, metrics, evaluation samples
.tmp/     scratch files
```

## Setup

Create a dedicated environment. The training stack expects CUDA when 4-bit loading is enabled.

```powershell
$env:CONDA_NO_PLUGINS="true"
conda create -n grpo-qwen-gsm8k python=3.10 -y
conda activate grpo-qwen-gsm8k
```

Install CUDA PyTorch first:

```powershell
conda install pytorch pytorch-cuda=12.4 torchvision torchaudio -c pytorch -c nvidia -y
```

Then install the rest:

```powershell
pip install -r requirements-train.txt
pip install -e .
```

Check CUDA before training:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

The final line should print `True`.

## Recommended Workflow

Warm-start with XML-format SFT:

```powershell
python scripts/train_sft_xml.py --config configs/grpo_gsm8k_minimal.yaml
```

Continue with GRPO from the SFT adapter:

```powershell
python scripts/train_grpo_gsm8k.py --config configs/grpo_gsm8k_minimal.yaml --model-path outputs/sft-xml-warmstart
```

Run pure GRPO from the base model for comparison:

```powershell
python scripts/train_grpo_gsm8k.py --config configs/grpo_gsm8k_minimal.yaml
```

## Evaluation

Evaluate one adapter/checkpoint:

```powershell
python scripts/eval_grpo_gsm8k.py --checkpoint outputs/sft-grpo --label sft_grpo --num-samples 20
```

Compare multiple runs on the same eval set:

```powershell
python scripts/compare_experiments.py --run pure_grpo=outputs/pure-grpo --run sft_only=outputs/sft-xml-warmstart --run sft_grpo=outputs/sft-grpo --num-samples 100
```

Evaluation files are written under each run's `eval/` directory or under `outputs/experiment-comparison/`.

## Monitoring

The default config uses SwanLab in local mode:

```yaml
monitoring:
  backend: swanlab
  mode: local
```

Watch local curves in a second terminal:

```powershell
swanlab watch .local/swanlab
```

Both SFT and GRPO also write:

- `training_log.jsonl`: one metrics record per logging step
- `latest_metrics.yaml`: the latest metrics snapshot
- `train_metrics.yaml`: final trainer metrics

## Tests

Run the fast unit tests:

```powershell
python -m pytest tests -q
```

These tests do not download the model or run training.

## Docs

- [Experiment story](docs/experiment_story.md): what the experiment is trying to show
- [Task and data guide](docs/task_data_guide.md): prompt, completion, reward, and dataset shape
- [Runbook](docs/runbook.md): copyable local commands

## Publishing Notes

Before pushing this repository publicly:

- Keep `.local/`, `.tmp/`, and `outputs/` out of git.
- Decide whether trained LoRA adapters should be uploaded separately, for example to Hugging Face.
- Add a license file before making the repository public.
- Include final eval numbers only after rerunning the comparison on the same sample set.
