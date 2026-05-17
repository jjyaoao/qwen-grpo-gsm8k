# Runbook

Copyable commands for local experiments.

## Environment

```powershell
$env:CONDA_NO_PLUGINS="true"
conda create -n grpo-qwen-gsm8k python=3.10 -y
conda activate grpo-qwen-gsm8k
conda install pytorch pytorch-cuda=12.4 torchvision torchaudio -c pytorch -c nvidia -y
pip install -r requirements-train.txt
pip install -e .
```

## CUDA Check

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

## SFT Warm-Start

```powershell
python scripts/train_sft_xml.py --config configs/grpo_gsm8k_minimal.yaml
```

## GRPO From SFT

```powershell
python scripts/train_grpo_gsm8k.py --config configs/grpo_gsm8k_minimal.yaml --model-path outputs/sft-xml-warmstart
```

## Pure GRPO Baseline

```powershell
python scripts/train_grpo_gsm8k.py --config configs/grpo_gsm8k_minimal.yaml
```

## Single Evaluation

```powershell
python scripts/eval_grpo_gsm8k.py --checkpoint outputs/sft-grpo --label sft_grpo --num-samples 20
```

## Multi-Run Comparison

```powershell
python scripts/compare_experiments.py --run pure_grpo=outputs/pure-grpo --run sft_only=outputs/sft-xml-warmstart --run sft_grpo=outputs/sft-grpo --num-samples 100
```

## Tests

```powershell
python -m pytest tests -q
```
