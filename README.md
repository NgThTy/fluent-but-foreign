# Benchmark Resources

This repository contains the benchmark annotations, evaluation code, and fine-tuning resources.

## Repository Structure

```text
.
├── Global-MMLU/
│   └── 1600_labels_Global-MMLU.json
├── MMLU-ProX/
│   └── 900_labels_MMLU-ProX.json
├── SeaExam/
│   └── 857_labels_SeaExam.json
├── VMLU/
│   └── 1000_labels_VMLU.json
├── evaluation/
│   └── evaluation.py
├── finetuning/
│   ├── finetune_apertus_8b_lora.sh
│   ├── finetune_qwen3_8b_base_lora.sh
│   └── finetune_qwen3_8b_lora.sh
├── requirements.txt
└── README.md
```

## Data

The benchmark contains 4,357 annotated Vietnamese multiple-choice items from four source benchmarks:

- Global-MMLU: 1,600 items
- MMLU-ProX: 900 items
- SeaExam: 857 items
- VMLU: 1,000 items

Each item is annotated along two dimensions:

- Cultural Sensitivity
- Text Origin

## Installation

Install the required dependencies with:

```bash
python -m pip install -r requirements.txt
```

## Evaluation

The evaluation script is located at:

```text
evaluation/evaluation.py
```

It supports two evaluation protocols:

- `generation`: deterministic answer generation followed by answer parsing.
- `option_scoring`: next-token answer-option scoring over the available
  answer choices.

Set the model to evaluate in `evaluation/evaluation.py`:

```python
MODEL_ID = "<MODEL_ID_OR_LOCAL_PATH>"
```

and select either:

```python
EVAL_METHOD = "generation"
```

or:

```python
EVAL_METHOD = "option_scoring"
```

The benchmark is loaded directly from the JSON files included in this
repository.

## Fine-tuning

The `finetuning/` directory contains LoRA fine-tuning scripts for:

- Qwen3-8B
- Qwen3-8B-Base
- Apertus-8B-2509

The scripts use the Open-Instruct training framework.

For anonymous review, the culture-focused training corpus described in the
paper is supplied through the `TRAIN_DATASET` environment variable rather
than through an author-identifying public repository URL.

For example:

```bash
TRAIN_DATASET="<PATH_OR_DATASET_ID>" \
bash finetuning/finetune_qwen3_8b_lora.sh
```

Permanent public resource links will be added after the double-anonymous
review process.