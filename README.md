# Fluent but Foreign

Resources for **Fluent but Foreign: Benchmarking Cultural Understanding of Multilingual Large Language Models in Vietnamese** (WSDM 2027).

- [Paper](https://doi.org/10.1145/3862322.3863624)
- [Supplementary material](supplementary.pdf): annotation workflow and boundary cases, benchmark composition, human evaluation, item-level examples, statistical methods, and source-exclusion results.
- [Analysis resource guide](ANALYSIS_README.txt)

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
├── ontology_history.csv
├── provenance_checks.csv
├── diagnostic_checks.csv
├── scaling_qwen3.csv
├── summarize_checks.py
├── ANALYSIS_README.txt
├── SHA256SUMS.txt
├── supplementary.pdf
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

- **Cultural Sensitivity:** Culturally Agnostic (CA), Language-Specific (CS-L), Entity- or Institution-Specific (CS-E), Cultural Practice (CS-P), or Historical or Sociological Context (CS-H).
- **Text Origin:** Native (NAT), Directly Translated (TRA), or Culturally Adapted (ADP). The frozen set contains NAT and TRA items; no verified ADP instance occurs.

The supplementary material specifies the annotation rules. `ontology_history.csv` records the four ontology versions and reevaluation counts.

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
repository. Run evaluation with:

```bash
python evaluation/evaluation.py
```

For the paper's primary comparisons, base models use option scoring; instruction/chat and Vietnamese-centric models use generation. Base-model generation is reported separately. Outputs include per-item predictions, parse rates, and source and label summaries. Evaluation-script accuracies and parse rates are proportions on a 0–1 scale; the published analysis CSVs report accuracies as percentages and gaps in percentage points.

## Fine-tuning

The `finetuning/` directory contains LoRA fine-tuning scripts for:

- Qwen3-8B
- Qwen3-8B-Base
- Apertus-8B-2509

The scripts use the Open-Instruct training framework.

The source corpus is [SEA-Instruct-2602](https://huggingface.co/datasets/aisingapore/SEA-Instruct-2602). The paper uses 509,070 dialogue-format records retained from 19 culture-related domains; the language and cultural-scope counts are given in the supplementary material. Set `TRAIN_DATASET` to the prepared culture-filtered training mixture, and configure the project, output, cache, and tracking paths in the selected script.

For example:

```bash
TRAIN_DATASET="<PATH_OR_DATASET_ID>" \
bash finetuning/finetune_qwen3_8b_lora.sh
```

## Analysis resources

- `provenance_checks.csv`: per-model native–translated contrasts in the fixed four-option Social Sciences CA stratum, confidence intervals, and full/source-excluded origin gaps.
- `diagnostic_checks.csv`: full-precision accuracy and cultural-gap summaries for the 14 original models and six Qwen3 base checkpoints, with and without MMLU-ProX.
- `scaling_qwen3.csv`: checkpoint sizes, architectures, and display values underlying Figure 5.
- `summarize_checks.py`: dependency-free validation and summaries of these CSVs.

```bash
python3 summarize_checks.py
```

See [ANALYSIS_README.txt](ANALYSIS_README.txt) for supports, units, formulas, and expected summaries. The script reproduces the aggregate correlations and scaling fits from the CSVs; model inference uses the evaluation script above. `SHA256SUMS.txt` records hashes for the analysis resources and supplementary PDF.