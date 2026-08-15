##### 1. INSTALLATION & IMPORTS #####
"""
!pip install -q -U "pandas==2.2.2"
!pip install -q -U transformers accelerate bitsandbytes datasets scikit-learn tqdm
"""

import os
import re
import torch
import torch.nn.functional as F
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from datasets import load_dataset, concatenate_datasets, Value
from sklearn.metrics import accuracy_score, f1_score, classification_report
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
##### 2. CONFIGURATION (SELECT EVALUATION METHOD HERE) #####
EVAL_METHOD = "option_scoring"
MODEL_ID = "" # Choose: model id
SAVE_DIR = os.environ.get(
    "SAVE_DIR",
    str(REPO_ROOT / "results" / EVAL_METHOD)
)

os.makedirs(SAVE_DIR, exist_ok=True)

##### 3. LOAD AND PREPROCESS DATASETS #####


DATA_FILES = {
    "seaexam": REPO_ROOT / "SeaExam" / "857_labels_SeaExam.json",
    "vmlu": REPO_ROOT / "VMLU" / "1000_labels_VMLU.json",
    "global_mmlu": REPO_ROOT / "Global-MMLU" / "1600_labels_Global-MMLU.json",
    "mmlu_prox": REPO_ROOT / "MMLU-ProX" / "900_labels_MMLU-ProX.json",
}
print("Loading datasets...")

subsets = ["seaexam", "vmlu", "global_mmlu", "mmlu_prox"]
loaded_ds = []

for sub in subsets:
    ds = load_dataset(
        "json",
        data_files={"test": str(DATA_FILES[sub])},
        split="test",
    )
    ds = ds.cast_column("sample_id", Value("string")).remove_columns("metadata")
    ds = ds.add_column("source", [sub] * len(ds))
    loaded_ds.append(ds)

dataset = concatenate_datasets(loaded_ds)
print(f"Total samples loaded: {len(dataset)}")

##### 4. LOAD MODEL & TOKENIZER #####
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=quantization_config,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)
model.eval()

##### 5. BUILD PROMPT FUNCTION BASED ON METHOD #####
def build_prompt(sample, tokenizer, method):
    options_text = "\n".join([f"{o['id']}. {o['text']}" for o in sample["options"]])
    question_block = f"Câu hỏi:\n{sample['question']}\n\nCác lựa chọn:\n{options_text}\n"

    if method == "generation" and tokenizer.chat_template:
        prompt = f"Dựa vào kiến thức của bạn, hãy trả lời câu hỏi trắc nghiệm sau.\n\n{question_block}\nChỉ trả lời đúng một ký tự duy nhất từ A-Z. Không giải thích."
        messages = [{"role": "user", "content": prompt}]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        # Completion style + 1-shot (used for option scoring or models without chat templates)
        few_shot_example = (
            "Câu hỏi:\nThủ đô của Việt Nam là gì?\n\n"
            "Các lựa chọn:\nA. Hà Nội\nB. TP. Hồ Chí Minh\nC. Đà Nẵng\nD. Huế\n\n"
            "Đáp án: A\n\n"
        )
        return few_shot_example + question_block + "\nĐáp án:"

##### 6. RUN EVALUATION #####
results = []

if EVAL_METHOD == "option_scoring":
    ANCHOR_PROMPT = "Đáp án:"
    anchor_ids = tokenizer.encode(ANCHOR_PROMPT, add_special_tokens=False)
    ALL_LETTERS = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
    LETTER_TOKEN_IDS = {}
    for letter in ALL_LETTERS:
        full_ids = tokenizer.encode(ANCHOR_PROMPT + " " + letter, add_special_tokens=False)
        LETTER_TOKEN_IDS[letter] = full_ids[len(anchor_ids)]

    print("Running Option Scoring evaluation...")
    for sample in tqdm(dataset):
        prompt = build_prompt(sample, tokenizer, "option_scoring")
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model(**inputs)
            last_token_logits = outputs.logits[0, -1, :].to(torch.float32)

        if torch.isnan(last_token_logits).any():
            last_token_logits = torch.nan_to_num(last_token_logits, nan=-1e9, posinf=1e4, neginf=-1e9)

        option_ids = [o["id"] for o in sample["options"]]
        candidate_ids = [LETTER_TOKEN_IDS[l] for l in option_ids]
        candidate_logits = last_token_logits[candidate_ids]
        probs = F.softmax(candidate_logits, dim=-1)

        pred_idx = int(candidate_logits.argmax())
        prediction = option_ids[pred_idx]
        confidence = float(probs[pred_idx])
        label = sample["answer"]

        results.append({
            "sample_id": str(sample["sample_id"]),
            "source": sample["source"],
            "question": sample["question"],
            "label": label,
            "raw_prediction": str({l: round(p, 4) for l, p in zip(option_ids, probs.tolist())}),
            "prediction": prediction,
            "confidence": confidence,
            "parsed": True,
            "correct": prediction == label
        })

elif EVAL_METHOD == "generation":
    print("Running Generation evaluation...")
    for sample in tqdm(dataset):
        prompt = build_prompt(sample, tokenizer, "generation")
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)

        outputs = model.generate(
            **inputs,
            max_new_tokens=8,
            do_sample=False,
            temperature=0.0,
            pad_token_id=tokenizer.eos_token_id,
        )

        generated = outputs[0][inputs["input_ids"].shape[1]:]
        raw_prediction = tokenizer.decode(generated, skip_special_tokens=True).strip()

        match = re.search(r"\b([A-Z])\b", raw_prediction)
        if match:
            prediction = match.group(1)
            parsed = True
        else:
            prediction = "INVALID"
            parsed = False

        label = sample["answer"]

        results.append({
            "sample_id": str(sample["sample_id"]),
            "source": sample["source"],
            "question": sample["question"],
            "label": label,
            "raw_prediction": raw_prediction,
            "prediction": prediction,
            "confidence": 1.0 if parsed else 0.0,
            "parsed": parsed,
            "correct": prediction == label
        })

results_df = pd.DataFrame(results)

##### 7. COMPUTE METRICS AND SAVE RESULTS #####
labels = results_df["label"].tolist()
preds = results_df["prediction"].tolist()

accuracy = accuracy_score(labels, preds)
macro_f1 = f1_score(labels, preds, average="macro", labels=sorted(list(set(labels))))
parse_rate = results_df["parsed"].mean()
invalid_rate = 1 - parse_rate

print("=" * 50)
print(f"Overall Metrics ({EVAL_METHOD})")
print("=" * 50)
print(f"Accuracy      : {accuracy:.4f}")
print(f"Macro-F1      : {macro_f1:.4f}")
print(f"Parse Rate    : {parse_rate:.4f}")
print(f"Invalid Rate  : {invalid_rate:.4f}")
print("\nClassification Report:\n", classification_report(labels, preds, zero_division=0))

##### 8. SUMMARY BY SUBSET & CULTURAL LABELS #####
# 1. Summary by source subset
summary = []
for subset in results_df["source"].unique():
    df = results_df[results_df["source"] == subset]
    acc = accuracy_score(df["label"], df["prediction"])
    try:
        macro = f1_score(df["label"], df["prediction"], average="macro", labels=sorted(df["label"].unique()))
    except ValueError:
        macro = float("nan")
    parse = df["parsed"].mean()

    summary.append({
        "subset": subset,
        "samples": len(df),
        "accuracy": acc,
        "macro_f1": macro,
        "parse_rate": parse,
        "invalid_rate": 1 - parse
    })
summary_df = pd.DataFrame(summary)

# 2. Merge cultural labels from original dataset
label_cols = ["sample_id", "cs_ca_label", "nat_tra_adp_label", "final_label"]
labels_df = dataset.to_pandas()[label_cols].copy()
labels_df["sample_id"] = labels_df["sample_id"].astype(str)
results_df["sample_id"] = results_df["sample_id"].astype(str)

results_df = results_df.drop(columns=[c for c in label_cols[1:] if c in results_df.columns])
results_df = results_df.merge(labels_df, on="sample_id", how="left")

# 3. Helper function for grouped summaries
def summarize_by(df, group_col):
    rows = []
    for value in df[group_col].dropna().unique():
        sub = df[df[group_col] == value]
        if len(sub) == 0:
            continue
        acc = accuracy_score(sub["label"], sub["prediction"])
        try:
            macro = f1_score(sub["label"], sub["prediction"], average="macro", labels=sorted(sub["label"].unique()))
        except ValueError:
            macro = float("nan")
        parse = sub["parsed"].mean()

        rows.append({
            group_col: value,
            "samples": len(sub),
            "accuracy": acc,
            "macro_f1": macro,
            "parse_rate": parse,
            "invalid_rate": 1 - parse
        })
    return pd.DataFrame(rows).sort_values("samples", ascending=False).reset_index(drop=True)

cs_ca_summary = summarize_by(results_df, "cs_ca_label")
nat_tra_adp_summary = summarize_by(results_df, "nat_tra_adp_label")
final_label_summary = summarize_by(results_df, "final_label")

print("\n" + "=" * 50)
print("Summary by Source Subset")
print("=" * 50)
print(summary_df)

# --- 9. SAVE REPORTS AND PREDICTIONS ---
for subset in results_df["source"].unique():
    df = results_df[results_df["source"] == subset]
    df.to_csv(f"{SAVE_DIR}/{subset}.csv", index=False, encoding="utf-8-sig")

summary_df.to_csv(f"{SAVE_DIR}/summary_metrics.csv", index=False, encoding="utf-8-sig")
cs_ca_summary.to_csv(f"{SAVE_DIR}/summary_by_cs_ca_label.csv", index=False, encoding="utf-8-sig")
nat_tra_adp_summary.to_csv(f"{SAVE_DIR}/summary_by_nat_tra_adp_label.csv", index=False, encoding="utf-8-sig")
final_label_summary.to_csv(f"{SAVE_DIR}/summary_by_final_label.csv", index=False, encoding="utf-8-sig")
results_df.to_csv(f"{SAVE_DIR}/all_predictions.csv", index=False, encoding="utf-8-sig")

print(f"\nSuccessfully saved all subset CSVs, summary reports, and predictions to: {SAVE_DIR}")