import argparse
import os

import numpy as np
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)


def summarize_counts(values, max_items=50):
    counts = {}
    for value in values:
        value_text = str(value)
        counts[value_text] = counts.get(value_text, 0) + 1

    sorted_counts = sorted(counts.items(), key=lambda item: item[1], reverse=True)
    summary = dict(sorted_counts[:max_items])
    if len(sorted_counts) > max_items:
        summary["<other_sources>"] = sum(count for _, count in sorted_counts[max_items:])
    return summary


def get_opts():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-name", type=str, default="yaful/MAGE")
    parser.add_argument("--model-name", type=str, default="microsoft/mdeberta-v3-base")
    parser.add_argument("--output-dir", type=str, default="models/mdeberta-v3-base-mage-filtered")
    parser.add_argument("--text-column", type=str, default="text")
    parser.add_argument("--label-column", type=str, default="label")
    parser.add_argument("--source-column", type=str, default="source")
    parser.add_argument(
        "--blocked-sources",
        nargs="*",
        default=["hc3", "m4"],
        help="Case-insensitive source substrings to exclude from training/eval data",
    )
    parser.add_argument(
        "--allow-missing-source-column",
        action="store_true",
        help="Allow training when the dataset has no source column to audit",
    )
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--num-train-epochs", type=float, default=2.0)
    parser.add_argument("--learning-rate", type=float, default=1.5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--train-batch-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--validation-split-ratio", type=float, default=0.1)
    parser.add_argument("--save-total-limit", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--fp16", action="store_true", help="Use fp16 training on CUDA GPUs")
    return parser.parse_args()


def source_is_blocked(source, blocked_sources):
    source_text = str(source).lower()
    return any(blocked_source in source_text for blocked_source in blocked_sources)


def filter_blocked_sources(dataset, source_column, blocked_sources, allow_missing_source_column=False):
    blocked_sources = [str(source).lower() for source in blocked_sources if str(source).strip()]
    if not blocked_sources:
        print("No blocked sources configured; source filtering skipped.")
        return dataset

    filtered_dataset = {}
    for split_name, split_dataset in dataset.items():
        if source_column not in split_dataset.column_names:
            message = (
                f"Split '{split_name}' has no '{source_column}' column; "
                "cannot verify that M4/HC3 samples are absent."
            )
            if not allow_missing_source_column:
                raise ValueError(
                    message
                    + " Pass --allow-missing-source-column only if you have audited "
                    "the dataset source separately."
                )
            print(message + " Source filtering skipped for this split.")
            filtered_dataset[split_name] = split_dataset
            continue

        original_size = len(split_dataset)
        print(
            f"Split '{split_name}' source counts: "
            f"{summarize_counts(split_dataset[source_column])}"
        )

        filtered_split = split_dataset.filter(
            lambda x: not source_is_blocked(x[source_column], blocked_sources)
        )
        removed_size = original_size - len(filtered_split)
        print(
            f"Split '{split_name}': removed {removed_size} samples from blocked "
            f"sources {blocked_sources}; kept {len(filtered_split)} / {original_size}."
        )
        filtered_dataset[split_name] = filtered_split

    return dataset.__class__(filtered_dataset)


def validate_columns(dataset, text_column, label_column, split_name):
    missing_columns = {
        column
        for column in (text_column, label_column)
        if column not in dataset.column_names
    }
    if missing_columns:
        raise ValueError(
            f"Split '{split_name}' is missing required columns: "
            f"{sorted(missing_columns)}"
        )


def pick_splits(dataset, validation_split_ratio, seed):
    if "train" in dataset:
        train_dataset = dataset["train"]
    else:
        first_split = next(iter(dataset.keys()))
        train_dataset = dataset[first_split]

    eval_dataset = None
    for split_name in ("validation", "valid", "dev", "test"):
        if split_name in dataset:
            eval_dataset = dataset[split_name]
            break

    if eval_dataset is None:
        split = train_dataset.train_test_split(test_size=validation_split_ratio, seed=seed)
        train_dataset = split["train"]
        eval_dataset = split["test"]

    return train_dataset, eval_dataset


def maybe_limit(dataset, max_samples, seed):
    if max_samples is None or max_samples >= len(dataset):
        return dataset
    return dataset.shuffle(seed=seed).select(range(max_samples))


def main():
    opts = get_opts()
    set_seed(opts.seed)

    raw_dataset = load_dataset(opts.dataset_name)
    raw_dataset = filter_blocked_sources(
        raw_dataset,
        source_column=opts.source_column,
        blocked_sources=opts.blocked_sources,
        allow_missing_source_column=opts.allow_missing_source_column,
    )
    train_dataset, eval_dataset = pick_splits(raw_dataset, opts.validation_split_ratio, opts.seed)
    validate_columns(train_dataset, opts.text_column, opts.label_column, "train")
    validate_columns(eval_dataset, opts.text_column, opts.label_column, "eval")
    train_dataset = maybe_limit(train_dataset, opts.max_train_samples, opts.seed)
    eval_dataset = maybe_limit(eval_dataset, opts.max_eval_samples, opts.seed)

    tokenizer = AutoTokenizer.from_pretrained(opts.model_name)

    def preprocess(batch):
        return tokenizer(batch[opts.text_column], truncation=True, max_length=opts.max_length)

    keep_columns = {opts.text_column, opts.label_column}
    train_dataset = train_dataset.filter(lambda x: x[opts.text_column] is not None and x[opts.label_column] is not None)
    eval_dataset = eval_dataset.filter(lambda x: x[opts.text_column] is not None and x[opts.label_column] is not None)

    tokenized_train = train_dataset.map(preprocess, batched=True, remove_columns=[c for c in train_dataset.column_names if c not in keep_columns])
    tokenized_eval = eval_dataset.map(preprocess, batched=True, remove_columns=[c for c in eval_dataset.column_names if c not in keep_columns])

    if opts.label_column != "label":
        tokenized_train = tokenized_train.rename_column(opts.label_column, "label")
        tokenized_eval = tokenized_eval.rename_column(opts.label_column, "label")

    model = AutoModelForSequenceClassification.from_pretrained(
        opts.model_name,
        num_labels=2,
        id2label={0: "LABEL_0", 1: "LABEL_1"},
        label2id={"LABEL_0": 0, "LABEL_1": 1},
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        logits = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        human_probs = probs[:, 1]
        preds = human_probs >= 0.5
        return {
            "accuracy": accuracy_score(labels, preds),
            "f1": f1_score(labels, preds),
            "auc": roc_auc_score(labels, human_probs),
        }

    training_args = TrainingArguments(
        output_dir=opts.output_dir,
        learning_rate=opts.learning_rate,
        per_device_train_batch_size=opts.train_batch_size,
        per_device_eval_batch_size=opts.eval_batch_size,
        gradient_accumulation_steps=opts.gradient_accumulation_steps,
        num_train_epochs=opts.num_train_epochs,
        weight_decay=opts.weight_decay,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=100,
        load_best_model_at_end=True,
        metric_for_best_model="auc",
        greater_is_better=True,
        save_total_limit=opts.save_total_limit,
        gradient_checkpointing=opts.gradient_checkpointing,
        fp16=opts.fp16,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_eval,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    trainer.train()
    os.makedirs(opts.output_dir, exist_ok=True)
    trainer.save_model(opts.output_dir)
    tokenizer.save_pretrained(opts.output_dir)
    print(f"Saved fine-tuned model to {opts.output_dir}")


if __name__ == "__main__":
    main()
