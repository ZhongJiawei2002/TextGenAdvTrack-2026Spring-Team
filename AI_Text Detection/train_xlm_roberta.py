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


def get_opts():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-name", type=str, default="yaful/MAGE")
    parser.add_argument("--model-name", type=str, default="xlm-roberta-base")
    parser.add_argument("--output-dir", type=str, default="models/xlm-roberta-mage")
    parser.add_argument("--text-column", type=str, default="text")
    parser.add_argument("--label-column", type=str, default="label")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--num-train-epochs", type=float, default=2.0)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--train-batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--validation-split-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp16", action="store_true", help="Use fp16 training on CUDA GPUs")
    return parser.parse_args()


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
    train_dataset, eval_dataset = pick_splits(raw_dataset, opts.validation_split_ratio, opts.seed)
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
        save_total_limit=2,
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
