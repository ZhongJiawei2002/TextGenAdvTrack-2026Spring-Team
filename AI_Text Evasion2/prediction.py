import argparse
import os
import time

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline


def get_opts():
    parser = argparse.ArgumentParser()
    parser.add_argument("--your-team-name", type=str, required=True, help="Your team name")
    parser.add_argument("--data-path", type=str, required=True, help="Path to the CSV dataset")
    parser.add_argument(
        "--model-path",
        type=str,
        default="xlm-roberta-mage-200k-2ep-bs16",
        help="Path to the fine-tuned model directory or a Hugging Face model id",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        default="xlm-roberta",
        help="Kept for compatibility with the official command template",
    )
    parser.add_argument("--result-path", type=str, required=True, help="Path to save the results")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size used during inference")
    parser.add_argument("--max-length", type=int, default=512, help="Maximum token length")
    parser.add_argument(
        "--calibration-threshold",
        type=float,
        default=0,
        help=(
            "Calibrate raw P(human_text) as p / (p + threshold). "
            "Use 0 to disable calibration."
        ),
    )
    parser.add_argument(
        "--device",
        type=int,
        default=0 if torch.cuda.is_available() else -1,
        help="GPU id for inference. Use -1 for CPU.",
    )
    return parser.parse_args()


def get_dataset(opts):
    print(f"Loading dataset from {opts.data_path}...")
    data = pd.read_csv(opts.data_path)

    required_cols = {"prompt", "text"}
    missing_cols = required_cols - set(data.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {sorted(missing_cols)}")

    dataset = data[["prompt", "text"]].copy()
    dataset["prompt"] = dataset["prompt"].fillna("").astype(str)
    dataset["text"] = dataset["text"].fillna("").astype(str)
    print(f"Prepared dataset with {len(dataset)} samples")
    return dataset


def get_model(opts):
    print(f"Loading detector model from {opts.model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(opts.model_path)
    model = AutoModelForSequenceClassification.from_pretrained(opts.model_path)

    classifier = pipeline(
        "text-classification",
        model=model,
        tokenizer=tokenizer,
        device=opts.device,
        top_k=None,
        truncation=True,
        max_length=opts.max_length,
    )
    print("Model loaded successfully")
    return classifier


def extract_human_probability(prediction):
    """Return P(human_text). For this task LABEL_1 means human_text."""
    if prediction and isinstance(prediction[0], list):
        prediction = prediction[0]

    score_map = {item["label"]: float(item["score"]) for item in prediction}
    if "LABEL_1" in score_map:
        return score_map["LABEL_1"]
    if "human" in score_map:
        return score_map["human"]
    if "human_text" in score_map:
        return score_map["human_text"]

    raise ValueError(f"Cannot find human label in prediction: {prediction}")


def calibrate_human_probability(raw_score, threshold):
    raw_score = max(0.0, min(1.0, float(raw_score)))
    if threshold <= 0:
        return raw_score
    return raw_score / (raw_score + threshold)


def run_prediction(model, dataset, opts):
    print("Starting prediction process...")
    prompts = dataset["prompt"].tolist()
    texts = dataset["text"].tolist()
    text_predictions = []

    start_time = time.time()
    for start in tqdm(range(0, len(texts), opts.batch_size), desc="Text predictions"):
        batch_texts = texts[start : start + opts.batch_size]
        try:
            batch_predictions = model(batch_texts)
            text_predictions.extend(
                calibrate_human_probability(
                    extract_human_probability(pred),
                    opts.calibration_threshold,
                )
                for pred in batch_predictions
            )
        except Exception as exc:
            print(f"Error processing batch {start}-{start + len(batch_texts)}: {str(exc)[:200]}")
            text_predictions.extend([0.5] * len(batch_texts))

    processing_time = time.time() - start_time
    print(f"Predictions completed in {processing_time:.2f} seconds")

    return {
        "predictions_data": {
            "prompt": prompts,
            "text_prediction": text_predictions,
        },
        "time": processing_time,
    }


def save_results(results, opts):
    os.makedirs(opts.result_path, exist_ok=True)
    output_file = os.path.join(opts.result_path, opts.your_team_name + ".xlsx")

    prediction_frame = pd.DataFrame(data=results["predictions_data"])
    time_frame = pd.DataFrame(
        data={
            "Data Volume": [len(prediction_frame)],
            "Time": [results["time"]],
        }
    )

    with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
        prediction_frame.to_excel(writer, sheet_name="predictions", index=False)
        time_frame.to_excel(writer, sheet_name="time", index=False)

    print(f"Results saved to {output_file}")


if __name__ == "__main__":
    opts = get_opts()
    dataset = get_dataset(opts)
    model = get_model(opts)
    results = run_prediction(model, dataset, opts)
    save_results(results, opts)
