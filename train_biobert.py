import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)


DEFAULT_MODEL = "dmis-lab/biobert-v1.1"
CLASS_NAMES = ["credible", "misleading", "false"]


class MedicalTextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.encodings = tokenizer(
            list(texts),
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        item = {key: value[index] for key, value in self.encodings.items()}
        item["labels"] = self.labels[index]
        return item


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune BioBERT for credible, misleading, and false medical text."
    )
    parser.add_argument("--data", default="data/processed/medical_dataset.csv")
    parser.add_argument("--model-name", default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", default="models/biobert_final")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_data(data_path, max_samples):
    frame = pd.read_csv(data_path)
    frame = frame.dropna(subset=["text", "label"])
    frame["text"] = frame["text"].astype(str).str.strip()
    frame["label"] = frame["label"].astype(str).str.lower().str.strip()
    frame = frame[
        frame["label"].isin(CLASS_NAMES)
        & (frame["text"].str.len() > 20)
    ]

    if max_samples > 0 and len(frame) > max_samples:
        frame = (
            frame.groupby("label", group_keys=False)
            .apply(
                lambda group: group.sample(
                    n=min(len(group), max_samples // len(CLASS_NAMES)),
                    random_state=42,
                )
            )
            .reset_index(drop=True)
        )

    if len(frame) < 3:
        raise ValueError("The dataset must contain at least three valid medical text rows.")
    return frame


def split_data(frame, seed):
    label_to_id = {label: index for index, label in enumerate(CLASS_NAMES)}
    texts = frame["text"].tolist()
    labels = [label_to_id[label] for label in frame["label"]]

    train_texts, temp_texts, train_labels, temp_labels = train_test_split(
        texts,
        labels,
        test_size=0.30,
        random_state=seed,
        stratify=labels,
    )
    val_texts, test_texts, val_labels, test_labels = train_test_split(
        temp_texts,
        temp_labels,
        test_size=0.50,
        random_state=seed,
        stratify=temp_labels,
    )
    return (
        (train_texts, train_labels),
        (val_texts, val_labels),
        (test_texts, test_labels),
    )


def compute_metrics(predictions):
    logits, labels = predictions
    predicted_labels = np.argmax(logits, axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        predicted_labels,
        average="macro",
        zero_division=0,
    )
    return {
        "accuracy": accuracy_score(labels, predicted_labels),
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
    }


def plot_training_history(log_history):
    rows = [row for row in log_history if "loss" in row or "eval_loss" in row]
    train_loss = [row["loss"] for row in rows if "loss" in row and "eval_loss" not in row]
    eval_loss = [row["eval_loss"] for row in rows if "eval_loss" in row]
    train_accuracy = [
        row["accuracy"] for row in rows if "accuracy" in row and "eval_accuracy" not in row
    ]
    eval_accuracy = [row["eval_accuracy"] for row in rows if "eval_accuracy" in row]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(train_loss, label="Training")
    axes[0].plot(eval_loss, label="Validation")
    axes[0].set_title("BioBERT Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(train_accuracy, label="Training")
    axes[1].plot(eval_accuracy, label="Validation")
    axes[1].set_title("BioBERT Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("models/biobert_training_history.png", dpi=150)
    plt.close(fig)


def plot_confusion_matrix(labels, predictions):
    matrix = confusion_matrix(labels, predictions, labels=range(len(CLASS_NAMES)))
    fig, axis = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=axis,
    )
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Actual")
    axis.set_title("BioBERT Confusion Matrix")
    plt.tight_layout()
    plt.savefig("models/biobert_confusion_matrix.png", dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    os.makedirs("models", exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    frame = load_data(args.data, args.max_samples)
    train_split, val_split, test_split = split_data(frame, args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(CLASS_NAMES),
    )

    train_dataset = MedicalTextDataset(
        train_split[0], train_split[1], tokenizer, args.max_length
    )
    val_dataset = MedicalTextDataset(
        val_split[0], val_split[1], tokenizer, args.max_length
    )
    test_dataset = MedicalTextDataset(
        test_split[0], test_split[1], tokenizer, args.max_length
    )

    training_args_options = {
        "output_dir": "models/biobert_checkpoints",
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": 0.01,
        "save_strategy": "epoch",
        "load_best_model_at_end": True,
        "metric_for_best_model": "f1_macro",
        "greater_is_better": True,
        "logging_strategy": "epoch",
        "report_to": "none",
        "seed": args.seed,
    }
    try:
        training_args = TrainingArguments(
            eval_strategy="epoch",
            **training_args_options,
        )
    except TypeError:
        training_args = TrainingArguments(
            evaluation_strategy="epoch",
            **training_args_options,
        )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    predictions = trainer.predict(test_dataset)
    predicted_labels = np.argmax(predictions.predictions, axis=-1)
    true_labels = predictions.label_ids
    metrics = compute_metrics((predictions.predictions, true_labels))
    weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
        true_labels,
        predicted_labels,
        average="weighted",
        zero_division=0,
    )
    metrics.update(
        {
            "precision_weighted": float(weighted_precision),
            "recall_weighted": float(weighted_recall),
            "f1_weighted": float(weighted_f1),
            "confusion_matrix": confusion_matrix(
                true_labels,
                predicted_labels,
                labels=range(len(CLASS_NAMES)),
            ).tolist(),
            "classification_report": classification_report(
                true_labels,
                predicted_labels,
                target_names=CLASS_NAMES,
                zero_division=0,
                output_dict=True,
            ),
            "base_model": args.model_name,
            "class_names": CLASS_NAMES,
            "test_samples": len(test_labels),
        }
    )
    metrics["f1_macro"] = float(f1_score(
        true_labels,
        predicted_labels,
        average="macro",
        zero_division=0,
    ))

    with open("models/biobert_metrics.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    plot_training_history(trainer.state.log_history)
    plot_confusion_matrix(true_labels, predicted_labels)

    print(json.dumps(metrics, indent=2))
    print(f"Saved BioBERT model to {args.output_dir}")


if __name__ == "__main__":
    main()
