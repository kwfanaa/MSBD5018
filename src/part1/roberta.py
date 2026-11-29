import numpy as np
from pathlib import Path
from datetime import datetime
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    PreTrainedTokenizerBase,
)
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from datasets import Dataset
import pandas as pd
from sklearn.model_selection import train_test_split
from part1.common import NliLabel, DatasetType, read_multi_nil, print_report
from loguru import logger
import argparse

MODEL_NAME = "roberta-base"
tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(MODEL_NAME)


def get_training_args(num_train_epochs):
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16 = torch.cuda.is_available() and not use_bf16

    return TrainingArguments(
        output_dir="./roberta-base-nli",
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=3,
        learning_rate=1e-5,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=64,
        num_train_epochs=num_train_epochs,
        weight_decay=0.01,
        warmup_steps=5,
        bf16=use_bf16,
        fp16=use_fp16,
        optim="adamw_torch",
        dataloader_pin_memory=True,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_steps=20,
        report_to="none",
    )


def tokenize_pair(batch):
    return tokenizer(
        batch["sentence1"],
        batch["sentence2"],
        truncation=True,
        max_length=512,
    )


def prepare_training_data(
    test_size: float | int = 0.2, random_state: int = 55
) -> tuple[Dataset, Dataset]:
    matched_df = read_multi_nil(DatasetType.MATCHED)
    matched_df["sentence1"] = matched_df["sentence1"].fillna("").astype(str).str.strip()
    matched_df["sentence2"] = matched_df["sentence2"].fillna("").astype(str).str.strip()
    matched_df["label"] = matched_df["gold_label"].map(NliLabel.from_text).astype(int)
    training_data = matched_df.loc[
        matched_df["label"] != NliLabel.UNKNOWN, ["sentence1", "sentence2", "label"]
    ]
    train_df, val_df = train_test_split(
        training_data,
        test_size=test_size,
        random_state=random_state,
        stratify=training_data["label"],
    )
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)

    train_ds = Dataset.from_pandas(train_df).map(
        tokenize_pair,
        batched=True,
        remove_columns=["sentence1", "sentence2"],
    )
    val_ds = Dataset.from_pandas(val_df).map(
        tokenize_pair,
        batched=True,
        remove_columns=["sentence1", "sentence2"],
    )
    return train_ds, val_ds


def prepare_test_data() -> Dataset:
    mismatched_df = read_multi_nil(DatasetType.MISMATCHED)
    mismatched_df["sentence1"] = (
        mismatched_df["sentence1"].fillna("").astype(str).str.strip()
    )
    mismatched_df["sentence2"] = (
        mismatched_df["sentence2"].fillna("").astype(str).str.strip()
    )
    mismatched_df["label"] = (
        mismatched_df["gold_label"].map(NliLabel.from_text).astype(int)
    )
    test_df = mismatched_df.loc[
        mismatched_df["label"] != NliLabel.UNKNOWN, ["sentence1", "sentence2", "label"]
    ]
    test_df = test_df.reset_index(drop=True)
    test_ds = Dataset.from_pandas(test_df).map(
        tokenize_pair,
        batched=True,
        remove_columns=["sentence1", "sentence2"],
    )
    return test_ds


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(
            precision_score(labels, preds, average="macro", zero_division=0)
        ),
        "recall": float(recall_score(labels, preds, average="macro", zero_division=0)),
        "f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
    }


def train_roberta_base(model_path: str, num_train_epochs: int = 20):
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        num_labels=len(NliLabel.valid_labels()),
        id2label=NliLabel.id2label(),
        label2id=NliLabel.label2id(),
    )

    training_args = get_training_args(num_train_epochs)
    train_ds, val_ds = prepare_training_data()

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )
    trainer.train()
    logger.info("Training Done!")

    model.eval()
    logger.info(f"Evaluation Training: {trainer.evaluate(eval_dataset=train_ds)}")
    logger.info(f"Evaluation Validation: {trainer.evaluate(eval_dataset=val_ds)}")
    logger.info(f"Best checkpoint: {trainer.state.best_model_checkpoint}")
    logger.info(f"Best accuracy: {trainer.state.best_metric}")
    save_dir = "./best-roberta-nli"
    logger.info("Saving best model")
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)

    logger.info("Saving testing and validation sets result")

    train_df = train_ds.to_pandas()
    train_df["sentence"] = tokenizer.batch_decode(
        train_df["input_ids"].tolist(), skip_special_tokens=True
    )
    train_df["predicted_label"] = np.argmax(
        trainer.predict(train_ds).predictions, axis=-1
    )

    val_df = val_ds.to_pandas()
    val_df["sentence"] = tokenizer.batch_decode(
        val_df["input_ids"].tolist(), skip_special_tokens=True
    )
    val_df["predicted_label"] = np.argmax(trainer.predict(val_ds).predictions, axis=-1)

    result_dir = Path("result/roberta_base_nli")
    result_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Saving result to {result_dir}")
    train_df_path = Path(result_dir, f"train_df_{datetime.today():%Y%m%d_%H%M%S}.xlsx")
    train_df.to_excel(train_df_path, index=False)
    val_df_path = Path(result_dir, f"val_df_{datetime.today():%Y%m%d_%H%M%S}.xlsx")
    val_df.to_excel(val_df_path, index=False)


def test_roberta_base(model_path: str):
    eval_args = TrainingArguments(
        per_device_eval_batch_size=64,
        report_to="none",
    )
    test_ds = prepare_test_data()

    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
    )
    model.eval()

    eval_trainer = Trainer(
        model=model,
        args=eval_args,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    logger.info(
        f"Evaluate Mismatched Dataset: {eval_trainer.evaluate(eval_dataset=test_ds)}"
    )

    test_df = test_ds.to_pandas()
    test_df["sentence"] = tokenizer.batch_decode(test_df["input_ids"].tolist())
    test_df["predicted_label"] = np.argmax(
        eval_trainer.predict(test_ds).predictions, axis=-1
    )

    result_dir = Path("result/roberta_base_nli")
    result_dir.mkdir(parents=True, exist_ok=True)
    result_path = Path(result_dir, f"mismatched_{datetime.today():%Y%m%d_%H%M%S}.xlsx")
    logger.info(f"Saving result to {result_dir}")
    test_df.to_excel(result_path, index=False)


def run_roberta_base_training():
    parser = argparse.ArgumentParser(description="Train Roberta-Base")
    parser.add_argument(
        "-n",
        "--num-train-epochs",
        type=int,
        default=20,
        help="number of training epochs",
    )
    parser.add_argument(
        "-r",
        "--resume-from",
        type=Path,
        default=None,
        help="path to resume training",
    )

    args = parser.parse_args()
    if args.resume_from is None:
        resume_from = MODEL_NAME
    else:
        resume_from = str(args.resume_from) if args.resume_from.exists() else MODEL_NAME

    train_roberta_base(model_path=resume_from, num_train_epochs=args.num_train_epochs)


def run_roberta_base_testing():
    parser = argparse.ArgumentParser(description="Test Roberta-Base")
    parser.add_argument(
        "-m",
        "--model-path",
        type=Path,
        help="path of trained model",
    )
    args = parser.parse_args()
    test_roberta_base(str(args.model_path))


def print_report_for_roberta():
    parser = argparse.ArgumentParser(description="Report for Roberta-Base NLI")
    parser.add_argument(
        "-p",
        "--path",
        type=Path,
        help="path of trained model",
    )
    args = parser.parse_args()
    df = pd.read_excel(args.path)
    y_true = df["label"]
    y_pred = df["predicted_label"]
    print_report(y_pred=y_pred, y_true=y_true)
