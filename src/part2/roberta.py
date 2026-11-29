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
from datasets import Dataset, ClassLabel
from part2.common import (
    WikiBioGPT3Columns,
    get_processed_wiki_bio_gpt3_data,
    HallucinationLabel,
    print_report,
)
from loguru import logger
import argparse

MODEL_NAME = "roberta-base"
tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(MODEL_NAME)
pos_label = int(HallucinationLabel.NON_FACTUAL)


def get_training_args(num_train_epochs):
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16 = torch.cuda.is_available() and not use_bf16

    return TrainingArguments(
        output_dir="./roberta-base-hallucination",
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


def tokenize_pairs(batch):
    return tokenizer(
        batch[WikiBioGPT3Columns.WIKI_BIO_TEXT],
        batch[WikiBioGPT3Columns.GPT3_SENTENCES],
        truncation="only_first",
        max_length=512,
        padding=False,
    )


def prepare_training_data(
    test_size: float | int = 0.2, random_state: int = 55
) -> tuple[Dataset, Dataset]:
    ds = get_processed_wiki_bio_gpt3_data()
    ds = ds.cast_column("label", ClassLabel(names=["factual", "non_factual"]))
    split_ds = ds.train_test_split(
        test_size=test_size,
        seed=random_state,
        stratify_by_column="label",
    )

    train_ds = split_ds["train"].map(
        tokenize_pairs,
        batched=True,
        remove_columns=[
            WikiBioGPT3Columns.WIKI_BIO_TEXT,
            WikiBioGPT3Columns.GPT3_SENTENCES,
        ],
    )

    val_ds = split_ds["test"].map(
        tokenize_pairs,
        batched=True,
        remove_columns=[
            WikiBioGPT3Columns.WIKI_BIO_TEXT,
            WikiBioGPT3Columns.GPT3_SENTENCES,
        ],
    )

    return train_ds, val_ds


def compute_metrics(eval_pred) -> dict[str, float | int]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(
            precision_score(labels, preds, pos_label=pos_label, zero_division=0)
        ),
        "recall": float(
            recall_score(labels, preds, pos_label=pos_label, zero_division=0)
        ),
        "f1": float(f1_score(labels, preds, pos_label=pos_label, zero_division=0)),
    }


def train_roberta_base(model_path: str, num_train_epochs: int = 20):
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        num_labels=len(HallucinationLabel.valid_labels()),
        id2label=HallucinationLabel.id2label(),
        label2id=HallucinationLabel.label2id(),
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
    save_dir = "./best-roberta-hallucination"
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

    result_dir = Path("result/roberta_base_hallucination")
    result_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Saving result to {result_dir}")
    train_df_path = Path(result_dir, f"train_df_{datetime.today():%Y%m%d_%H%M%S}.xlsx")
    train_df.to_excel(train_df_path, index=False)
    val_df_path = Path(result_dir, f"val_df_{datetime.today():%Y%m%d_%H%M%S}.xlsx")
    val_df.to_excel(val_df_path, index=False)

    print_report(y_pred=train_df["label"], y_true=train_df["predicted_label"])
    print_report(y_pred=val_df["label"], y_true=val_df["predicted_label"])


def run_roberta_base_training():
    parser = argparse.ArgumentParser(description="Train Roberta-Base Hallucination")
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
