import torch
from collections import Counter
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
)
from transformers import pipeline
from part2.common import (
    get_processed_wiki_bio_gpt3_data,
    WikiBioGPT3Columns,
    HallucinationLabel,
)
from loguru import logger

BASELINE_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"


def run_baseline():
    clf = pipeline(
        task="text-classification",
        model=BASELINE_MODEL,
        device_map="auto",
    )

    ds_filtered = get_processed_wiki_bio_gpt3_data()

    pairs = [
        {
            "text": p,
            "text_pair": h,
        }
        for p, h in zip(
            ds_filtered[WikiBioGPT3Columns.WIKI_BIO_TEXT],
            ds_filtered[WikiBioGPT3Columns.GPT3_SENTENCES],
        )
    ]
    y_true = list(ds_filtered["label"])

    outputs = clf(
        pairs,
        batch_size=32,
        truncation="only_first",
        max_length=512,
    )

    logger.info(f"Model label2id: {clf.model.config.label2id}")

    y_pred = [
        (
            int(HallucinationLabel.FACTUAL)
            if output["label"].strip().lower().startswith("entailment")
            else int(HallucinationLabel.NON_FACTUAL)
        )
        for output in outputs
    ]

    pos_label = int(HallucinationLabel.NON_FACTUAL)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(y_true, y_pred, pos_label=pos_label, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, pos_label=pos_label, zero_division=0)
        ),
        "f1": float(f1_score(y_true, y_pred, pos_label=pos_label, zero_division=0)),
    }
    logger.info(f"Class Distribution: {Counter(out["label"] for out in outputs)}")
    logger.info(f"True Distribution (0=Factual, 1=Non-Factual): {Counter(y_true)}")
    logger.info(
        f"Prediction Distribution (0=Factual, 1=Non-Factual): {Counter(y_pred)}"
    )
    logger.info(f"Model metrics: {metrics}")
    logger.info("Confusion Matrix [[TN, FP], [FN, TP]]:")
    logger.info(confusion_matrix(y_true, y_pred, labels=[0, 1]))
    logger.info("Classification Report:")
    logger.info(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["factual (0)", "non_factual (1)"],
            digits=4,
            zero_division=0,
        )
    )
