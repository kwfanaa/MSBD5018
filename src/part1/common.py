from enum import IntEnum, StrEnum
from typing import cast, Self
import pandas as pd
from loguru import logger
from collections import Counter
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
)

MULTI_NIL_MATCHED_PATH = "data/multi_nli/dev_matched_sampled-1.jsonl"
MULTI_NIL_MISMATCHED_PATH = "data/multi_nli/dev_mismatched_sampled-1.jsonl"


class NliLabel(IntEnum):
    ENTAILMENT = 0
    NEUTRAL = 1
    CONTRADICTION = 2
    UNKNOWN = -1

    @classmethod
    def valid_labels(cls) -> list[Self]:
        return [lbl for lbl in cls if lbl != cls.UNKNOWN]

    @classmethod
    def id2label(cls) -> dict[int, str]:
        return {int(lbl): lbl.name.lower() for lbl in cls.valid_labels()}

    @classmethod
    def label2id(cls) -> dict[str, int]:
        return {lbl.name.lower(): int(lbl) for lbl in cls.valid_labels()}

    @classmethod
    def from_text(cls, content: str) -> Self:
        text = content.lower().strip()
        for label in cls.valid_labels():
            if label.name.lower() in text:
                return label
        return cls.UNKNOWN


class DatasetType(StrEnum):
    MATCHED = "matched"
    MISMATCHED = "mismatched"


def verbalize(content: str) -> NliLabel:
    text = content.lower().strip()
    for label in (NliLabel.ENTAILMENT, NliLabel.NEUTRAL, NliLabel.CONTRADICTION):
        if label.name.lower() in text:
            return label
    return NliLabel.UNKNOWN


def read_multi_nil(choice: DatasetType) -> pd.DataFrame:
    match choice:
        case DatasetType.MATCHED:
            return cast(pd.DataFrame, pd.read_json(MULTI_NIL_MATCHED_PATH, lines=True))
        case DatasetType.MISMATCHED:
            return cast(
                pd.DataFrame, pd.read_json(MULTI_NIL_MISMATCHED_PATH, lines=True)
            )
        case _:
            raise NotImplementedError(f"Unsupported DatasetType: {choice}")


def print_report(y_pred, y_true):
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    logger.info(
        f"True Distribution (0=Entailment, 1=Neutral, 2=Contradiction): {Counter(y_true)}"
    )
    logger.info(
        f"Prediction Distribution (0=Entailment, 1=Neutral, 2=Contradiction): {Counter(y_pred)}"
    )
    logger.info(f"Model metrics: {metrics}")
    logger.info("Confusion Matrix [[TN, FP], [FN, TP]]:")
    logger.info(confusion_matrix(y_true, y_pred, labels=[0, 1, 2]))
    logger.info("Classification Report:")
    logger.info(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1, 2],
            target_names=["Entailment (0)", "Neutral (1)", "Contradiction (2)"],
            digits=4,
            zero_division=0,
        )
    )
