from datasets import load_dataset
from enum import IntEnum, StrEnum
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


class WikiBioGPT3Columns(StrEnum):
    WIKI_BIO_TEXT = "wiki_bio_text"
    GPT3_SENTENCES = "gpt3_sentences"
    ANNOTATION = "annotation"


class AnnotationType(StrEnum):
    MAJOR_INACCURATE = "major_inaccurate"
    MINOR_INACCURATE = "minor_inaccurate"
    ACCURATE = "accurate"


class HallucinationLabel(IntEnum):
    FACTUAL = 0
    NON_FACTUAL = 1
    UNKNOWN = -1

    @classmethod
    def valid_labels(cls) -> list["HallucinationLabel"]:
        return [lbl for lbl in cls if lbl != cls.UNKNOWN]

    @classmethod
    def id2label(cls) -> dict[int, str]:
        return {int(lbl): lbl.name.lower() for lbl in cls.valid_labels()}

    @classmethod
    def label2id(cls) -> dict[str, int]:
        return {lbl.name.lower(): int(lbl) for lbl in cls.valid_labels()}


def get_wiki_bio_gpt3_hallucination():
    return load_dataset("potsawee/wiki_bio_gpt3_hallucination")


def get_binary_label(label: str) -> HallucinationLabel:
    match label:
        case AnnotationType.ACCURATE:
            return HallucinationLabel.FACTUAL
        case AnnotationType.MINOR_INACCURATE:
            return HallucinationLabel.NON_FACTUAL
        case AnnotationType.MAJOR_INACCURATE:
            return HallucinationLabel.NON_FACTUAL
        case _:
            return HallucinationLabel.UNKNOWN


def expand_sentences(batch):
    out_wiki = []
    out_sent = []
    out_label = []

    for wiki_text, sentences, annotations in zip(
        batch[str(WikiBioGPT3Columns.WIKI_BIO_TEXT)],
        batch[str(WikiBioGPT3Columns.GPT3_SENTENCES)],
        batch[str(WikiBioGPT3Columns.ANNOTATION)],
    ):
        for sentence, annotation in zip(sentences, annotations):
            out_wiki.append(str(wiki_text).strip())
            out_sent.append(str(sentence).strip())
            out_label.append(get_binary_label(annotation))

    return {
        str(WikiBioGPT3Columns.WIKI_BIO_TEXT): out_wiki,
        str(WikiBioGPT3Columns.GPT3_SENTENCES): out_sent,
        "label": out_label,
    }


def get_processed_wiki_bio_gpt3_data():
    ds = get_wiki_bio_gpt3_hallucination()
    ds_eval = ds.get("evaluation")
    ds_expanded = ds_eval.map(
        expand_sentences,
        batched=True,
        remove_columns=ds_eval.column_names,
    )
    ds_filtered = ds_expanded.filter(
        lambda row: row["label"] in HallucinationLabel.id2label().keys()
    )
    return ds_filtered


def print_report(y_pred, y_true):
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
    logger.info(f"Class Distribution: {Counter(list(y_pred) + list(y_true))}")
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
