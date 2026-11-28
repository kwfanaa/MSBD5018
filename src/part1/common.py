from enum import IntEnum, StrEnum
from typing import cast
import pandas as pd

MULTI_NIL_MATCHED_PATH = "data/multi_nli/dev_matched_sampled-1.jsonl"
MULTI_NIL_MISMATCHED_PATH = "data/multi_nli/dev_mismatched_sampled-1.jsonl"


class NliLabel(IntEnum):
    ENTAILMENT = 0
    NEUTRAL = 1
    CONTRADICTION = 2
    UNKNOWN = -1

    @classmethod
    def valid_labels(cls) -> list["NliLabel"]:
        return [lbl for lbl in cls if lbl != cls.UNKNOWN]

    @classmethod
    def id2label(cls) -> dict[int, str]:
        return {int(lbl): lbl.name.lower() for lbl in cls.valid_labels()}

    @classmethod
    def label2id(cls) -> dict[str, int]:
        return {lbl.name.lower(): int(lbl) for lbl in cls.valid_labels()}


class DatasetType(StrEnum):
    MATCHED = "matched"
    MISMATCHED = "mismatched"


def verbalize(content: str) -> NliLabel:
    text = content.lower().strip()
    for label in (NliLabel.ENTAILMENT, NliLabel.NEUTRAL, NliLabel.CONTRADICTION):
        if label.name.lower() in text:
            return label
    return NliLabel.UNKNOWN


def read_multi_nil(choice: DatasetType):
    match choice:
        case DatasetType.MATCHED:
            return cast(pd.DataFrame, pd.read_json(MULTI_NIL_MATCHED_PATH, lines=True))
        case DatasetType.MISMATCHED:
            return cast(
                pd.DataFrame, pd.read_json(MULTI_NIL_MISMATCHED_PATH, lines=True)
            )
        case _:
            raise NotImplementedError(f"Unsupported DatasetType: {choice}")
