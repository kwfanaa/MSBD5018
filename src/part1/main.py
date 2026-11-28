from openai import OpenAI
from openai.types.chat.chat_completion import ChatCompletion
from pydantic import BaseModel, Field
from typing import cast
from pathlib import Path
from enum import IntEnum, StrEnum
import pandas as pd
import argparse
from tqdm import tqdm
from datetime import datetime
from loguru import logger
from concurrent.futures import (
    ThreadPoolExecutor,
    as_completed,
)

BASE_URL = "http://localhost:11434/v1"
API_KEY = "ollama"
MULTI_NIL_MATCHED_PATH = "data/multi_nli/dev_matched_sampled-1.jsonl"
MULTI_NIL_MISMATCHED_PATH = "data/multi_nli/dev_mismatched_sampled-1.jsonl"
MAX_WORKER = 4


class NliLabel(IntEnum):
    ENTAILMENT = 0
    NEUTRAL = 1
    CONTRADICTION = 2
    UNKNOWN = -1


class DatasetType(StrEnum):
    MATCHED = "matched"
    MISMATCHED = "mismatched"


class DecodingConfig(BaseModel):
    """
    Decoding hyperparameters for prompt-based NLI.
    """

    temperature: float | int = Field(
        default=0.0, ge=0.0, le=2.0, description="Sampling temperature"
    )

    top_p: float | int = Field(
        default=1.0, gt=0.0, le=1.0, description="Nucleus sampling threshold"
    )

    max_tokens: float | int = Field(
        default=5, gt=0, description="Maximum generated tokens"
    )

    seed: int = Field(default=42, description="Random seed for reproducibility")


def construct_query(premise, hypothesis):
    query = f"""
You are an expert in Natural Language Inference.

Given a premise and a hypothesis,
determine their relationship.

Possible labels:

- entailment
- neutral
- contradiction

Premise:
{premise}

Hypothesis:
{hypothesis}

Output only one label.
"""
    return query


def get_client(base_url: str, api_key: str) -> OpenAI:
    return OpenAI(base_url=base_url, api_key=api_key)


def call_local_api(
    client: OpenAI, query: str, model: str, config: DecodingConfig = DecodingConfig()
) -> ChatCompletion:
    return client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": query}],
        temperature=config.temperature,
        top_p=config.top_p,
        max_tokens=config.max_tokens,
    )


def verbalize(content: str) -> NliLabel:
    text = content.lower().strip()
    for label in NliLabel:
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
            raise NotImplementedError()


def get_gemma3_12b_result(dataset: DatasetType, num_rows: int) -> pd.DataFrame:
    client = get_client(BASE_URL, API_KEY)
    decode_config = DecodingConfig()
    multi_nil_df = read_multi_nil(dataset)
    model = "gemma3:12b"
    result = list()

    for idx, row in enumerate(multi_nil_df.head(num_rows).itertuples(), start=1):
        promptID = getattr(row, "promptID", None)
        genre = getattr(row, "genre", None)
        gold_label = getattr(row, "gold_label", None)
        sentence1 = getattr(row, "sentence1", None)
        sentence2 = getattr(row, "sentence2", None)
        logger.info(f"Running {idx} row, Gold label: {gold_label}")
        logger.info(f"sentence1: {sentence1}, sentence2: {sentence2}")
        query = construct_query(sentence1, sentence2)
        try:
            response = call_local_api(client, query, model, decode_config)
            response_content = response.choices[0].message.content
            response_verbalize = (
                verbalize(response_content) if response_content is not None else None
            )
            gold_label_verbalize = (
                verbalize(gold_label) if gold_label is not None else None
            )
            logger.info(
                f"Response: {response_content}, Verbalize: {response_verbalize}"
            )
            result.append(
                {
                    "promptID": promptID,
                    "genre": genre,
                    "gold_label": gold_label,
                    "gold_label_verbalize": gold_label_verbalize,
                    "sentence1": sentence1,
                    "sentence2": sentence2,
                    "response": response_content,
                    "response_verbalize": response_verbalize,
                }
            )
        except Exception as e:
            logger.error(e)
            continue

    return pd.DataFrame(result)


def gemma3_12b_runner():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-n",
        "--num-rows",
        type=int,
        default=100,
        help="number of rows to run",
    )
    parser.add_argument(
        "-d",
        "--dataset",
        type=DatasetType,
        choices=list(DatasetType),
        default=DatasetType.MATCHED,
        help="MultiNLI dataset to choose",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run in testing mode",
    )

    args = parser.parse_args()
    logger.info(
        f"Running {args.dataset}, {args.num_rows} rows, Mode is {'testing' if args.test else 'production'}"
    )

    result_df = get_gemma3_12b_result(args.dataset, args.num_rows)
    if args.test is False:
        output_dir = Path("result/gemma3_12b")
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = (
            output_dir
            / f"gemma3_12b_{args.dataset}_{datetime.today():%Y%m%d_%H%M%S}.xlsx"
        )
        logger.info(f"Saving result to {output_path}")
        result_df.to_excel(output_path, index=False)
