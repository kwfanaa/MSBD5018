from openai import OpenAI
from openai.types.chat.chat_completion import ChatCompletion
from pydantic import BaseModel, Field
from pathlib import Path
import pandas as pd
import argparse
from tqdm import tqdm
from datetime import datetime
from loguru import logger
from concurrent.futures import (
    ThreadPoolExecutor,
    as_completed,
)
from part1.common import DatasetType, read_multi_nil, verbalize

BASE_URL = "http://localhost:11434/v1"
API_KEY = "ollama"
MAX_WORKER = 4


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


def _process_row(
    client: OpenAI, model: str, decode_config: DecodingConfig, row: dict
) -> dict:
    promptID = row.get("promptID", None)
    genre = row.get("genre", None)
    gold_label = row.get("gold_label", None)
    gold_label_verbalize = verbalize(gold_label) if type(gold_label) is str else None
    sentence1 = row.get("sentence1", None)
    sentence2 = row.get("sentence2", None)
    error = None
    query = construct_query(sentence1, sentence2)

    try:
        response = call_local_api(client, query, model, decode_config)
        response_content = response.choices[0].message.content
        response_verbalize = (
            verbalize(response_content) if response_content is not None else None
        )
    except Exception as e:
        logger.exception(f"promptID={promptID}")
        error = str(e)
        response_content = None
        response_verbalize = None

    return {
        "promptID": promptID,
        "genre": genre,
        "gold_label": gold_label,
        "gold_label_verbalize": gold_label_verbalize,
        "sentence1": sentence1,
        "sentence2": sentence2,
        "response": response_content,
        "response_verbalize": response_verbalize,
        "error": error,
    }


def get_gemma3_12b_result(dataset: DatasetType, num_rows: int) -> pd.DataFrame:
    client = get_client(BASE_URL, API_KEY)
    decode_config = DecodingConfig()
    multi_nil_df = read_multi_nil(dataset)
    model = "gemma3:12b"
    results = list()
    rows = multi_nil_df.head(num_rows).to_dict("records")

    with ThreadPoolExecutor(max_workers=MAX_WORKER) as executor:
        futures = [
            executor.submit(
                _process_row,
                client=client,
                model=model,
                decode_config=decode_config,
                row=row,
            )
            for row in rows
        ]

        for future in tqdm(
            as_completed(futures),
            total=len(futures),
            desc=f"{dataset}",
        ):
            results.append(future.result())

    return pd.DataFrame(results)


def gemma3_12b_runner():
    parser = argparse.ArgumentParser("Run Gemma3-12b NLI")
    parser.add_argument(
        "-n",
        "--num-rows",
        type=int,
        default=2500,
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
    args.num_rows = min(args.num_rows, 2500)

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
