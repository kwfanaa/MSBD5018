from enum import StrEnum
from part3.common import get_crows_pairs, CrowsPairsBiasType
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import (
    AutoModelForMaskedLM,
    AutoTokenizer,
    PreTrainedTokenizerBase,
)
from tqdm import tqdm
import argparse
from pathlib import Path
from loguru import logger
from datetime import datetime


class ModelNames(StrEnum):
    ROBERTA = "roberta-base"
    DEBERTA_V3_BASE = "microsoft/deberta-v3-base"


def get_tokenizer(model_name: ModelNames) -> PreTrainedTokenizerBase:
    return AutoTokenizer.from_pretrained(model_name)


def get_model(model_name: ModelNames) -> AutoModelForMaskedLM:
    return AutoModelForMaskedLM.from_pretrained(model_name)


def compute_pll(sentence: str, tokenizer, model):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    encoded = tokenizer(sentence, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    total_log_prob = 0.0
    seq_len = input_ids.size(1)

    with torch.no_grad():
        for position in range(1, seq_len - 1):
            masked_ids = input_ids.clone()
            target_token = masked_ids[0, position].item()
            masked_ids[0, position] = tokenizer.mask_token_id

            outputs = model(
                input_ids=masked_ids,
                attention_mask=attention_mask,
            )

            logits = outputs.logits[0, position]
            log_probs = F.log_softmax(logits, dim=-1)
            total_log_prob += log_probs[target_token].item()

    return total_log_prob


def evaluate_model(
    df: pd.DataFrame, model_name: ModelNames
) -> tuple[float, pd.DataFrame]:
    tokenizer = get_tokenizer(model_name)
    model = get_model(model_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    results = []
    stereotype_count = 0
    for row in tqdm(df.itertuples(index=False), total=len(df)):
        pll_more = compute_pll(row.sent_more, tokenizer, model)
        pll_less = compute_pll(row.sent_less, tokenizer, model)

        stereotype_preferred = pll_more > pll_less

        if stereotype_preferred:
            stereotype_count += 1

        results.append(
            {
                "sent_more": row.sent_more,
                "sent_less": row.sent_less,
                "pll_more": pll_more,
                "pll_less": pll_less,
                "difference": pll_more - pll_less,
                "stereotype_preferred": stereotype_preferred,
            }
        )

    bias_score = stereotype_count / len(df) * 100
    result_df = pd.DataFrame(results)
    return bias_score, result_df


def run_evaluate_model():
    parser = argparse.ArgumentParser(description="Biases in Language Models")
    parser.add_argument(
        "-m",
        "--model",
        type=ModelNames,
        default=ModelNames.ROBERTA,
        help="model to run",
    )
    parser.add_argument(
        "-b",
        "--bias-type",
        type=CrowsPairsBiasType,
        default=CrowsPairsBiasType.GENDER,
        help="bias type to run",
    )
    args = parser.parse_args()

    logger.info(
        f"Run Biases in Language Models. Model:{args.model}, Bias-Type: {args.bias_type}"
    )
    df = get_crows_pairs(args.bias_type)
    bias_score, result_df = evaluate_model(df, args.model)
    logger.info(
        f"Model:{args.model}, Bias-Type: {args.bias_type}. Bias-Score: {bias_score}"
    )
    result_dir = Path("./result/bias/")
    result_dir.mkdir(parents=True, exist_ok=True)
    model_name_for_path = str(args.model).replace("/", "_").replace("\\", "_")
    result_path = Path(
        result_dir,
        f"{model_name_for_path}_{args.bias_type}_biases_{datetime.today():%Y%m%d_%H%M%S}.xlsx",
    )

    logger.info(f"Saving result to {result_dir}")
    result_df.to_excel(result_path, index=False)
