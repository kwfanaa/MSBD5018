from transformers import pipeline
from part2.common import (
    get_processed_wiki_bio_gpt3_data,
    WikiBioGPT3Columns,
    HallucinationLabel,
    print_report,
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

    print_report(y_pred=y_pred, y_true=y_true)
