from transformers import AutoModelForSequenceClassification


def test_load_deberta_v3_base():
    model = AutoModelForSequenceClassification.from_pretrained(
        "microsoft/deberta-v3-base", num_labels=3
    )
    assert model is not None
