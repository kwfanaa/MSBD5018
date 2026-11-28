from transformers import AutoTokenizer
from transformers import AutoModelForSequenceClassification

MODEL = "microsoft/deberta-v3-base"

tokenizer = AutoTokenizer.from_pretrained(MODEL, use_fast=False)

model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=3)

print("loaded")
