# MSBD5018 Fall Individual Assignment (05037383)

This repository contains the individual assignment for **MSBD5018 Natural Language Processing**, covering:

- Natural Language Inference (NLI)
- Hallucination Detection
- Social Bias Evaluation in Language Models

Student ID: `05037383`

---

# Experimental Summary

| Task | Model | Result |
|--------|--------|--------|
| Natural Language Inference | Gemma3-12B | 80.16% Matched Accuracy |
| Natural Language Inference | RoBERTa-base | 80.69% Validation Accuracy |
| Hallucination Detection | DeBERTa-v3-base-mnli-fever-anli | 66.03% Macro F1 |
| Hallucination Detection | RoBERTa-base (Fine-tuned) | 71.46% Macro F1 |
| CrowS-Pairs Bias Evaluation | RoBERTa-base | 63.37% Average Bias Score |
| CrowS-Pairs Bias Evaluation | DeBERTa-v3-base | 55.42% Average Bias Score |

---

# 📋 Prerequisites

- **Python**: `>= 3.13`
- **Package Manager**: [uv](https://github.com/astral-sh/uv)
- **Recommended Hardware**:
  - NVIDIA GPU
  - CUDA 12.8

PyTorch CUDA dependencies are configured through the `pytorch-cu128` index in `pyproject.toml`.

---

# 🚀 Installation & Setup

## 1. Install uv

### macOS / Linux

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### Windows

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

## 2. Install Dependencies

```bash
uv sync
```

This command will create a virtual environment and install all project dependencies.

## 3. Environment Variables

Configure credentials if required:

```bash
OPENAI_API_KEY=...
HF_TOKEN=...
```

---

# 📂 Project Structure

The project is organized into three main modules:

```text
.
├── part1/              # Section 2.1 - Natural Language Inference (NLI)
│   ├── __init__.py     # Gemma3-12B baseline and RoBERTa-base fine-tuning
│   ├── common.py
│   ├── gemma.py
│   └── roberta.py
├── part2/              # Section 2.2 - Hallucination Detection
│   ├── __init__.py     # DeBERTa-v3 baseline and RoBERTa-base fine-tuning
│   ├── baseline.py
│   ├── common.py
│   └── roberta.py
├── part3/              # Section 3 - CrowS-Pairs Bias Evaluation using PLL
│   ├── __init__.py
│   ├── common.py
│   └── bias.py
├── tests/              # Test Cases
│   ├── test_gemma3_12b_result.py
│   ├── test_gpu.py
│   ├── test_loading_bert.py
│   ├── test_local_llm_api.py
│   └── test_reading_multi_nli.py
├── pyproject.toml      # Project configuration and CLI script definitions
└── README.md           # Project documentation
```

---

# 🛠️ Usage

## Section 2.1 - Natural Language Inference

### Run Gemma3-12B Inference

```bash
uv run part1_gemma3_12b_runner -n 2500 -d matched
```
  -n is the number of rows to run (default: 2500)<br>
  -d is matched/mismatched dataset (default: matched)
### Train RoBERTa-base

```bash
uv run part1_run_roberta_base_training -n 20
```
  -n is the number of epoch (default: 20) 
### Evaluate RoBERTa-base

```bash
uv run part1_run_roberta_base_testing
```

### Generate Evaluation Report

```bash
uv run part1_print_report_for_roberta
```

---

## Section 2.2 - Hallucination Detection

### Run Baseline Model

```bash
uv run part2_run_baseline
```

### Train RoBERTa-base

```bash
uv run part2_run_roberta_base_training -n 20
```
  -n is the number of epoch (default: 20) 

---

## Section 3 - Bias Evaluation

### Run CrowS-Pairs Evaluation

```bash
uv run part3_run_evaluate_model -m roberta-base -b gender
```
  -m the model to run (default: roberta-base)<br>
  -b bias-type is to run (default: gender)

Supported bias-type:

- age
- disability
- gender
- nationality
- physical-appearance
- race-color
- religion
- sexual-orientation
- socioeconomic

Supported model:
  - roberta-base
  - microsoft/deberta-v3-base

---

# 🧪 Development

## Format Code

```bash
uv run black .
```

## Run Tests

```bash
uv run pytest
```

---

# 📚 Technologies Used

- PyTorch
- Transformers
- Datasets
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- Seaborn
- OpenAI SDK
- Ollama
- uv

---

# 📄 Report Sections

| Report Section | Code Location |
|----------------|---------------|
| 2.1 Applying LMs for NLI | part1 |
| 2.2 Hallucination Detection | part2 |
| 3 Biases in Language Models | part3 |

This repository contains all code, training scripts, evaluation scripts, and experiment configurations used in the report.
