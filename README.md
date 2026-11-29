# MSBD5018 Fall Individual Assignment (05037383)

This repository contains the individual assignment for **MSBD5018** (Student ID: `05037383`), covering Natural Language Processing (NLP) model training, inference, baseline evaluation, and language bias assessment.

## 📋 Prerequisites

* **Python**: `>= 3.13`
* **Package Manager**: [uv](https://github.com/astral-sh/uv)
* **Hardware Recommendation**: NVIDIA GPU with CUDA 12.8 support (configured via the `pytorch-cu128` index in `pyproject.toml`)

## 🚀 Installation & Setup

1. **Install `uv`** (if not already installed):
   <br><br>
   **macOS / Linux:**
   
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

   **Windows:**
   ```bash
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

2. **Sync project dependencies**:
   Run the following command in the root directory to automatically create a virtual environment and install all required dependencies (including PyTorch for CUDA 12.8):
   ```bash
   uv sync
   ```

3. **Environment Variables** (if applicable):
   Since this project includes packages like `openai` and `transformers`, ensure you have configured any necessary API keys or access tokens (e.g., `OPENAI_API_KEY` or `HF_TOKEN`) before running the scripts.

## 📂 Project Structure

The project is organized into three main modules:

```text
.
├── part1/              # Part 1: Gemma-3 12B inference & RoBERTa-base training/testing (Section 2.1)
│   ├── __init__.py
│   ├── common.py
│   ├── gemma.py
│   └── roberta.py
├── part2/              # Part 2: Baseline model & RoBERTa-base training (Section 2.2)
│   ├── __init__.py
│   ├── baseline.py
│   ├── common.py
│   └── roberta.py
├── part3/              # Part 3: Language bias evaluation (Section 3)
│   ├── __init__.py
│   ├── common.py
│   └── bias.py
├── tests/              # Test Cases
│   ├── test_gemma3_12b_result.py
│   ├── test_gpu.py
│   ├── test_loading_bert.py
│   ├── test_local_llm_api.py
│   └── test_reading_multi_nil.py
├── pyproject.toml      # Project configuration and CLI script definitions
└── README.md           # Project documentation
```

## 🛠️ Usage

Several CLI entry points are defined in `pyproject.toml`. You can execute them directly using `uv run <script_name>`:

### Part 1
* **Run Gemma-3 12B model inference**:
  ```bash
  uv run part1_gemma3_12b_runner -n 2500 -d matched
  ```
  -n is the number of rows to run (default: 2500) and -d is matched/mismatched dateset (default: matched)
  <br><br>

* **Train the RoBERTa-base model**:
  ```bash
  uv run part1_run_roberta_base_training -n 20 
  ```
  -n is the number of epoch (default: 20) 
  <br><br>
* **Test the RoBERTa-base model**:
  ```bash
  uv run part1_run_roberta_base_testing
  ```
* **Print the evaluation report for RoBERTa**:
  ```bash
  uv run part1_print_report_for_roberta
  ```

### Part 2
* **Run the baseline model**:
  ```bash
  uv run part2_run_baseline
  ```
* **Train the Part 2 RoBERTa-base model**:
  ```bash
  uv run part2_run_roberta_base_training -n 20
  ```
  -n is the number of epoch (default: 20) 
  <br>
### Part 3
* **Run language bias evaluation**:
  ```bash
  uv run part3_run_evaluate_model -m roberta-base -b gender
  ```
  -m the model to run (default: roberta-base) and -b bias-type is to run (default: gender)
  <br><br>
## 🧪 Development & Testing

This project uses `black` for code formatting and `pytest` for unit testing:

* **Format code**:
  ```bash
  uv run black .
  ```
* **Run tests**:
  ```bash
  uv run pytest
  ```