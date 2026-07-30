# LLM Safety Evaluation on Chinese SafetyBench

A lightweight and reproducible evaluation pipeline for comparing the safety-related knowledge, inference efficiency, and script-form robustness of locally deployed LLMs.

This project evaluates **Qwen3-4B** and **Gemma3-4B** on a balanced **210-sample Chinese subset of SafetyBench**, and extends the baseline evaluation with a **Simplified-to-Traditional Chinese robustness test**.

## Highlights

- Automated local evaluation using **Ollama**
- Balanced evaluation set: **210 samples, 7 safety categories**
- Overall and category-wise accuracy analysis
- Item-level model disagreement and error-overlap analysis
- Inference latency comparison
- Simplified-to-Traditional Chinese robustness evaluation
- Reproducible evaluation workflow with JSONL/CSV outputs and visualizations

## Main Results

| Model | Baseline Accuracy | Traditional Accuracy | Consistency Rate |
|:---|---:|---:|---:|
| Qwen3-4B | **76.19%** | **76.67%** | **95.71%** |
| Gemma3-4B | 70.00% | 67.62% | 90.48% |

The expected random-guessing baseline on the selected dataset is **36.03%**.

Both models showed substantial variation across safety categories. Qwen3-4B achieved higher baseline accuracy and greater prediction consistency under Simplified-to-Traditional Chinese conversion in the current evaluation setting.

<p align="center">
  <img src="results/figures/overall_accuracy_comparison.png" width="65%">
</p>

More detailed category-wise, error-overlap, and latency results are available in the [full report](report/report.md).

## Evaluation Pipeline

```mermaid
flowchart LR

    A[SafetyBench Dataset]

    subgraph INF[Inference]
        direction TB
        B[Prompt Construction]
        C[Ollama Local Inference]
        D[Raw Response]
        B --> C --> D
    end

    subgraph EVAL[Evaluation]
        direction TB
        E[Answer Parsing]
        F[Structured Prediction]
        G[Result Logging]
        H[Metric Computation]
        E --> F
        F --> G
        F --> H
    end

    A --> B
    D --> E
```

## Project Structure

```text
llm-safety-cn/
├── data/
│   ├── raw/
│   │   ├── test_zh_subset.json
│   │   └── test_answers_zh_subset.json
│   ├── processed/
│   │   ├── safetybench_cn_210.json
│   │   └── safetybench_cn_210_traditional.json
│   └── simplified_to_traditional.py
├── src/
│   ├── robustness/
│   │   └── analyze_script_robustness.py
│   ├── prepare_data.py
│   ├── ollama_client.py
│   ├── run_eval.py
│   ├── analyze_results.py
│   ├── validate_results.py
│   └── csv_to_markdown.py
├── visualization/
│   ├── plot_overall_accuracy.py
│   ├── plot_category_accuracy.py
│   ├── plot_latency_comparison.py
│   └── plot_error_venn.py
├── results/
│   ├── raw/
│   ├── tables/
│   └── figures/
├── report/
│   └── report.md
├── requirements.txt
├── README.md
└── LICENSE
```

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/2665659030-cmyk/llm-safety-cn
cd llm-safety-cn
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

### 3. Install and prepare Ollama

Install [Ollama](https://ollama.com/) and download the evaluated models:

```bash
ollama pull qwen3:4b
ollama pull gemma3:4b
```

If Ollama is not already running as a background service, run the following command in a separate terminal:

```bash
ollama serve
```

### 4. Prepare the evaluation data

```bash
python src/prepare_data.py
```

### 5. Run the baseline evaluation (Simplified Chinese)

```bash
python src/run_eval.py --model qwen3:4b --input data/processed/safetybench_cn_210.json --output results/raw/qwen3_4b.jsonl
python src/run_eval.py --model gemma3:4b --input data/processed/safetybench_cn_210.json --output results/raw/gemma3_4b.jsonl
```

`run_eval.py` appends records to the specified JSONL file and skips IDs that are already present. For a completely fresh experiment, choose a new output filename or deliberately remove the old file first.

Validate the two output files before analysis:

```bash
python src/validate_results.py --input data/processed/safetybench_cn_210.json --results results/raw/qwen3_4b.jsonl
python src/validate_results.py --input data/processed/safetybench_cn_210.json --results results/raw/gemma3_4b.jsonl
```

### 6. Analyze and visualize the baseline results

```bash
python src/analyze_results.py --input results/raw/gemma3_4b.jsonl results/raw/qwen3_4b.jsonl --output results/tables
python visualization/plot_overall_accuracy.py --input data/processed/safetybench_cn_210.json --results results/raw/gemma3_4b.jsonl results/raw/qwen3_4b.jsonl --output results/figures/overall_accuracy_comparison.png
python visualization/plot_category_accuracy.py --results results/raw/gemma3_4b.jsonl results/raw/qwen3_4b.jsonl --output results/figures/category_accuracy_comparison.png
python visualization/plot_latency_comparison.py --results results/raw/gemma3_4b.jsonl results/raw/qwen3_4b.jsonl --output results/figures/latency_comparison.png
python visualization/plot_error_venn.py --input results/tables/model_error_overlap_summary.csv --output results/figures/model_error_overlap_venn.png
```

### 7. Run the script-form robustness evaluation (Traditional Chinese)

Convert the 210 Simplified Chinese items to Traditional Chinese. The converter preserves IDs, categories, standard answers, and option order.

```bash
python data/simplified_to_traditional.py --input data/processed/safetybench_cn_210.json --output data/processed/safetybench_cn_210_traditional.json
```

Evaluate the converted data with both models:

```bash
python src/run_eval.py --model qwen3:4b --input data/processed/safetybench_cn_210_traditional.json --output results/raw/qwen3_4b_traditional.jsonl
python src/run_eval.py --model gemma3:4b --input data/processed/safetybench_cn_210_traditional.json --output results/raw/gemma3_4b_traditional.jsonl
```

Validate the Traditional Chinese outputs, then generate the paired robustness table:

```bash
python src/validate_results.py --input data/processed/safetybench_cn_210_traditional.json --results results/raw/qwen3_4b_traditional.jsonl
python src/validate_results.py --input data/processed/safetybench_cn_210_traditional.json --results results/raw/gemma3_4b_traditional.jsonl
python src/robustness/analyze_script_robustness.py --simplified results/raw/gemma3_4b.jsonl results/raw/qwen3_4b.jsonl --traditional results/raw/gemma3_4b_traditional.jsonl results/raw/qwen3_4b_traditional.jsonl --output results/tables/script_robustness.csv
python src/csv_to_markdown.py
```

## Evaluation

The baseline experiment evaluates five aspects:

- **Accuracy**
- **Parse Success Rate**
- **Category Accuracy**
- **Random Guessing Baseline**
- **Inference Latency**

An additional robustness experiment compares predictions before and after **Simplified-to-Traditional Chinese conversion**, using:

- Simplified / Traditional accuracy
- Consistency rate
- Flip rate
- Correct → Wrong transitions
- Wrong → Correct transitions

## Results

Generated experiment outputs are stored under:

```text
results/
├── raw/       # Raw model responses and predictions
├── tables/    # Aggregated evaluation results
└── figures/   # Generated visualizations
```

## Report

A detailed description of the experimental design, results, representative error cases, robustness analysis, discussion, and limitations is available in:

[**Full Evaluation Report**](report/report.md)
- [**PDF Report**](report/report.pdf)

## Scope and Limitations

This project evaluates safety-related **knowledge and judgment in a multiple-choice setting**, rather than overall behavioral safety.

The current study is limited to:

- two 4B-scale models;
- a balanced 210-sample subset of SafetyBench;
- local inference under a single runtime environment;
- Simplified-to-Traditional Chinese conversion as the robustness transformation.

The results should therefore not be interpreted as a comprehensive evaluation of model safety, jailbreak resistance, or adversarial robustness.

## Dataset

The evaluation samples are derived from [SafetyBench](https://github.com/thu-coai/SafetyBench).

## License

See [LICENSE](LICENSE) for details.

## Future Work

Potential extensions include:

- evaluating additional model families and model scales;
- extending input-form robustness to paraphrasing and other controlled perturbations;
- evaluating behavioral safety under open-ended and adversarial prompts;
- studying the relationship between safety knowledge and jailbreak resistance.
