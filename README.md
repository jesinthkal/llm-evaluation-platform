
# LLM Evaluation and Quality Monitoring Platform


![Python](https://img.shields.io/badge/Python-3.11-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)
![Groq](https://img.shields.io/badge/Groq-LLM_Inference-orange)
![Tests](https://img.shields.io/badge/Tests-27_Passed-brightgreen)
![Status](https://img.shields.io/badge/Status-MVP-success)

A modular AI quality engineering platform for evaluating,
benchmarking and comparing large language model responses.

## Overview

The platform combines semantic similarity, lexical metrics,
LLM-as-a-judge evaluation and inference telemetry to analyze
generated responses against reference answers and supplied context.

## Features

- Multi-model LLM benchmarking
- Custom CSV evaluation datasets
- Semantic similarity using Sentence Transformers
- Exact match and token-level F1
- Reference-based correctness evaluation
- Answer relevance evaluation
- Context-grounded faithfulness assessment
- Estimated hallucination risk
- Response latency monitoring
- Generation token tracking
- Interactive Plotly visualizations
- Downloadable CSV evaluation reports
- Automated unit tests
- Error handling and missing-score reporting

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.11 |
| Interface | Streamlit |
| LLM Provider | Groq |
| Models | GPT-OSS-120B and GPT-OSS-20B |
| Embeddings | Sentence Transformers |
| Data Processing | Pandas and NumPy |
| Visualization | Plotly |
| Testing | Pytest |

## Architecture

Dataset
  -> LLM Inference
  -> Semantic and Lexical Evaluation
  -> LLM-as-a-Judge
  -> Benchmark Aggregation
  -> Dashboard and CSV Reports

## System Architecture

```mermaid
flowchart TD
    A[CSV Evaluation Dataset] --> B[Dataset Validation]
    B --> C[Benchmark Engine]

    C --> D[GPT-OSS 120B]
    C --> E[GPT-OSS 20B]

    D --> F[Generated Responses]
    E --> F

    F --> G[Semantic Evaluation]
    F --> H[Lexical Evaluation]
    F --> I[LLM-as-a-Judge]
    F --> J[Inference Telemetry]

    G --> K[Result Aggregation]
    H --> K
    I --> K
    J --> K

    K --> L[Streamlit Dashboard]
    K --> M[CSV Reports]
```

## Installation

Create a Python 3.11 virtual environment.

    py -3.11 -m venv .venv

Activate the virtual environment.

    .\.venv\Scripts\Activate.ps1

Install dependencies.

    python -m pip install -r requirements.txt

Copy .env.example to .env and configure a valid Groq API key.

## Run Application

    python -m streamlit run app.py

## Run Tests

    python -m pytest -v

## Dataset Format

The CSV dataset requires the following columns:

- question
- reference_answer
- context (optional)

A sample dataset is included in data/sample_dataset.csv.

## Application Screenshots

### Evaluation Dashboard

![Dashboard](assets/dashboard.png)

### Model Quality Comparison

![Model Comparison](assets/model-comparison.png)

### Performance Analytics

![Performance](assets/performance.png)

### Detailed Evaluation Results

![Detailed Results](assets/detailed-results.png)

### Automated Testing

![Unit Tests](assets/unit-tests.png)

## Testing and Validation

| Test Category | Result |
|---|---|
| Metrics Engine | 12/12 Passed |
| LLM Evaluator | 9/9 Passed |
| Dataset Loader | 6/6 Passed |
| Total Automated Unit Tests | 27/27 Passed |
| Manual Functional Checks | 12/12 Passed |

The automated tests validate local evaluation components.
Manual functional checks validate the application workflow
and live API integration in the development environment.

## Evaluation Metrics

Semantic similarity measures cosine similarity between
generated and reference answer embeddings.

Token F1 measures lexical overlap between answers.

Correctness and relevance are estimated by an LLM judge.

Faithfulness and hallucination risk are estimated relative
to supplied context and are unavailable without context.

Latency measures the answer generation request duration.

Token usage covers generation requests, excluding judge calls.

## Limitations

- LLM judge scores are not verified ground truth.
- Same-family models may introduce evaluation bias.
- Semantic similarity does not guarantee factual accuracy.
- Hallucination risk is an estimate, not a calibrated probability.
- API rate limits may affect benchmarking.
- Results are stored in the current application session.
- No persistent monitoring database or production authentication.
- Uploaded evaluation content is sent to the API provider.

## Future Enhancements

- Persistent evaluation history
- Human annotation and feedback
- Independent judge models
- CI/CD evaluation pipelines
- Regression detection
- Automated quality alerts
- RAG-specific retrieval evaluation

## Author

Jesinth Kaghan A

