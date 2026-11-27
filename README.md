# Adaptive RAG

Research implementation for conversational question answering with adaptive retrieval and evidence verification.

## Repository

- `notebooks/adaptive_rag.ipynb`: data preparation, indexing, router training, generation, verification, evaluation and demo.
- `adaptive_rag/metrics.py`: shared ranking and evaluation functions.
- `tests/test_metrics.py`: lightweight tests that do not require models or datasets.

## Setup

Python 3.11 is a suggested starting environment; exact package versions from the original experiments have not been recovered.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
jupyter notebook notebooks/adaptive_rag.ipynb
```

Run the notebook from the repository. Model and dataset downloads require internet access. The original notebook uses CPU quantization for embeddings and loads Qwen in float32; adequate RAM is needed. The NLI model uses CUDA if available.

Set `ADAPTIVE_RAG_HOME` to a writable directory to store indexes, models and results. Use a fresh directory when changing the corpus or embedding configuration to avoid stale cached embeddings.

## Implementation

The notebook builds a QuAC passage index using semantic chunking, BGE-M3 dense/sparse embeddings and FAISS. A logistic regression router trained on Natural Questions (or SQuAD) and HotpotQA estimates query complexity. Hybrid retrieval uses reciprocal rank fusion, with a separate reranking and iterative reasoning path. A DeBERTa NLI model checks claims against retrieved evidence, and a corrective pipeline reformulates queries and regenerates answers.

## Evaluation

The existing comparison evaluates standard hybrid RAG against the corrective pipeline on the same sampled QuAC questions. It is not yet an end-to-end comparison of all routing branches: the final evaluation and demo do not dispatch generation based on the router. See [evaluation notes](docs/evaluation.md) for details.

Run the evaluation cells to produce CSV results under the configured work directory. No experimental scores are asserted here until the updated notebook has been rerun.

## Status

Work in progress. The model-backed notebook has not been rerun since the metric and repository changes. The notebook includes a local Gradio demo. Data, model weights and generated indexes are excluded from version control; review upstream terms before sharing them.
