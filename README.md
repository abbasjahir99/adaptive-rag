# Adaptive RAG

Research code for conversational question answering with query-dependent retrieval and evidence verification.

## Structure

- `notebooks/adaptive_rag.ipynb`: corpus preparation, model loading, training, evaluation and local demo.
- `adaptive_rag/pipeline.py`: routing and correction policy.
- `adaptive_rag/metrics.py`: ranking and evaluation helpers.
- `tests/`: unit tests using small fixtures and model-free callbacks.
- [Evaluation notes](docs/evaluation.md): protocol and limitations.

## Setup

Python 3.11 is a suggested starting environment.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
jupyter notebook notebooks/adaptive_rag.ipynb
```

Run the notebook in order. Model and dataset downloads require internet access. The original implementation uses CPU quantization for BGE-M3 and loads Qwen in float32. Allow sufficient RAM for the reranker and verifier as well.

Optional environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| ADAPTIVE_RAG_HOME | adaptive_rag_work | Local artifacts directory |
| ADAPTIVE_RAG_EVAL_N | 20 | Maximum number of evaluation questions |
| ADAPTIVE_RAG_REFUSE_THRESHOLD | 0.45 | Minimum dense retrieval score |

Record the resolved package versions and model revisions when running experiments. The original dependency lockfile is unavailable.

## Approach

QuAC passages are semantically chunked and indexed using BGE-M3 and FAISS. A logistic regression classifier estimates query complexity from embeddings and lexical features. The router chooses shallow retrieval, standard retrieval, iterative reasoning or refusal. Hybrid ranking uses reciprocal rank fusion and a BGE reranker. The DeBERTa NLI verifier checks generated claims; unsupported claims trigger at most one regeneration.

## Evaluation

The notebook compares standard hybrid RAG against the routed pipeline on the same seeded sample and exports per-question CSVs. The corpus no longer depends on machine speed. Embedding caches are keyed by corpus or training split content.

The shallow route still performs retrieval; it is not a retrieval-free LLM baseline. No performance gains are claimed until the modified experiment has been run. The local Gradio demo uses the same routed pipeline.

## Status

The new pipeline is experimental. Unit tests are model-free; they do not validate model quality. Full model-backed runs, a verified dependency lockfile and final benchmark results are outstanding. Review dataset and model terms before redistribution.
