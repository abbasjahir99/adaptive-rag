# Adaptive RAG

Research implementation for conversational question answering with query-dependent retrieval and evidence verification.

## Setup

Python 3.11 is a suggested starting environment.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
jupyter notebook notebooks/adaptive_rag.ipynb
```

Run the notebook from the repository in order. Models and datasets are downloaded during execution; allow sufficient RAM for the generator, embedder, reranker and verifier.

## Configuration

| Variable | Default |
| --- | --- |
| ADAPTIVE_RAG_HOME | adaptive_rag_work |
| ADAPTIVE_RAG_CORPUS_N | 1000 |
| ADAPTIVE_RAG_EVAL_N | 200 |
| ADAPTIVE_RAG_REFUSE_THRESHOLD | 0.45 |
| ADAPTIVE_RAG_DEMO | 0 |

Set a smaller evaluation target for a smoke run. Whole dialogues are retained, so targets are approximate. Each run writes results into a distinct directory under results.

## Experiments

The notebook compares closed-book generation, fixed hybrid retrieval, fixed reranked retrieval, router-only generation, three component ablations, and the complete system. Each system uses its own generated conversation history. Outputs include per-question predictions, aggregate metrics, paired bootstrap intervals and a blinded annotation sheet.

See [evaluation protocol](docs/evaluation.md) for assumptions, metric definitions and outstanding research tasks.

## Status

The modified model-backed experiment has not yet been run. No performance gains are claimed. Dependency versions must be pinned after reproducing a successful run. Dataset and model terms should be reviewed before redistribution.
