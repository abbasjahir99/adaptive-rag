# Adaptive Retrieval-Augmented Generation

Research implementation for context-aware and reliable large language models. Work in progress; experimental findings are not presented as validated or peer-reviewed.

## Approach

The notebook implements conversational query rewriting, BGE-M3 dense and sparse indexing, FAISS retrieval, a logistic-regression query-complexity router, reciprocal rank fusion and reranking, direct/standard/multi-step answering, NLI-based verification, corrective retrieval, and evaluation against a baseline. It includes a Gradio demonstration.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/adaptive_rag.ipynb
```

Run cells in order. The original notebook includes notebook-specific package-install cells; these may be skipped after installing dependencies. Internet access is needed for datasets and pretrained models. GPU access is recommended. Set `ADAPTIVE_RAG_HOME` to an absolute writable directory for persistent artifacts; by default artifacts go into `adaptive_rag_work` relative to the kernel working directory. The demo defaults to non-public sharing.

## Data and models

The notebook uses QuAC for retrieval/evaluation and Natural Questions, SQuAD and HotpotQA for router data preparation. It uses BGE-M3, Qwen3-1.7B and a DeBERTa-based NLI model. Review upstream dataset and model terms before redistribution. No datasets, checkpoints or generated indexes are included.

## Status

Notebook outputs were cleared for repository hygiene. Dependency versions are not pinned because the original environment has not been reproduced. The cleaned notebook was structurally validated but the experiments were not rerun. Keep this repository private while the manuscript is in preparation.
