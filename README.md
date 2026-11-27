# Adaptive RAG

An experimental implementation of adaptive retrieval-augmented generation for conversational question answering. The main idea is to decide how much retrieval a question needs rather than using the same retrieval pipeline for every query.

## Implementation

- Semantic chunking and dense/sparse retrieval using BGE-M3 and FAISS
- Query complexity classification and adaptive retrieval
- Hybrid ranking and reranking
- Answer verification and corrective retrieval
- Comparison with a standard RAG baseline

The experiments use QuAC for conversational QA and Natural Questions, SQuAD and HotpotQA for training the query router.

## Running the notebook

```bash
pip install -r requirements.txt
jupyter notebook notebooks/adaptive_rag.ipynb
```

Run the cells in order. Models and datasets are downloaded during execution. A GPU is recommended. Set `ADAPTIVE_RAG_HOME` to change where intermediate files are stored.

## Current status

Experiments and evaluation are ongoing. The notebook also includes a Gradio interface for testing queries. Outputs and generated artifacts are not checked in. Dependency versions are not pinned yet; the cleaned notebook has not been rerun end to end.
