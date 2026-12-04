# Adaptive RAG

A research prototype for conversational question answering that varies retrieval depth by question complexity and checks generated claims against retrieved evidence.

[Architecture](#architecture) · [Run locally](#run-locally) · [Results](#results) · [Evaluation protocol](docs/evaluation.md)

## Architecture

```mermaid
flowchart TD
    Q["Question and prior conversation turns"] --> W["Rewrite follow-up as a standalone question"]
    W --> R{"Complexity, classifier confidence, and dense similarity"}
    R -->|Low similarity| X["Return refusal"]
    R -->|Shallow| D["Retrieve top dense match"]
    R -->|Standard| H["Fuse dense and sparse results, then rerank"]
    R -->|Iterative| I["Gather evidence across up to three steps"]
    D --> A["Generate answer from evidence"]
    H --> A
    I --> V{"Check claims against evidence with NLI"}
    A --> V
    V -->|All claims supported or no checks| F["Return answer"]
    V -->|Neutral or contradictory claim| C["Search again with the standalone question and rerank"]
    C --> G["Regenerate and re-verify once"]
    G --> F
```

1. **Build the index.** The [notebook](notebooks/adaptive_rag.ipynb) groups QuAC passages into chunks using MiniLM sentence similarity. BGE-M3 produces dense vectors for FAISS and sparse lexical weights for a SciPy index.
2. **Rewrite and route.** Qwen3-1.7B rewrites follow-ups using preceding conversation turns. A temperature-scaled logistic regression classifier uses BGE-M3 embeddings and six text features to predict question complexity. Low classifier confidence escalates retrieval depth. A dense similarity score below the configured threshold triggers a refusal.
3. **Retrieve and answer.** The shallow route uses the top dense match. The standard route fuses dense and sparse rankings with reciprocal rank fusion and uses BGE-Reranker-v2-m3 to select five chunks. The iterative route can generate follow-up searches and accumulate evidence over up to three steps. Qwen3-1.7B generates the answer.
4. **Verify and correct.** The [adaptive pipeline](adaptive_rag/pipeline.py) uses Qwen to extract factual claims and DeBERTa-v3 NLI to check them against the evidence. A neutral or contradictory verdict triggers one reranked search using the standalone question, followed by regeneration and re-verification.

## Run locally

From the repository root, with Python 3.11 as a starting point:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
ADAPTIVE_RAG_CORPUS_N=30 ADAPTIVE_RAG_EVAL_N=5 jupyter notebook notebooks/adaptive_rag.ipynb
```

Run the notebook cells in order. The first run downloads models and datasets, builds the indexes, and trains the complexity classifier. The small settings limit the QuAC corpus and evaluation size. Model loading and classifier training still run. Allow enough memory for the embedder, generator, reranker, and verifier.

For the default benchmark, launch Jupyter with `jupyter notebook notebooks/adaptive_rag.ipynb`.

| Environment variable | Default | Purpose |
| --- | --- | --- |
| `ADAPTIVE_RAG_HOME` | `adaptive_rag_work` | Working directory for data, indexes, models, and results |
| `ADAPTIVE_RAG_CORPUS_N` | `1000` | Approximate number of corpus questions |
| `ADAPTIVE_RAG_EVAL_N` | `200` | Approximate number of evaluation questions |
| `ADAPTIVE_RAG_REFUSE_THRESHOLD` | `0.45` | Minimum top dense similarity for an adaptive route |
| `ADAPTIVE_RAG_DEMO` | `0` | Set to `1` to launch the optional Gradio demo |

The corpus and sample retain whole dialogues. Each benchmark run writes a separate directory under `$ADAPTIVE_RAG_HOME/results/` with `summary.csv`, `predictions.jsonl`, `paired_intervals.csv`, and `run_manifest.json`. The [evaluation protocol](docs/evaluation.md) describes the eight configurations, metrics, and annotation export.

## Results

**Earlier QuAC pilot, 20 questions.** Both configurations used the same initial hybrid retrieval and generator. They received isolated questions and bypassed the conversational rewrite and complexity router.

| Metric | Standard hybrid RAG | Corrective RAG |
| --- | ---: | ---: |
| Custom exact match | 0.000 | 0.000 |
| Mean NLI entailment fraction | 0.050 | 0.050 |
| Mean NLI contradiction fraction | 0.450 | 0.350 |
| Mean latency (seconds) | 41.9 | 59.2 |

Answer F1 is omitted because the earlier corrective scorer dropped zero scores. The NLI figures reflect the verifier's labels. A separate classifier experiment recorded **65.0% accuracy** and **0.644 macro-F1** on 480 held-out questions. Source: saved notebook outputs and the December 2026 research progress report.

**Current benchmark status.** The repository notebook contains the integrated eight-configuration evaluation. A completed model-backed run of that evaluation has yet to be recorded.

## December 2026: Dialogue-level risk control (QuAC)

Saved aggregate results from the Qwen3-8B study are available in [results/quac/Qwen3-8B/](results/quac/Qwen3-8B/). This later study uses 200 evaluation dialogues (1,464 turns) and is distinct from the earlier Qwen3-1.7B prototype described above.

| Target dialogue risk | Per-turn CRC: observed dialogue risk | Dialogue CRC: observed dialogue risk | Dialogue LTT: observed dialogue risk | Dialogue CRC coverage |
| --- | ---: | ---: | ---: | ---: |
| 10% | 51.76% | 9.72% | 5.82% | 4.80% |
| 20% | 73.91% | 19.84% | 14.86% | 8.38% |
| 30% | 86.13% | 29.61% | 23.67% | 13.97% |

These are empirical averages across calibration/test resplits, not guarantees for each test split. Turn risk and dialogue risk are different quantities. The mean-length-adjusted per-turn baseline is labeled "union" in the original CSV, but its formal guarantee requires separate justification. The reported calibration uses threshold-independent draft history; displayed-history evaluation is not established by these files.

- [Calibration results](results/quac/Qwen3-8B/calibration.csv)
- [System comparisons](results/quac/Qwen3-8B/systems.csv)
- [Paired significance results](results/quac/Qwen3-8B/significance.csv)
- [Error propagation](results/quac/Qwen3-8B/propagation.csv)

The adaptive ladder did not demonstrate a significant F1 improvement over rewrite-only RAG (0.398 vs. 0.412; reported p = 0.098), and took about 2.73 times as long per turn. Dialogue calibration achieved low observed risk at substantial coverage cost. The CSV label "no abstention" means no additional calibrated abstention; native refusals remain.

These files are saved aggregate outputs, not an independently reproduced run. The later v4 notebook and raw prediction records are not included in this results upload.
