# Evaluation notes

## Current experiment

QuAC validation questions are used to construct the passage collection and select a small QA evaluation sample. The notebook samples up to 20 eligible questions with NumPy seed 42. The corpus may be trimmed based on measured encoding speed, so record the resulting corpus size and sampled question IDs for each run.

The current baseline uses hybrid retrieval and single-shot generation. The corrective variant adds evidence-quality checks, reformulation and NLI-based verification/refinement. Both are scored with the NLI verifier. The router and IRCoT path are implemented separately but are not invoked in the final corrective comparison.

## Metrics

- EM and token F1 use the notebook's existing text normalization.
- Precision@K is the fraction of retrieved chunks whose source title matches a gold title.
- Recall@K is the fraction of distinct gold titles retrieved. These are title-level relevance proxies, not human-judged chunk relevance.
- Faithfulness is the fraction of extracted claims labeled entailment by the verifier.
- The reported hallucination rate is the contradiction fraction; neutral claims are not counted as contradictions.
- Latency is elapsed wall time for the implemented pipeline, including the verification used during evaluation.

Zero F1 values are retained in the averages. CSVs are generated locally and are not committed.

## Before reporting results

- Fix the corpus and evaluation question IDs across runs, rather than letting machine speed determine the corpus.
- Separate threshold tuning from final evaluation; the current refusal threshold is estimated using the indexed corpus.
- Evaluate routing and multi-step reasoning end to end, including refusal behavior.
- Add conversation history for follow-up questions in the evaluation; the current sample is evaluated question by question.
- Compare both systems with the same generation settings, and separate answer latency from evaluation-only verification latency.
- Run more questions, repeat runs and record hardware, package versions, model revisions and uncertainty.
- Verify model label mapping and claim extraction against a manually checked subset.

These are outstanding research tasks, not completed experiments.
