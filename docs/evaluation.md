# Evaluation notes

## Protocol

The corpus is constructed from the first 500 QuAC validation questions using the notebook's original preprocessing. Evaluation uses a seeded sample (42), up to ADAPTIVE_RAG_EVAL_N eligible questions. Both systems receive the same question IDs and answer references. The fixed refusal threshold defaults to 0.45 and is not fitted on this evaluation sample.

- Baseline: hybrid retrieval and single-shot generation; verification for scoring only.
- Adaptive: complexity-based routing (shallow, standard, multi-step or refusal), followed by verification and at most one correction.
- Results: baseline.csv and adaptive_rag.csv under ADAPTIVE_RAG_HOME/results, including question IDs and adaptive route/correction status.

## Metrics

EM and token F1 use the existing notebook normalization. Precision is the fraction of retrieved chunks matching a gold source title; recall is the fraction of distinct gold titles retrieved. These are title-level relevance proxies. The retrieval set size varies by route, so the scores are not a fixed-K comparison.

Faithfulness and contradiction rate are fractions of extracted claims labeled entailment and contradiction by the verifier. Neutral claims are not counted as contradictions. No-claim cases are missing in the paired evaluation rather than counted as successful verification. Report coverage alongside these conditional rates.

Latency includes verification for scoring in both arms and any corrective generation in the adaptive arm. Zero F1 values are retained.

## Before submitting

- Evaluate conversation-aware follow-ups and report results separately from standalone questions.
- Use a separate development corpus to tune refusal and correction policies.
- Add a fixed-K comparison, retrieval-free baseline and component-by-component ablations.
- Validate NLI claim extraction and labels against manual judgments.
- Report sample size, refusal and verification coverage, paired uncertainty, route counts, hardware, exact package versions and model revisions.
- Check memory requirements with the reranker retained for adaptive inference.

No final benchmark numbers are asserted. The modified model-backed experiment has not yet been run.
