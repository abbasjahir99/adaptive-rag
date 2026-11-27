# Evaluation protocol

## Research question

Does query-dependent retrieval depth combined with evidence verification improve conversational QA accuracy and reliability at a reasonable inference cost, relative to fixed retrieval?

This is a hypothesis, not an established finding.

## Data and comparison

The notebook builds a corpus from the first complete QuAC validation dialogues reaching the configured corpus target (default 1,000 questions). It samples complete dialogues with seed 42 to reach the evaluation target (default 200 questions). This is a restricted corpus, not the official full QuAC benchmark.

Each configuration receives the same question IDs, in conversation order, using its own earlier generated answers as history. System order is randomized per dialogue. No gold previous answers are provided to generation. Gold passages are present in the indexed corpus, as expected in this restricted passage-retrieval setup.

The eight configurations are closed book, fixed hybrid, fixed reranked, router only, no correction, no routing, no rewriting and full. The primary comparison is full versus fixed reranked. The router uses a fixed refusal threshold (0.45 by default); tune it only on independent development data. The shallow route uses dense top-1 retrieval, not zero retrieval.

## Measures

- EM and maximum token F1 over supplied references: custom overlap measures, not official QuAC scores.
- Title precision/recall: source-level relevance proxies with variable retrieval depth.
- Refusal fraction and verification coverage: report alongside conditional NLI scores.
- Faithfulness and contradiction fraction: labels from the same NLI verifier used by the adaptive policy; these are not independent evidence of reduced hallucination.
- Answer latency excludes post-hoc scoring and includes rewriting, routing and any internal correction. Call counts measure selected answer-path operations, not tokens, FLOPs or monetary cost. Iterative call counts are derived from the reasoning trace.
- Dialogue-cluster paired bootstrap intervals for the primary comparison: descriptive uncertainty for this sample.

## Independent audit

The notebook produces a randomized sheet containing 30 paired questions from full and fixed-reranked systems (or all if fewer). Keep the mapping file private from annotators. Ask two annotators to independently label answer correctness and evidence support as yes/no/uncertain, count unsupported factual claims and record notes. Review the original question in its conversational context when necessary; use the reference and evidence for adjudication, and do not treat the reference as exhaustive.

Report raw agreement and Cohen's kappa for categorical ratings, adjudicate disagreements, and report the number of usable pairs. The blank export is not an executed human evaluation.

## Outstanding before submission

Run all configurations and save manifests, check official QuAC metrics and evaluate on an additional held-out conversational or multi-hop dataset. Compare with a faithfully reproduced published Adaptive-RAG implementation, tune thresholds separately, check router transfer and dataset-origin confounding, validate annotation independently, and pin the environment that actually ran. Record model/dataset revisions where available. The code does not establish novelty or performance without those results.
