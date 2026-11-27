"""Dispatch retrieval routes and apply evidence verification."""

from time import perf_counter

REFUSAL = "I cannot find this information in the provided context."


def choose_route(label, confidence, retrieval_score, threshold=0.45):
    if retrieval_score < threshold:
        return "refuse"
    labels = ("simple", "medium", "complex")
    level = labels.index(label)
    if confidence < 0.5:
        level = min(level + 1, 2)
    return ("direct", "standard", "multi_step")[level]


def run_adaptive(question, route, *, retrieve, generate, multi_step, verify, correction=True, verification=True):
    """Direct uses shallow retrieval; standard reranks; multi-step iterates.

    Callbacks isolate model-backed operations from the routing policy.
    The verifier is applied to all non-refusal answers. A single
    regeneration is attempted for unsupported answers.
    """
    start = perf_counter()
    if route == "refuse":
        return dict(answer=REFUSAL, evidence=[], checks=[], route=route,
                    corrected=False, seconds=perf_counter() - start)
    if route == "multi_step":
        answer, evidence, _ = multi_step(question)
    elif route in ("direct", "standard"):
        evidence = retrieve(question, k_final=1 if route == "direct" else 5)
        answer, evidence = generate(question, evidence)
    else:
        raise ValueError(f"Unknown route: {route}")
    checks = verify(answer, evidence) if verification and evidence and answer != REFUSAL else []
    corrected = False
    if correction and checks and any(c["label"] != "entailment" for c in checks):
        corrected = True
        evidence = retrieve(question, k_final=5)
        answer, evidence = generate(
            question + " (Use only facts explicitly supported by the evidence.)",
            evidence,
        )
        checks = verify(answer, evidence) if evidence and answer != REFUSAL else []
    return dict(answer=answer, evidence=evidence, checks=checks, route=route,
                corrected=corrected, seconds=perf_counter() - start)
