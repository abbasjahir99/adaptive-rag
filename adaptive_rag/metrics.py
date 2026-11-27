"""Ranking and evaluation helpers shared by the research notebook."""

import re
from collections import Counter

def rrf_fuse(ranked_lists, k=60):
    """Merge ranked lists via Reciprocal Rank Fusion.
    ranked_lists: list of [(score, rec), ...]"""
    scores, recs = {}, {}
    for results in ranked_lists:
        for rank, (score, rec) in enumerate(results):
            cid = rec['chunk_id']
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
            recs[cid] = rec
    fused = sorted(scores.items(), key=lambda x: -x[1])
    return [(s, recs[cid]) for cid, s in fused]


def normalize_text(s):
    s = s.lower()
    s = re.sub(r'\b(a|an|the|is|was)\b', ' ', s)
    return ' '.join(s.split())

def exact_match(pred, truth):
    return float(normalize_text(pred) == normalize_text(truth))

def f1_score_text(pred, truth):
    pred_tokens = normalize_text(pred).split()
    truth_tokens = normalize_text(truth).split()
    common = Counter(pred_tokens) & Counter(truth_tokens)
    num_same = sum(common.values())
    if num_same == 0: return 0.0
    precision = num_same / len(pred_tokens) if pred_tokens else 0
    recall = num_same / len(truth_tokens) if truth_tokens else 0
    return 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

def calc_faithfulness(checks):
    if not checks: return 0.0
    supported = sum(1 for c in checks if c['label'] == 'entailment')
    return supported / len(checks)

def calc_hallucination_rate(checks):
    if not checks: return 0.0
    contradicted = sum(1 for c in checks if c['label'] == 'contradiction')
    return contradicted / len(checks)

def calc_precision_at_k(evidence_chunks, gold_titles):
    if not evidence_chunks or not gold_titles:
        return 0.0
    gold = set(gold_titles)
    return sum(rec['title'] in gold for _, rec in evidence_chunks) / len(evidence_chunks)

def calc_recall_at_k(evidence_chunks, gold_titles):
    """Title Recall@K: Did we retrieve a chunk from the correct gold document?"""
    if not evidence_chunks or not gold_titles: return 0.0
    retrieved_titles = {rec['title'] for _, rec in evidence_chunks}
    gold = set(gold_titles)
    return len(retrieved_titles & gold) / len(gold)

