"""Corpus / sentence BLEU implemented from scratch (no nltk)."""

from __future__ import annotations

import math
from collections import Counter
from typing import List, Sequence


def _ngrams(tokens: Sequence[str], n: int) -> Counter:
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def sentence_bleu(reference: str, hypothesis: str, max_n: int = 4) -> float:
    ref = reference.split()
    hyp = hypothesis.split()
    if not hyp:
        return 0.0
    # Cap the BLEU order to the shortest sentence: you can't score 4-grams
    # on a 3-word sentence. This is the standard fix for short-text BLEU.
    order = min(max_n, len(hyp), len(ref))
    if order == 0:
        return 0.0
    precisions: List[float] = []
    for n in range(1, order + 1):
        ref_ng = _ngrams(ref, n)
        hyp_ng = _ngrams(hyp, n)
        if not hyp_ng:
            precisions.append(0.0)
            continue
        overlap = sum((hyp_ng & ref_ng).values())
        precisions.append(overlap / max(1, sum(hyp_ng.values())))
    # geometric mean with epsilon smoothing to avoid log(0)
    smoothed = [p if p > 0 else 1e-9 for p in precisions]
    gm = math.exp(sum(math.log(p) for p in smoothed) / len(smoothed))
    bp = 1.0 if len(hyp) > len(ref) else math.exp(1 - len(ref) / max(1, len(hyp)))
    return bp * gm


def corpus_bleu(references: List[str], hypotheses: List[str],
                max_n: int = 4) -> float:
    assert len(references) == len(hypotheses)
    scores = [sentence_bleu(r, h, max_n) for r, h in zip(references, hypotheses)]
    return sum(scores) / len(scores) if scores else 0.0
