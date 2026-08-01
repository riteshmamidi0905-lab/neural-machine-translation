"""A controlled English→French parallel corpus.

Real neural MT needs parallel data. To keep this repo fully offline and
*learnable* (so the seq2seq model demonstrably converges rather than
underfitting a tiny random sample), we generate sentences from a small,
consistent bilingual grammar:

  * determiners carry gender:  the → le/la,  a → un/une
  * adjectives move *after* the noun in French: "the red book" → "le livre rouge"
  * a copula template:        "the book is red" → "le livre est rouge"

The mapping is deterministic and unambiguous, which is exactly what lets a
compact model learn it well — and it still exercises the hard parts of MT
(reordering + agreement), which a naive word-for-word lookup gets wrong.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

# noun -> (french, gender)
NOUNS: Dict[str, Tuple[str, str]] = {
    "book": ("livre", "m"), "car": ("voiture", "f"), "dog": ("chien", "m"),
    "house": ("maison", "f"), "cat": ("chat", "m"), "table": ("table", "f"),
    "bird": ("oiseau", "m"), "flower": ("fleur", "f"), "boat": ("bateau", "m"),
    "door": ("porte", "f"),
}
ADJECTIVES: Dict[str, str] = {
    "red": "rouge", "big": "grand", "small": "petit", "blue": "bleu",
    "green": "vert", "black": "noir", "white": "blanc", "yellow": "jaune",
}
DET = {"the": {"m": "le", "f": "la"}, "a": {"m": "un", "f": "une"}}


def _fr_noun_phrase(det: str, adj: str | None, noun: str) -> str:
    fr_noun, gender = NOUNS[noun]
    fr_det = DET[det][gender]
    if adj is None:
        return f"{fr_det} {fr_noun}"
    return f"{fr_det} {fr_noun} {ADJECTIVES[adj]}"


def make_corpus(seed: int = 0, limit: int | None = None
                ) -> List[Tuple[str, str]]:
    """Return a list of (english, french) sentence pairs (deterministic)."""
    pairs: List[Tuple[str, str]] = []
    dets = list(DET)
    for det in dets:
        for noun in NOUNS:
            # bare noun phrase
            pairs.append((f"{det} {noun}", _fr_noun_phrase(det, None, noun)))
            for adj in ADJECTIVES:
                # attributive adjective (reordering + agreement)
                pairs.append((f"{det} {adj} {noun}",
                              _fr_noun_phrase(det, adj, noun)))
                # copula template: "the red book" family -> "... est ..."
                fr_np = _fr_noun_phrase(det, None, noun)
                pairs.append((f"{det} {noun} is {adj}",
                              f"{fr_np} est {ADJECTIVES[adj]}"))
    # stable order, then optional cap
    pairs = sorted(set(pairs))
    if limit is not None:
        pairs = pairs[:limit]
    return pairs


def split_corpus(pairs: List[Tuple[str, str]], test_frac: float = 0.1,
                 seed: int = 0):
    import numpy as np
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(pairs))
    n_test = max(1, int(len(pairs) * test_frac))
    test_i, train_i = idx[:n_test], idx[n_test:]
    train = [pairs[i] for i in train_i]
    test = [pairs[i] for i in test_i]
    return train, test


# A compact bilingual lexicon for the phrase-based baseline.
def bilingual_lexicon() -> Dict[str, str]:
    lex = {"is": "est"}
    lex.update({en: fr for en, (fr, _) in NOUNS.items()})
    lex.update(ADJECTIVES)
    return lex
