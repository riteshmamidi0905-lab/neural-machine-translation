"""A phrase-based statistical baseline translator.

Word-for-word lookup gets the vocabulary right but the *order* and *agreement*
wrong. This baseline adds the two rules the grammar needs — determiner gender
agreement and adjective post-position — so it is a strong, transparent
reference to measure the neural model against.
"""

from __future__ import annotations

from typing import List

from .corpus import NOUNS, ADJECTIVES, DET, bilingual_lexicon

_LEX = bilingual_lexicon()


class PhraseTranslator:
    def translate(self, sentence: str) -> str:
        toks = sentence.lower().split()
        # copula template: "<det> <noun> is <adj>"
        if "is" in toks:
            out: List[str] = []
            for t in toks:
                if t in DET:
                    out.append(("PLACEHOLDER_DET", t))  # resolve after noun
                elif t == "is":
                    out.append("est")
                elif t in _LEX:
                    out.append(_LEX[t])
                else:
                    out.append(t)
            return self._resolve_det(toks, out)

        # noun-phrase templates: "<det> [adj] <noun>"
        det = adj = noun = None
        for t in toks:
            if t in DET:
                det = t
            elif t in ADJECTIVES:
                adj = t
            elif t in NOUNS:
                noun = t
        if det and noun:
            gender = NOUNS[noun][1]
            fr = [DET[det][gender], NOUNS[noun][0]]
            if adj:
                fr.append(ADJECTIVES[adj])
            return " ".join(fr)
        # fallback: pure lexicon lookup
        return " ".join(_LEX.get(t, t) for t in toks)

    def _resolve_det(self, toks: List[str], out) -> str:
        # find the noun to fix determiner gender
        noun = next((t for t in toks if t in NOUNS), None)
        gender = NOUNS[noun][1] if noun else "m"
        resolved = []
        for item in out:
            if isinstance(item, tuple):
                resolved.append(DET[item[1]][gender])
            else:
                resolved.append(item)
        return " ".join(resolved)

    def translate_all(self, sentences: List[str]) -> List[str]:
        return [self.translate(s) for s in sentences]
