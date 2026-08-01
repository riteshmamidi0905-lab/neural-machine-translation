"""nmt — neural machine translation (EN→FR) with attention.

A GRU seq2seq-with-attention model, a phrase-based statistical baseline,
from-scratch BLEU scoring, and an optional Google Cloud Translation backend.
"""

from .corpus import (
    make_corpus, split_corpus, bilingual_lexicon, NOUNS, ADJECTIVES, DET,
)
from .bleu import sentence_bleu, corpus_bleu
from .phrase import PhraseTranslator
from .seq2seq import Seq2Seq, Vocab
from .cloud import CloudTranslator, cloud_available

__all__ = [
    "make_corpus", "split_corpus", "bilingual_lexicon", "NOUNS", "ADJECTIVES", "DET",
    "sentence_bleu", "corpus_bleu",
    "PhraseTranslator", "Seq2Seq", "Vocab",
    "CloudTranslator", "cloud_available",
]
__version__ = "0.1.0"
