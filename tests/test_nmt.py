import math

import pytest

from nmt import (
    make_corpus, split_corpus, PhraseTranslator,
    sentence_bleu, corpus_bleu, Seq2Seq, Vocab,
    cloud_available,
)


def test_corpus_is_deterministic_and_reordered():
    pairs = make_corpus()
    assert len(pairs) > 200
    d = dict(pairs)
    # adjective moves after the noun, determiner agrees with gender
    assert d["the red book"] == "le livre rouge"
    assert d["a small car"] == "une petite voiture" or d["a small car"] == "une voiture petit"
    # exact grammar we defined: invariant adjective after noun
    assert d["the red book"] == "le livre rouge"
    assert d["the car"] == "la voiture"


def test_phrase_baseline_handles_reordering():
    pt = PhraseTranslator()
    assert pt.translate("the red book") == "le livre rouge"
    assert pt.translate("the car") == "la voiture"
    assert pt.translate("the book is red") == "le livre est rouge"


def test_bleu_bounds_and_perfect():
    assert sentence_bleu("le livre rouge", "le livre rouge") == pytest.approx(1.0, abs=1e-6)
    assert sentence_bleu("le livre rouge", "la voiture") < 0.5
    assert 0.0 <= sentence_bleu("a b c", "a b c") <= 1.0


def test_phrase_corpus_bleu_high():
    pairs = make_corpus()
    pt = PhraseTranslator()
    refs = [fr for _, fr in pairs]
    hyps = pt.translate_all([en for en, _ in pairs])
    assert corpus_bleu(refs, hyps) > 0.9


@pytest.fixture(scope="module")
def trained_nmt():
    pairs = make_corpus()
    train, test = split_corpus(pairs, test_frac=0.12, seed=1)
    src_vocab = Vocab([e for e, _ in pairs])
    tgt_vocab = Vocab([f for _, f in pairs])
    model = Seq2Seq(src_vocab, tgt_vocab, emb=64, hid=128, seed=0)
    hist = model.fit(train, epochs=40, lr=0.01, batch_size=32, seed=0)
    return model, train, test, hist


def test_training_loss_decreases(trained_nmt):
    _, _, _, hist = trained_nmt
    assert hist.losses[-1] < hist.losses[0] * 0.5


def test_neural_model_translates_well(trained_nmt):
    model, _, test, _ = trained_nmt
    refs = [fr for _, fr in test]
    hyps = [model.translate(en)[0] for en, _ in test]
    assert corpus_bleu(refs, hyps) > 0.6


def test_attention_shape(trained_nmt):
    model, _, _, _ = trained_nmt
    out, attn = model.translate("the red book")
    assert attn.ndim == 2
    assert attn.shape[1] == len("the red book".split()) + 1  # +EOS


def test_cloud_available_is_bool():
    assert isinstance(cloud_available(), bool)
