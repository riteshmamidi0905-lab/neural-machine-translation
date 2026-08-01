"""Train the neural model, compare to the phrase baseline, build a dashboard.

    python examples/run.py
"""

from pathlib import Path

from nmt import (
    make_corpus, split_corpus, PhraseTranslator, Seq2Seq, Vocab,
    corpus_bleu, cloud_available,
)
from nmt import viz

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    pairs = make_corpus()
    train, test = split_corpus(pairs, test_frac=0.12, seed=1)
    print(f"Corpus: {len(pairs)} pairs  (train {len(train)} / test {len(test)})")

    # phrase baseline
    pt = PhraseTranslator()
    refs = [fr for _, fr in test]
    bleu_phrase = corpus_bleu(refs, pt.translate_all([en for en, _ in test]))
    print(f"Phrase-based BLEU : {bleu_phrase:.3f}")

    # neural model
    src_vocab = Vocab([e for e, _ in pairs])
    tgt_vocab = Vocab([f for _, f in pairs])
    model = Seq2Seq(src_vocab, tgt_vocab, emb=64, hid=128, seed=0)
    hist = model.fit(train, epochs=60, lr=0.01, batch_size=32, seed=0)
    hyps = [model.translate(en)[0] for en, _ in test]
    bleu_nmt = corpus_bleu(refs, hyps)
    print(f"Neural (seq2seq) BLEU : {bleu_nmt:.3f}")
    print("Cloud Translation SDK available:", cloud_available())

    examples = [(en, fr, model.translate(en)[0]) for en, fr in test[:8]]
    for en, fr, hyp in examples[:5]:
        print(f"  {en:22s} -> {hyp:22s} (ref: {fr})")

    _, attn = model.translate("the red book")
    attn_example = ("the red book".split() + ["<eos>"],
                    model.translate("the red book")[0].split(),
                    attn.detach().numpy())

    (ROOT / "docs").mkdir(exist_ok=True)
    out = viz.build_dashboard(hist.losses, bleu_nmt, bleu_phrase, examples,
                              attn_example, ROOT / "docs" / "dashboard.html")
    print("Wrote", out)


if __name__ == "__main__":
    main()
