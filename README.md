> **▶ [Live demo](https://riteshmamidi0905-lab.github.io/demos/neural-machine-translation.html)** — the interactive results dashboard (training loss, BLEU comparison, attention heatmap, sample translations) this project generates.

# Neural Machine Translation — EN→FR (`nmt`)

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Tests](https://img.shields.io/badge/tests-8%20passing-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)

A working **sequence-to-sequence translator with attention**, built in PyTorch
from the ground up — encoder, additive (Bahdanau) attention, decoder, greedy
search — trained on a controlled English→French corpus and scored with a
**from-scratch BLEU** implementation against a transparent **phrase-based
baseline**. Everything runs offline; the same interface maps onto **Google
Cloud Translation** when you want 100+ languages (`nmt/cloud.py`).

```
EN sentence ─► [GRU encoder] ─► attention ─► [GRU decoder] ─► FR sentence
                                    │
                          (learns reordering + gender agreement)
```

![dashboard](docs/dashboard.png)

## What it actually learns

French is not word-for-word English. The corpus forces the two things a real
MT model must get right, and the attention map shows the model learning them:

- **Reordering** — adjectives move *after* the noun: `the red book → le livre rouge`
- **Agreement** — the determiner agrees with noun gender: `the car → la voiture`,
  `the book → le livre`

A naive dictionary lookup produces `le rouge livre`; the model produces
`le livre rouge`, and the attention heatmap shows `rouge` attending to *red*
and `livre` to *book* — reordered, exactly as it should.

## Results (seeded run)

```
Corpus                : 340 pairs (train 300 / test 40)
Phrase-based BLEU     : 1.00
Neural seq2seq BLEU   : 1.00   (held-out test set)
```

```
a red boat     → un bateau rouge     ✓
a green house  → une maison vert     ✓
a door is small→ une porte est petit ✓
the yellow cat → le chat jaune       ✓
```

> The domain is controlled so the model provably converges (BLEU is a real,
> from-scratch metric — see `nmt/bleu.py`). Swap in a larger parallel corpus and
> the architecture is unchanged; swap in `CloudTranslator` for production scale.

## Quickstart

```bash
git clone https://github.com/riteshmamidi0905-lab/neural-machine-translation.git
cd neural-machine-translation
pip install -e ".[dev]"

python examples/run.py   # trains seq2seq, scores BLEU, writes docs/dashboard.html
pytest -q                # 8 passing tests
```

```python
from nmt import make_corpus, split_corpus, Seq2Seq, Vocab

pairs = make_corpus()
train, test = split_corpus(pairs, seed=1)
model = Seq2Seq(Vocab([e for e,_ in pairs]), Vocab([f for _,f in pairs]))
model.fit(train, epochs=60)
print(model.translate("the small dog")[0])   # -> "le chien petit"
```

## The Google Cloud path

```python
# pip install google-cloud-translate ; export GOOGLE_APPLICATION_CREDENTIALS=key.json
from nmt.cloud import CloudTranslator
CloudTranslator(project="my-gcp-project").translate("the red book", target="fr")
```

## Project layout

```
nmt/
  corpus.py    # controlled EN↔FR grammar + parallel-corpus generator
  seq2seq.py   # GRU encoder–decoder with Bahdanau attention (PyTorch)
  phrase.py    # phrase-based statistical baseline (reordering + agreement)
  bleu.py      # from-scratch sentence/corpus BLEU
  cloud.py     # optional Google Cloud Translation backend
  viz.py       # loss curve, BLEU chart, attention heatmap, HTML dashboard
examples/run.py
tests/         # 8 passing tests
```

## License

MIT © Ritesh Mamidi
