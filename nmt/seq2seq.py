"""A GRU encoder–decoder with Bahdanau attention (PyTorch).

Small enough to train in seconds on CPU, but a real neural MT architecture:
learned embeddings, a bidirectional-free GRU encoder, additive attention over
the encoder states, and greedy decoding that also returns the attention matrix
(handy for the heatmap in `viz.py`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD, SOS, EOS, UNK = 0, 1, 2, 3
SPECIALS = ["<pad>", "<sos>", "<eos>", "<unk>"]


class Vocab:
    def __init__(self, sentences: List[str]) -> None:
        self.itos = list(SPECIALS)
        self.stoi: Dict[str, int] = {t: i for i, t in enumerate(self.itos)}
        for s in sentences:
            for w in s.split():
                if w not in self.stoi:
                    self.stoi[w] = len(self.itos)
                    self.itos.append(w)

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, s: str, add_eos: bool = True) -> List[int]:
        ids = [self.stoi.get(w, UNK) for w in s.split()]
        return ids + [EOS] if add_eos else ids

    def decode(self, ids: List[int]) -> str:
        out = []
        for i in ids:
            if i in (EOS, PAD, SOS):
                continue
            out.append(self.itos[i] if i < len(self.itos) else "<unk>")
        return " ".join(out)


class Encoder(nn.Module):
    def __init__(self, vocab: int, emb: int, hid: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab, emb, padding_idx=PAD)
        self.gru = nn.GRU(emb, hid, batch_first=True)

    def forward(self, src):
        emb = self.embedding(src)
        outputs, hidden = self.gru(emb)
        return outputs, hidden


class Attention(nn.Module):
    def __init__(self, hid: int) -> None:
        super().__init__()
        self.W = nn.Linear(hid * 2, hid)
        self.v = nn.Linear(hid, 1, bias=False)

    def forward(self, dec_hidden, enc_outputs, mask):
        # dec_hidden: (B,H) ; enc_outputs: (B,T,H)
        T = enc_outputs.size(1)
        dh = dec_hidden.unsqueeze(1).repeat(1, T, 1)
        energy = torch.tanh(self.W(torch.cat([dh, enc_outputs], dim=2)))
        scores = self.v(energy).squeeze(2)          # (B,T)
        scores = scores.masked_fill(mask == 0, -1e9)
        return F.softmax(scores, dim=1)


class Decoder(nn.Module):
    def __init__(self, vocab: int, emb: int, hid: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab, emb, padding_idx=PAD)
        self.attn = Attention(hid)
        self.gru = nn.GRU(emb + hid, hid, batch_first=True)
        self.out = nn.Linear(hid * 2, vocab)

    def forward(self, token, hidden, enc_outputs, mask):
        emb = self.embedding(token).unsqueeze(1)             # (B,1,E)
        attn_w = self.attn(hidden[-1], enc_outputs, mask)    # (B,T)
        context = torch.bmm(attn_w.unsqueeze(1), enc_outputs)  # (B,1,H)
        gru_in = torch.cat([emb, context], dim=2)
        output, hidden = self.gru(gru_in, hidden)
        pred = self.out(torch.cat([output.squeeze(1), context.squeeze(1)], dim=1))
        return pred, hidden, attn_w


@dataclass
class TrainHistory:
    losses: List[float] = field(default_factory=list)


class Seq2Seq(nn.Module):
    def __init__(self, src_vocab: Vocab, tgt_vocab: Vocab,
                 emb: int = 64, hid: int = 128, seed: int = 0) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.encoder = Encoder(len(src_vocab), emb, hid)
        self.decoder = Decoder(len(tgt_vocab), emb, hid)
        self.hid = hid

    # ---- batching helpers ----
    def _pad(self, seqs: List[List[int]]) -> torch.Tensor:
        m = max(len(s) for s in seqs)
        return torch.tensor([s + [PAD] * (m - len(s)) for s in seqs], dtype=torch.long)

    def fit(self, pairs: List[Tuple[str, str]], epochs: int = 40,
            lr: float = 0.01, batch_size: int = 32, seed: int = 0) -> TrainHistory:
        torch.manual_seed(seed)
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        loss_fn = nn.CrossEntropyLoss(ignore_index=PAD)
        hist = TrainHistory()
        src_all = [self.src_vocab.encode(s) for s, _ in pairs]
        tgt_all = [[SOS] + self.tgt_vocab.encode(t) for _, t in pairs]
        n = len(pairs)
        g = torch.Generator().manual_seed(seed)
        for ep in range(epochs):
            perm = torch.randperm(n, generator=g)
            total = 0.0
            for b in range(0, n, batch_size):
                idx = perm[b:b + batch_size].tolist()
                src = self._pad([src_all[i] for i in idx])
                tgt = self._pad([tgt_all[i] for i in idx])
                mask = (src != PAD).long()
                enc_out, hidden = self.encoder(src)
                loss = 0.0
                token = tgt[:, 0]
                steps = tgt.size(1) - 1
                for t in range(steps):
                    pred, hidden, _ = self.decoder(token, hidden, enc_out, mask)
                    loss = loss + loss_fn(pred, tgt[:, t + 1])
                    token = tgt[:, t + 1]           # teacher forcing
                loss = loss / steps
                opt.zero_grad(); loss.backward(); opt.step()
                total += float(loss.detach()) * len(idx)
            hist.losses.append(total / n)
        return hist

    @torch.no_grad()
    def translate(self, sentence: str, max_len: int = 20
                  ) -> Tuple[str, torch.Tensor]:
        self.eval()
        src = self._pad([self.src_vocab.encode(sentence)])
        mask = (src != PAD).long()
        enc_out, hidden = self.encoder(src)
        token = torch.tensor([SOS], dtype=torch.long)
        out_ids: List[int] = []
        attns: List[torch.Tensor] = []
        for _ in range(max_len):
            pred, hidden, attn_w = self.decoder(token, hidden, enc_out, mask)
            nxt = int(pred.argmax(1))
            attns.append(attn_w.squeeze(0))
            if nxt == EOS:
                break
            out_ids.append(nxt)
            token = torch.tensor([nxt], dtype=torch.long)
        attn_mat = torch.stack(attns) if attns else torch.zeros(1, src.size(1))
        return self.tgt_vocab.decode(out_ids), attn_mat
