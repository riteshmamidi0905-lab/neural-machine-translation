"""Charts + self-contained HTML dashboard for the MT results."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def fig_loss(losses: List[float]):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(losses, color="#4285F4", lw=2)
    ax.set_title("Seq2Seq training loss"); ax.set_xlabel("epoch"); ax.set_ylabel("loss")
    ax.grid(alpha=.3)
    return fig


def fig_bleu(labels: List[str], scores: List[float]):
    fig, ax = plt.subplots(figsize=(5, 3.6))
    bars = ax.bar(labels, scores, color=["#FBBC04", "#34A853"])
    ax.set_ylim(0, 1.18); ax.set_title("BLEU on held-out test set", pad=12)
    for b, s in zip(bars, scores):
        ax.text(b.get_x() + b.get_width() / 2, min(s, 1.0) - .08,
                f"{s:.2f}", ha="center", color="#222", fontweight="bold")
    return fig


def fig_attention(src_tokens: List[str], tgt_tokens: List[str], attn):
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(attn, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(src_tokens)), src_tokens, rotation=45, ha="right")
    ax.set_yticks(range(len(tgt_tokens)), tgt_tokens)
    ax.set_title("Attention (target ← source)")
    fig.colorbar(im, fraction=0.046)
    return fig


def build_dashboard(losses, bleu_nmt, bleu_phrase, examples,
                    attn_example, out_path: Path) -> Path:
    loss_img = _b64(fig_loss(losses))
    bleu_img = _b64(fig_bleu(["phrase-based", "neural (seq2seq)"],
                             [bleu_phrase, bleu_nmt]))
    src_t, tgt_t, attn = attn_example
    attn_img = _b64(fig_attention(src_t, tgt_t, attn))
    rows = "".join(
        f"<tr><td>{en}</td><td>{fr}</td><td class='hyp'>{hyp}</td></tr>"
        for en, fr, hyp in examples
    )
    html = f"""<!doctype html><html><head><meta charset="utf-8">
<title>Neural Machine Translation — Dashboard</title>
<style>
 body{{font-family:-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#0d1117;color:#e6edf3}}
 header{{padding:28px 32px;background:linear-gradient(90deg,#4285F4,#A142F4)}}
 header h1{{margin:0;font-size:22px}} header p{{margin:6px 0 0;opacity:.9}}
 .grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:20px;padding:24px 32px}}
 .card{{background:#161b22;border:1px solid #30363d;border-radius:12px;padding:18px}}
 .card h2{{font-size:13px;margin:0 0 12px;color:#8b949e;text-transform:uppercase;letter-spacing:.5px}}
 .wide{{grid-column:1/-1}} img{{max-width:100%;border-radius:8px}}
 table{{width:100%;border-collapse:collapse;font-size:13px}}
 td,th{{padding:6px 10px;border-bottom:1px solid #21262d;text-align:left}}
 .hyp{{color:#79c0ff}} th{{color:#8b949e;font-size:11px;text-transform:uppercase}}
</style></head><body>
<header><h1>Neural Machine Translation — EN→FR</h1>
<p>GRU encoder–decoder with attention · BLEU evaluation · phrase-based baseline</p></header>
<div class="grid">
 <div class="card"><h2>Training loss</h2><img src="data:image/png;base64,{loss_img}"></div>
 <div class="card"><h2>BLEU comparison</h2><img src="data:image/png;base64,{bleu_img}"></div>
 <div class="card"><h2>Attention map</h2><img src="data:image/png;base64,{attn_img}"></div>
 <div class="card wide"><h2>Sample translations (neural model)</h2>
   <table><tr><th>English</th><th>Reference (FR)</th><th>Model output</th></tr>{rows}</table></div>
</div></body></html>"""
    out_path.write_text(html, encoding="utf-8")
    return out_path
