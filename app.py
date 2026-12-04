from __future__ import annotations

import csv
import html
import io
import json
import re
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
import streamlit as st
import streamlit.components.v1 as components

UCI_SMS_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
BUNDLE_PATH = Path(__file__).parent / "demo7_transformer_bundle.npz"
MAXLEN = 64
D_MODEL = 64
NUM_HEADS = 4
DEPTH = D_MODEL // NUM_HEADS

SAMPLE_SMS = {
    "spam_real": (
        "Spam clássico (prêmio + urgência)",
        "URGENT! You have won a 1 week FREE membership in our £100,000 Prize Jackpot! Txt the word: CLAIM to No: 81010",
    ),
    "evasion": (
        "Evasão do spam acima (Ex. 1: fr3e + espaços + sinônimos)",
        "Hey, you got a seven-day fr3e pass in our big gift event. Just send back C L A I M to eight-one-zero-ten soon.",
    ),
    "smishing": (
        "Smishing bancário (link + conta bloqueada)",
        "Alert: your bank account is temporarily suspended. Verify your card now at http://secure-login-check.net to avoid fee!",
    ),
    "ham_real": (
        "SMS legítimo (ham — conversa normal)",
        "Hey, are we still meeting for lunch at 12:30 near the office? Let me know if you need a ride.",
    ),
}

INCIDENT_REPORT = (
    "A equipe de resposta a incidentes da Acme Corp, em Lisboa, concluiu que o usuário João Silva "
    "clicou em um link malicioso enviado por Maria Souza e que o malware Emotet contatou o servidor "
    "203.0.113.7, explorando a falha CVE-2099-0001."
)

# Saída empírica fiel do modelo Davlan/bert-base-multilingual-cased-ner-hrl no notebook oficial
NER_REFERENCE_OUTPUT = [
    {"Trecho encontrado": "Acme Corp", "Categoria NER": "ORG (Organização)", "Confiança": "99,9%"},
    {"Trecho encontrado": "Lisboa", "Categoria NER": "LOC (Local)", "Confiança": "99,9%"},
    {"Trecho encontrado": "João Silva", "Categoria NER": "PER (Pessoa)", "Confiança": "99,9%"},
    {"Trecho encontrado": "Maria Souza", "Categoria NER": "PER (Pessoa)", "Confiança": "99,9%"},
]

QA_ADVISORY = (
    "CVE-2099-0001: A buffer overflow in ExampleServer versions 2.3.0 and 2.3.1 allows remote "
    "attackers to execute arbitrary code through a crafted request. The issue is fixed in "
    "version 2.3.2. Administrators should update as soon as possible."
)

# Saída empírica fiel do modelo deepset/roberta-base-squad2 no notebook oficial
QA_REFERENCE_OUTPUT = [
    {"Pergunta": "Which versions are affected?", "Resposta extraída": "2.3.0 and 2.3.1", "Escore bruto": "~59%", "Correta?": "Sim"},
    {"Pergunta": "What can attackers do?", "Resposta extraída": "execute arbitrary code", "Escore bruto": "~54%", "Correta?": "Sim"},
    {"Pergunta": "Which version fixes the issue?", "Resposta extraída": "2.3.2", "Escore bruto": "~37%", "Correta?": "Sim"},
]


def fmt_int(n: int) -> str:
    return f"{int(n):,}".replace(",", ".")


def tokenize_keep_punct(text: str) -> list[str]:
    s = str(text).lower()
    s = re.sub(r"([^\w\s])", r" \1 ", s)
    return s.split()


def encode_texts(texts: list[str], w2i: dict[str, int], max_len: int = MAXLEN) -> np.ndarray:
    arr = np.zeros((len(texts), max_len), dtype=np.int64)
    for row, t in enumerate(texts):
        toks = tokenize_keep_punct(t)[:max_len]
        for j, tok in enumerate(toks):
            arr[row, j] = w2i.get(tok, 1)
    return arr


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_shift = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x_shift)
    return e / np.sum(e, axis=axis, keepdims=True)


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * weight + bias


def transformer_forward_numpy(
    ids: np.ndarray,
    weights: dict[str, np.ndarray],
    return_attention: bool = False,
) -> tuple[np.ndarray, list[np.ndarray]] | np.ndarray:
    """Inferência exata em NumPy puro do MiniTransformerSpam (Seed 42 — sem PyTorch/TensorFlow!)."""
    B, T = ids.shape
    pad = (ids == 0).astype(np.float32)  # (B, T)
    pad_mask = pad[:, None, None, :]  # (B, 1, 1, T)
    pos_idx = np.arange(T, dtype=np.int64)[None, :]

    x = (weights["emb.weight"][ids] + weights["pos.weight"][pos_idx]) * np.sqrt(float(D_MODEL))
    atts: list[np.ndarray] = []

    for bi in range(2):
        p = f"blocks.{bi}."
        q = x @ weights[p + "wq.weight"].T + weights[p + "wq.bias"]
        k = x @ weights[p + "wk.weight"].T + weights[p + "wk.bias"]
        v = x @ weights[p + "wv.weight"].T + weights[p + "wv.bias"]

        q = q.reshape(B, T, NUM_HEADS, DEPTH).transpose(0, 2, 1, 3)
        k = k.reshape(B, T, NUM_HEADS, DEPTH).transpose(0, 2, 1, 3)
        v = v.reshape(B, T, NUM_HEADS, DEPTH).transpose(0, 2, 1, 3)

        scores = np.matmul(q, np.swapaxes(k, -2, -1)) / np.sqrt(float(DEPTH))
        scores = scores + pad_mask * (-1e9)
        attn = _softmax(scores, axis=-1)
        atts.append(attn)

        out = np.matmul(attn, v).transpose(0, 2, 1, 3).reshape(B, T, D_MODEL)
        out = out @ weights[p + "wo.weight"].T + weights[p + "wo.bias"]
        out1 = _layer_norm(x + out, weights[p + "ln1.weight"], weights[p + "ln1.bias"])

        ffn = np.maximum(0.0, out1 @ weights[p + "ff1.weight"].T + weights[p + "ff1.bias"])
        ffn = ffn @ weights[p + "ff2.weight"].T + weights[p + "ff2.bias"]
        x = _layer_norm(out1 + ffn, weights[p + "ln2.weight"], weights[p + "ln2.bias"])

    keep = (1.0 - pad)[:, :, None]
    denom = np.maximum(keep.sum(axis=1), 1.0)
    pooled = (x * keep).sum(axis=1) / denom
    logits = (pooled @ weights["out.weight"].T + weights["out.bias"]).squeeze(-1)
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
    return (probs, atts) if return_attention else probs


@st.cache_resource(show_spinner="Carregando pesos do Mini Transformer (NumPy) e resultados das 5 sementes...")
def load_transformer_bundle() -> dict[str, Any]:
    raw = np.load(BUNDLE_PATH, allow_pickle=True)
    vocab = [str(w) for w in raw["vocab"].tolist()]
    w2i = {w: i for i, w in enumerate(vocab)}
    meta = json.loads(str(raw["meta_json"].item()))
    weights = {k[3:]: raw[k].astype(np.float32) for k in raw.files if k.startswith("w__")}
    return {
        "vocab": vocab,
        "w2i": w2i,
        "meta": meta,
        "weights": weights,
        "pva42_tf": raw["pva42_tf"].astype(np.float32),
        "pte42_tf": raw["pte42_tf"].astype(np.float32),
    }


def _read_sms_zip_bytes(local_fallback: Path | None = None) -> bytes:
    if local_fallback is not None and local_fallback.exists():
        return local_fallback.read_bytes()
    req = urllib.request.Request(UCI_SMS_URL, headers={"User-Agent": "python-urllib/3"})
    last_err: Exception | None = None
    for attempt in range(2):
        try:
            return urllib.request.urlopen(req, timeout=30).read()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if attempt == 0:
                time.sleep(1.5)
    assert last_err is not None
    raise last_err


@st.cache_resource(show_spinner="Baixando SMS Spam Collection da UCI e ajustando Naive Bayes + Regressão Logística...")
def load_sms_and_classics() -> dict[str, Any]:
    # Tenta UCI online; em testes offline locais, permite fallback via env var
    import os
    fb = Path(os.environ["DEMO7_LOCAL_SMS_ZIP"]) if "DEMO7_LOCAL_SMS_ZIP" in os.environ else None
    raw_bytes = _read_sms_zip_bytes(fb)
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as z:
        bruto = z.read("SMSSpamCollection").decode("utf-8", errors="replace")
    linhas = list(csv.reader(io.StringIO(bruto), delimiter="\t", quoting=csv.QUOTE_NONE))
    df_raw = pd.DataFrame(linhas, columns=["rotulo", "texto"])
    df = df_raw.drop_duplicates("texto").reset_index(drop=True)
    y = (df["rotulo"] == "spam").astype(int).to_numpy()
    textos = df["texto"].to_numpy(dtype=object)

    Xtr, Xtmp, ytr, ytmp = train_test_split(textos, y, test_size=0.30, stratify=y, random_state=42)
    Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.50, stratify=ytmp, random_state=42)

    tfidf = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2)
    Ttr, Tva, Tte = tfidf.fit_transform(Xtr), tfidf.transform(Xva), tfidf.transform(Xte)
    nb = MultinomialNB(alpha=0.1).fit(Ttr, ytr)
    lr = LogisticRegression(C=10, max_iter=2000, class_weight="balanced").fit(Ttr, ytr)

    pva_nb, pte_nb = nb.predict_proba(Tva)[:, 1], nb.predict_proba(Tte)[:, 1]
    pva_lr, pte_lr = lr.predict_proba(Tva)[:, 1], lr.predict_proba(Tte)[:, 1]

    return {
        "tfidf": tfidf,
        "nb": nb,
        "lr": lr,
        "Xte": Xte,
        "yva": yva,
        "yte": yte,
        "pva_nb": pva_nb,
        "pte_nb": pte_nb,
        "pva_lr": pva_lr,
        "pte_lr": pte_lr,
    }


def eval_binary_at_threshold(y_true: np.ndarray, prob: np.ndarray, lim: float) -> dict[str, Any]:
    pred = (prob >= lim).astype(int)
    p, r, f, _ = precision_recall_fscore_support(y_true, pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "precision": float(p),
        "recall": float(r),
        "f1": float(f),
        "prauc": float(average_precision_score(y_true, prob)),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "tn": int(tn),
    }


def log_odds(p: np.ndarray | float) -> np.ndarray | float:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def analyze_single_sms(
    text: str,
    bundle: dict[str, Any],
    classics: dict[str, Any],
) -> dict[str, Any]:
    """Executa NB, LR, Mini Transformer (NumPy), Attention Maps (4 cabeças) e Ablação [UNK] ao vivo!"""
    clean_text = text.strip() or "hello"
    vec_x = classics["tfidf"].transform([clean_text])
    p_nb = float(classics["nb"].predict_proba(vec_x)[0, 1])
    p_lr = float(classics["lr"].predict_proba(vec_x)[0, 1])

    raw_toks_full = tokenize_keep_punct(clean_text)
    was_empty = text.strip() == ""
    was_truncated = len(raw_toks_full) > MAXLEN

    ids = encode_texts([clean_text], bundle["w2i"], MAXLEN)
    n = int((ids[0] != 0).sum())
    n = max(1, n)
    toks_raw = raw_toks_full[:n]
    toks_vocab = [bundle["vocab"][int(t)] for t in ids[0][:n]]
    tok_labels = [
        f"{raw}" if v != "[UNK]" else f"{raw} [UNK]"
        for raw, v in zip(toks_raw, toks_vocab)
    ]

    p_tf_arr, atts = transformer_forward_numpy(ids, bundle["weights"], return_attention=True)
    p_tf = float(p_tf_arr[0])
    last_attn = atts[-1][0, :, :n, :n]  # (4, n, n)
    mean_attn = last_attn.mean(axis=0)  # (n, n)
    rec_attn = mean_attn.mean(axis=0)   # atenção recebida por cada token

    # Teste de ablação ao vivo: troca cada token por [UNK] (id=1) e mede queda de P(spam) e log-odds
    variants = np.repeat(ids, n, axis=0)
    for j in range(n):
        variants[j, j] = 1
    p_var = transformer_forward_numpy(variants, bundle["weights"], return_attention=False)
    drop_p = p_tf - p_var
    drop_lo = float(log_odds(p_tf)) - log_odds(p_var)

    rho = (
        float(spearmanr(rec_attn, drop_lo).correlation)
        if n >= 3 and float(np.ptp(rec_attn)) > 1e-12 and float(np.ptp(drop_lo)) > 1e-12
        else float("nan")
    )
    top_attn_idx = int(np.argmax(rec_attn))
    top_inf_idx = int(np.argmax(drop_lo))

    abl_df = pd.DataFrame({
        "Token": tok_labels,
        "Atenção recebida": np.round(rec_attn, 3),
        "Queda P(spam)": np.round(drop_p, 3),
        "Influência (Δ log-odds)": np.round(drop_lo, 2),
    })

    return {
        "p_nb": p_nb,
        "p_lr": p_lr,
        "p_tf": p_tf,
        "n_tokens": n,
        "was_empty": was_empty,
        "was_truncated": was_truncated,
        "total_tokens": len(raw_toks_full),
        "tok_labels": tok_labels,
        "last_attn": last_attn,
        "mean_attn": mean_attn,
        "rec_attn": rec_attn,
        "drop_lo": drop_lo,
        "rho": rho,
        "top_attn_tok": tok_labels[top_attn_idx],
        "top_inf_tok": tok_labels[top_inf_idx],
        "top_match": top_attn_idx == top_inf_idx,
        "abl_df": abl_df,
    }


def compute_positional_encoding(max_len: int = 50, d_model: int = 64) -> np.ndarray:
    pe = np.zeros((max_len, d_model), dtype=np.float32)
    pos = np.arange(max_len)[:, None]
    dims = np.arange(d_model)[None, :]
    freqs = 1.0 / np.power(10000.0, (2 * (dims // 2)) / d_model)
    angles = pos * freqs
    pe[:, 0::2] = np.sin(angles[:, 0::2])
    pe[:, 1::2] = np.cos(angles[:, 1::2])
    return pe


def compute_toy_qkv(example_key: str) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    if example_key == "banco":
        tokens = ["O", "banco", "estava", "cheio", "de", "dinheiro"]
        # Embeddings didáticos (6 x 4): dim 0 = finanças, dim 1 = quantidade, dim 2 = verbo/estrutura, dim 3 = artigo
        X = np.array([
            [0.1, 0.1, 0.2, 1.4],   # O
            [1.6, 0.4, 0.2, 0.1],   # banco
            [0.2, 0.3, 1.3, 0.2],   # estava
            [0.7, 1.4, 0.3, 0.1],   # cheio
            [0.1, 0.2, 0.3, 1.3],   # de
            [1.7, 0.6, 0.1, 0.1],   # dinheiro
        ], dtype=np.float32)
    else:
        tokens = ["Gato", "come", "peixe", "fresco"]
        # Reproduz exatamente np.random.seed(42); np.random.randn(4, 4) da Célula 6 do notebook
        X = np.random.RandomState(42).randn(4, 4).astype(np.float32)
    raw_scores = X @ X.T
    scaled = raw_scores / np.sqrt(float(X.shape[-1]))
    weights = _softmax(scaled, axis=-1)
    return tokens, raw_scores, scaled, weights


# ---------- Gráficos Matplotlib (todos fechados com plt.close após st.pyplot) ----------
def plot_attention_and_ablation(sms_res: dict[str, Any], head_choice: str):
    toks = sms_res["tok_labels"]
    if head_choice == "mean":
        mat = sms_res["mean_attn"]
        h_title = "Atenção aprendida (última camada · média das 4 cabeças)"
    else:
        hi = int(head_choice)
        mat = sms_res["last_attn"][hi]
        h_title = f"Atenção aprendida (última camada · Cabeça {hi + 1})"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.patch.set_facecolor("#0e1117")

    # Esquerda: Heatmap de Atenção
    ax1.set_facecolor("#111827")
    im = ax1.imshow(mat, cmap="Blues", aspect="auto", vmin=0.0, vmax=max(0.25, float(mat.max())))
    ax1.set_xticks(range(len(toks)))
    ax1.set_yticks(range(len(toks)))
    fs = 7.2 if len(toks) > 16 else 8.4
    ax1.set_xticklabels(toks, rotation=65, ha="right", fontsize=fs, color="#e2e8f0")
    ax1.set_yticklabels(toks, fontsize=fs, color="#e2e8f0")
    ax1.set_xlabel("Recebe atenção (Key)", color="#94a3b8", fontsize=8.5)
    ax1.set_ylabel("Presta atenção (Query)", color="#94a3b8", fontsize=8.5)
    ax1.set_title(h_title, color="#f8fafc", fontsize=9.5, pad=8)
    cb = plt.colorbar(im, ax=ax1, fraction=0.046, pad=0.03)
    cb.ax.tick_params(colors="#cbd5e1", labelsize=7.5)

    # Direita: Top 10 tokens comparando Atenção Recebida vs Influência Real (Δ log-odds)
    ax2.set_facecolor("#111827")
    rec = sms_res["rec_attn"]
    dlo = sms_res["drop_lo"]
    # Ordena pelos tokens com maior |influência| ou atenção (até 10 para legibilidade)
    rank_score = (rec / (rec.max() + 1e-6)) + (np.maximum(0, dlo) / (np.maximum(0, dlo).max() + 1e-6))
    top_idx = np.argsort(rank_score)[-min(10, len(toks)):]
    y_pos = np.arange(len(top_idx))
    # Normaliza cada barra para 0..100% do seu máximo para comparar rankings visualmente
    rec_norm = rec[top_idx] / (rec.max() + 1e-6) * 100.0
    dlo_pos = np.maximum(0.0, dlo[top_idx])
    dlo_norm = dlo_pos / (dlo_pos.max() + 1e-6) * 100.0 if dlo_pos.max() > 0 else np.zeros_like(dlo_pos)

    ax2.barh(y_pos + 0.18, rec_norm, height=0.34, color="#38bdf8", label="Atenção recebida (relativa)")
    ax2.barh(y_pos - 0.18, dlo_norm, height=0.34, color="#f59e0b", label="Influência real [UNK] (Δ log-odds)")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([toks[i] for i in top_idx], fontsize=8.2, color="#e2e8f0")
    ax2.set_xlim(0, 118)
    ax2.set_xlabel("% em relação ao maior valor da mensagem", color="#94a3b8", fontsize=8.2)
    rho_str = f"ρ = {sms_res['rho']:.2f}" if not np.isnan(sms_res["rho"]) else "ρ = n/a"
    ax2.set_title(f"Atenção × Influência Real ({rho_str})", color="#f8fafc", fontsize=9.5, pad=8)
    ax2.tick_params(axis="x", colors="#cbd5e1", labelsize=8)
    ax2.grid(axis="x", linestyle=":", alpha=0.25, color="#94a3b8")
    ax2.legend(facecolor="#161b26", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.6, loc="lower right")
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax2.spines[sp].set_color("#334155")

    fig.tight_layout()
    return fig


def plot_five_seeds_f1(five_seeds: list[dict[str, Any]]):
    df5 = pd.DataFrame(five_seeds)
    piv = df5.pivot(index="semente", columns="modelo", values="f1")
    cols_order = ["Mini Transformer (do zero)", "Naive Bayes (TF-IDF)", "Regressão Logística (TF-IDF)"]
    colors = ["#38bdf8", "#4ade80", "#fbbf24"]
    seeds = piv.index.to_numpy()
    x = np.arange(len(seeds))
    w = 0.25

    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#111827")
    for idx, (col, clr) in enumerate(zip(cols_order, colors)):
        vals = piv[col].to_numpy()
        ax.bar(x + (idx - 1) * w, vals, width=w, color=clr, label=col.replace(" (do zero)", "").replace(" (TF-IDF)", ""))
    ax.set_ylim(0.88, 1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Semente {s}" for s in seeds], color="#cbd5e1", fontsize=8.5)
    ax.set_ylabel("F1-Score (Spam)", color="#cbd5e1", fontsize=8.5)
    ax.set_title("F1 por semente: por que uma execução isolada engana", color="#f8fafc", fontsize=9.5, pad=8)
    ax.tick_params(axis="y", colors="#cbd5e1", labelsize=8)
    ax.grid(axis="y", linestyle=":", alpha=0.25, color="#94a3b8")
    ax.legend(facecolor="#161b26", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.6, loc="lower right")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#334155")
    fig.tight_layout()
    return fig


def plot_poisoning(poison_rows: list[dict[str, Any]]):
    dp = pd.DataFrame(poison_rows)
    fig, ax = plt.subplots(figsize=(5.4, 3.1))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#111827")
    ax.plot(dp["flip_pct"], dp["tf_recall"] * 100, marker="o", color="#38bdf8", linewidth=2.2, label="Mini Transformer (Recall)")
    ax.plot(dp["flip_pct"], dp["nb_recall"] * 100, marker="s", color="#4ade80", linewidth=2.0, linestyle="--", label="Naive Bayes (Recall)")
    ax.plot(dp["flip_pct"], dp["tf_f1"] * 100, marker="^", color="#f59e0b", linewidth=1.8, linestyle=":", label="Mini Transformer (F1)")
    ax.set_xticks(dp["flip_pct"])
    ax.set_xticklabels([f"{int(v)}%" for v in dp["flip_pct"]], color="#cbd5e1", fontsize=8.5)
    ax.set_ylim(84, 98)
    ax.set_xlabel("% de spams invertidos para ham no treino", color="#cbd5e1", fontsize=8.5)
    ax.set_ylabel("Métrica no teste (%)", color="#cbd5e1", fontsize=8.5)
    ax.set_title("Exercício 3: Envenenamento de rótulos (Seed 42)", color="#f8fafc", fontsize=9.5, pad=8)
    ax.tick_params(axis="y", colors="#cbd5e1", labelsize=8)
    ax.grid(True, linestyle=":", alpha=0.25, color="#94a3b8")
    ax.legend(facecolor="#161b26", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.6, loc="lower left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#334155")
    fig.tight_layout()
    return fig


def plot_mechanics_row(toy_tokens: list[str], toy_weights: np.ndarray, pe: np.ndarray):
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.3))
    fig.patch.set_facecolor("#0e1117")

    # 1. Toy QKV Heatmap
    ax0 = axes[0]
    ax0.set_facecolor("#111827")
    im0 = ax0.imshow(toy_weights, cmap="Blues", aspect="auto", vmin=0.0, vmax=1.0)
    ax0.set_xticks(range(len(toy_tokens)))
    ax0.set_yticks(range(len(toy_tokens)))
    ax0.set_xticklabels(toy_tokens, rotation=30, ha="right", fontsize=8, color="#e2e8f0")
    ax0.set_yticklabels(toy_tokens, fontsize=8, color="#e2e8f0")
    for i in range(len(toy_tokens)):
        for j in range(len(toy_tokens)):
            v = toy_weights[i, j]
            ax0.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.2, color="white" if v > 0.5 else "#0f172a", fontweight="bold")
    ax0.set_title("1. Softmax(Q·Kᵀ / √d_k)", color="#f8fafc", fontsize=9.2)

    # 2. Positional Encoding Heatmap
    ax1 = axes[1]
    ax1.set_facecolor("#111827")
    ax1.imshow(pe, cmap="RdBu", aspect="auto", vmin=-1.0, vmax=1.0)
    ax1.set_xlabel("Dimensão do Embedding", color="#cbd5e1", fontsize=8)
    ax1.set_ylabel("Posição na frase", color="#cbd5e1", fontsize=8)
    ax1.tick_params(colors="#cbd5e1", labelsize=7.5)
    ax1.set_title("2. Positional Encoding (sen/cos)", color="#f8fafc", fontsize=9.2)

    # 3. Custo quadrático O(n^2)
    ax2 = axes[2]
    ax2.set_facecolor("#111827")
    tam = np.array([512, 1024, 2048, 4096, 8192, 16384])
    custo = (tam / 512.0) ** 2
    ax2.plot(tam, custo, marker="o", color="#fb7185", linewidth=2.2)
    ax2.set_xlabel("Contexto (tokens)", color="#cbd5e1", fontsize=8)
    ax2.set_ylabel("Custo relativo (512 = 1×)", color="#cbd5e1", fontsize=8)
    ax2.tick_params(colors="#cbd5e1", labelsize=7.5)
    ax2.grid(True, linestyle=":", alpha=0.25, color="#94a3b8")
    ax2.annotate("1.024×", (16384, 1024), textcoords="offset points", xytext=(-28, -12), color="#fda4af", fontsize=8, fontweight="bold")
    ax2.set_title("3. Custo Quadrático O(n²)", color="#f8fafc", fontsize=9.2)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax2.spines[sp].set_color("#334155")

    fig.tight_layout()
    return fig


# ---------- Estado da Sessão e Callbacks (zero st.rerun) ----------
TOUR_TOTAL_STEPS = 8
TOUR_META = {
    1: "Empate técnico com o clássico & por que uma execução isolada engana",
    2: "Atenção aprendida ao vivo + Teste de Ablação ([UNK]) em SMS real",
    3: "Exercício 1: Evasão ao vivo (fr3e + espaços) — quem cai primeiro?",
    4: "Exercício 2: Custo do erro (FP × FN) — Banco vs App Pessoal",
    5: "Atenção NÃO é explicação: Spearman e Top-1 nas 5 sementes",
    6: "Exercício 3: Dados envenenados (5% a 20% de rótulos invertidos)",
    7: "Por baixo do capô: Q/K/V, Positional Encoding e custo O(n²)",
    8: "Modelos pré-treinados (NER × Regex, Q&A), Segurança em SOC e Histórico",
}


def init_state(bundle: dict[str, Any]) -> None:
    lim_tf = float(bundle["meta"]["seed42_limiar_tf"])
    defaults: dict[str, Any] = {
        "sms_input": SAMPLE_SMS["spam_real"][1],
        "head_choice": "mean",
        "threshold": lim_tf,
        "toy_qkv": "banco",
        "tour_step": 0,
        "tour_scroll_nonce": 0,
        "tour_last_scrolled": 0,
        "tour_q5": None,
        "history": [],
        "last_sig": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def set_sms_sample(sample_key: str) -> None:
    st.session_state.sms_input = SAMPLE_SMS[sample_key][1]


def set_threshold(val: float) -> None:
    st.session_state.threshold = float(val)


def apply_preset(n: int) -> None:
    bundle = load_transformer_bundle()
    lim_tf = float(bundle["meta"]["seed42_limiar_tf"])
    if n == 1:
        st.session_state.sms_input = SAMPLE_SMS["spam_real"][1]
        st.session_state.threshold = lim_tf
        st.session_state.head_choice = "mean"
    elif n == 2:
        st.session_state.sms_input = SAMPLE_SMS["evasion"][1]
        st.session_state.threshold = lim_tf
        st.session_state.head_choice = "mean"
    elif n == 3:
        st.session_state.sms_input = SAMPLE_SMS["smishing"][1]
        st.session_state.threshold = 0.25
        st.session_state.head_choice = "mean"
    elif n == 4:
        st.session_state.sms_input = SAMPLE_SMS["ham_real"][1]
        st.session_state.threshold = 0.85
        st.session_state.head_choice = "mean"


def tour_go(step: int) -> None:
    step = max(0, min(TOUR_TOTAL_STEPS, int(step)))
    st.session_state.tour_step = step
    st.session_state.tour_scroll_nonce = int(st.session_state.tour_scroll_nonce) + 1
    if step in (1, 2, 5, 6, 8):
        apply_preset(1)
    elif step == 3:
        apply_preset(2)
    elif step == 4:
        apply_preset(3)
    elif step == 7:
        apply_preset(1)
        st.session_state.toy_qkv = "banco"


def start_tour() -> None:
    st.session_state.tour_q5 = None
    tour_go(1)


def end_tour() -> None:
    st.session_state.tour_step = 0


def render_tour_card(
    step: int,
    badge: str,
    title: str,
    body_html: str,
    concept_html: str,
    mission_html: str = "",
) -> None:
    mission_block = f'<div class="tour-mission">{mission_html}</div>' if mission_html else ""
    st.markdown(
        '<div id="tour-active-step"></div>'
        '<div class="tour-spot">'
        f'<div class="tour-head"><span class="tour-badge">🧭 TOUR GUIADO · {badge}</span>'
        f'<span class="tour-step-pill">Passo {step} de {TOUR_TOTAL_STEPS}</span></div>'
        f'<div class="tour-title">{title}</div>'
        f'<div class="tour-body">{body_html}</div>'
        f'<div class="tour-concept">{concept_html}</div>'
        + mission_block
        + '</div>',
        unsafe_allow_html=True,
    )
    n1, n2, n3 = st.columns([1.0, 1.4, 0.9])
    with n1:
        st.button(
            "⬅️ Passo anterior",
            key=f"d7_step_{step}_prev",
            use_container_width=True,
            disabled=(step <= 1),
            on_click=tour_go,
            args=(step - 1,),
        )
    with n2:
        if step < TOUR_TOTAL_STEPS:
            st.button(
                f"Próximo passo ({step + 1}/{TOUR_TOTAL_STEPS}) ➡️",
                key=f"d7_step_{step}_next",
                type="primary",
                use_container_width=True,
                on_click=tour_go,
                args=(step + 1,),
            )
        else:
            if st.button("🧠 Abrir Quiz no Guia de Estudo", key="d7_step_final_quiz", type="primary", use_container_width=True):
                show_study_guide()
    with n3:
        st.button("✖️ Sair do tour", key=f"d7_step_{step}_exit", use_container_width=True, on_click=end_tour)


def render_kpi_grid(
    meta: dict[str, Any],
    ev_tf_live: dict[str, Any],
    threshold: float,
    focus_keys: set[str] | None = None,
) -> None:
    df5 = pd.DataFrame(meta["five_seeds"])
    tf5 = df5[df5["modelo"] == "Mini Transformer (do zero)"]
    nb5 = df5[df5["modelo"] == "Naive Bayes (TF-IDF)"]
    abl5 = pd.DataFrame(meta["five_seeds_ablation"])

    cards = [
        ("tf5", "Transformer F1 (5 sem.)", f"{tf5['f1'].mean():.3f}", "accent", f"dp ±{tf5['f1'].std():.3f} · PR-AUC {tf5['prauc'].mean():.3f}"),
        ("nb5", "Naive Bayes F1 (5 sem.)", f"{nb5['f1'].mean():.3f}", "good", f"dp ±{nb5['f1'].std():.3f} · empate técnico"),
        ("live_f1", f"TF F1 (Limiar {threshold:.2f})", f"{ev_tf_live['f1']:.3f}", "accent", f"Seed 42 · Rec {ev_tf_live['recall']:.1%} · Prec {ev_tf_live['precision']:.1%}"),
        ("fpfn", f"Erros TF (Limiar {threshold:.2f})", f"{ev_tf_live['fp']} FP · {ev_tf_live['fn']} FN", "warn" if ev_tf_live["fn"] <= 10 else "bad", f"De {meta['n_test_spam']} spams no teste"),
        ("rho", "Atenção × Influência (ρ)", f"{meta['seed42_ablation']['spearman']:.3f}", "bad", f"5 sem.: {abl5['spearman'].min():.2f} a {abl5['spearman'].max():.2f}"),
        ("top1", "Top-1 Atenção = Influente", f"{meta['seed42_ablation']['token_top_coincide']:.1%}", "bad", f"5 sem.: {abl5['token_top_coincide'].min():.0%} a {abl5['token_top_coincide'].max():.0%}"),
    ]
    parts = ['<div class="kpi-grid">']
    for k, lbl, val, vcls, sub in cards:
        if focus_keys is None:
            cls, tag = "kpi-card", ""
        elif k in focus_keys:
            cls, tag = "kpi-card kpi-focus", '<span class="kpi-tag">FOCO DO TOUR</span>'
        else:
            cls, tag = "kpi-card kpi-dim", ""
        val_cls = f"kpi-val {vcls}".strip()
        parts.append(
            f'<div class="{cls}">'
            f'<div class="kpi-top"><span class="kpi-lbl">{lbl}</span>{tag}</div>'
            f'<div class="{val_cls}">{val}</div>'
            f'<div class="kpi-sub">{sub}</div></div>'
        )
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


@st.dialog("📘 Guia de Estudo — Demo 7: Atenção, Transformers & Spam por SMS", width="large")
def show_study_guide() -> None:
    tab_flow, tab_sim, tab_quiz = st.tabs([
        "📖 Conceitos e Fundamentos",
        "🎛️ Como usar o Simulador",
        "🧠 Teste seu entendimento",
    ])

    with tab_flow:
        st.markdown(
            """
            ### 1. Dos RNNs ao Transformer (*Attention Is All You Need*, Vaswani et al., 2017)
            Redes recorrentes (**RNN / LSTM**) processam frases **uma palavra por vez** — isso impede paralelizar em GPU e faz o gradiente sumir (*vanishing gradient*) em textos longos.
            O **Transformer** resolve isso com **Self-Attention**: todas as palavras olham diretamente para todas as outras em paralelo.

            ### 2. Glossário completo da Demo 7
            - **Tokenização e Embedding:** a frase é quebrada em unidades (**tokens** — aqui mantendo pontuação como `!` e `£`, que são pistas fortes de spam) e cada token vira um vetor numérico (**embedding**).
            - **Query (`Q`), Key (`K`), Value (`V`) e `Softmax`:** como uma busca em biblioteca — `Q` é o que a palavra procura, `K` é a etiqueta que cada palavra oferece e `V` é o conteúdo real retornado. A função **`Softmax`** converte os scores de relevância em pesos positivos que somam `100%`, e a fórmula `softmax(Q·Kᵀ / √d_k) · V` gera uma média ponderada contextualizada (resolvendo ambiguidades como *"banco de dinheiro"* vs *"banco de rio"*).
            - **Multi-Head Attention:** em vez de uma única matriz de atenção, divide-se o vetor em várias **cabeças** (aqui 4) em paralelo para capturar relações distintas (sintaxe, contexto local, palavras-chave de golpe).
            - **Positional Encoding:** como a atenção pura trata a frase como um conjunto sem ordem, somamos uma assinatura de posição (ondas seno/cosseno ou embeddings posicionais) a cada token.
            - **Add & Norm + Feed-Forward:** cada bloco Transformer soma a entrada original à saída da atenção (**conexão residual**), normaliza por token (**LayerNorm**) e passa por uma rede densa (**Feed-Forward**).
            - **Custo quadrático `O(n²)`:** como cada token é comparado com todos os outros, dobrar o tamanho do contexto quadruplica o custo da atenção (`512 → 16.384` tokens = `1.024×`).
            - **Baselines Clássicos (`TF-IDF` + `Naive Bayes` / `Regressão Logística`):** modelos rápidos da Aula 2 que transformam palavras e pares de palavras (bigramas) em frequências ponderadas (`TF-IDF`) para servir de régua contra o Transformer.
            - **Por que remover duplicadas antes de dividir os dados?** A base UCI **SMS Spam Collection** (`5.574` mensagens) contém **`403` mensagens repetidas**. Se a mesma mensagem cair no treino e no teste, o modelo acerta por decoreba e infla falsamente a métrica.
            - **PR-AUC (*Precision-Recall AUC*):** resume o equilíbrio entre Precision e Recall em todos os limiares — mais confiável que acurácia quando spam é minoria (`12,6%`).
            - **Teste de Ablação (`[UNK]`), Log-odds e Spearman (`ρ`):** substituímos cada token por desconhecido (`[UNK]`) e medimos quanto o **log-odds** (`log(p/(1-p))`, que não satura perto de 100%) cai. A **correlação de Spearman (`ρ`)** mede se o ranking da atenção bate com o ranking da influência real.
            - **Dados Envenenados (*Data Poisoning*):** inverter rótulos de treino (ex.: marcar spams como legítimos) degrada o Recall do filtro em produção.
            - **NER, Q&A Extrativo e RAG:** **NER** (*Named Entity Recognition*) identifica nomes, empresas e lugares, mas modelos genéricos não reconhecem malwares (`Emotet`), IPs ou CVEs sem regex/treino específico; **Q&A extrativo** recorta um trecho do texto com um escore bruto que **não** é probabilidade real de acerto; **RAG** (*Retrieval-Augmented Generation*) injeta documentos recuperados no prompt do LLM.
            """
        )

    with tab_sim:
        st.markdown(
            """
            ### 🎛️ Mapa completo do simulador (inclui os 6 exercícios e a atividade de segurança)
            > 💡 Feche esta janela e clique no botão âmbar **`🧭 Tour Guiado (Passo a passo)`** no topo para percorrer os 8 passos na página inteira.

            #### 1. Os 4 Cenários (Presets)
            - **1. Spam Real (Limiar Validação):** testa um spam clássico real contra Naive Bayes, Regressão Logística e o Mini Transformer treinado (rodando em NumPy puro).
            - **2. Evasão: `fr3e` + espaços (Exercício 1):** reescreve o mesmo golpe trocando palavras-chave por variantes ofuscadas (`fr3e`, `C L A I M`) para derrubar os 3 modelos abaixo do limiar.
            - **3. Modo Banco — Limiar `0,25` (Exercício 2):** prioriza bloquear golpes (menos FN) mesmo aceitando mais falsos positivos (FP).
            - **4. App Pessoal — Limiar `0,85` (Exercício 2):** prioriza evitar bloqueios indevidos de mensagens legítimas (menos FP), assumindo mais risco de golpes passarem.

            #### 2. Controles em Tempo Real
            - **Caixa de texto de SMS (Seção 1):** edite livremente qualquer mensagem (ou clique nos 4 botões de exemplo), escolha a **cabeça de atenção** (`Média` ou `Cabeça 1..4`) e veja mapa de atenção + ablação `[UNK]` recalculados na hora.
            - **Limiar de decisão (Seção 2):** mova o slider (`0,05` a `0,95`) ou clique em `Banco (0,25)` / `Validação` / `App Pessoal (0,85)` para ver FP e FN mudarem em tempo real nas 776 mensagens de teste.
            """
        )

    with tab_quiz:
        st.markdown("### 🧠 Teste seu entendimento *(marque uma alternativa para ver o feedback na hora)*")
        quiz_items = [
            {
                "pergunta": "Com ~3,6 mil mensagens únicas de treino na base SMS Spam, o que o experimento com 5 sementes mostrou ao comparar o Mini Transformer (do zero) com Naive Bayes (TF-IDF)?",
                "opcoes": [
                    "O Transformer destruiu o Naive Bayes com mais de 20 pontos de vantagem em todas as sementes",
                    "Houve empate técnico dentro da variação entre sementes (Transformer 0,957 ± 0,012 vs Naive Bayes 0,947 ± 0,013) — arquitetura maior do zero não vence por si só com poucos dados",
                    "O Naive Bayes não conseguiu classificar mensagens em inglês",
                ],
                "correta": "Houve empate técnico dentro da variação entre sementes (Transformer 0,957 ± 0,012 vs Naive Bayes 0,947 ± 0,013) — arquitetura maior do zero não vence por si só com poucos dados",
                "explicacao": "Na Seed 42 isolada o Naive Bayes (0,948) até superou o Transformer (0,922), e na média de 5 sementes a diferença equivale a cerca de 1 mensagem entre 98 spams do teste.",
            },
            {
                "pergunta": "Por que o notebook removeu 403 mensagens duplicadas ANTES de dividir os dados em treino, validação e teste?",
                "opcoes": [
                    "Para que a mesma mensagem não apareça no treino e no teste ao mesmo tempo, o que inflaria falsamente as métricas por memória",
                    "Porque o Transformer não aceita bases com mais de 5.200 linhas",
                    "Porque todas as 403 duplicadas eram mensagens vazias",
                ],
                "correta": "Para que a mesma mensagem não apareça no treino e no teste ao mesmo tempo, o que inflaria falsamente as métricas por memória",
                "explicacao": "Duplicatas cruzando treino e teste causam vazamento de avaliação — nas 5.574 linhas originais havia 94 spams e 309 hams repetidos.",
            },
            {
                "pergunta": "No teste de ablação ([UNK]), por que concluímos que um mapa de atenção NÃO deve ser usado como prova do motivo de um bloqueio no SOC?",
                "opcoes": [
                    "Porque os pesos de atenção nunca mudam durante o treino",
                    "Porque a correlação entre atenção recebida e influência real foi fraca e instável (-0,27 a +0,51 nas 5 sementes) e o token mais atendido só foi o mais influente em 0% a 15% dos spams",
                    "Porque a atenção só olha para o primeiro token da frase",
                ],
                "correta": "Porque a correlação entre atenção recebida e influência real foi fraca e instável (-0,27 a +0,51 nas 5 sementes) e o token mais atendido só foi o mais influente em 0% a 15% dos spams",
                "explicacao": "A atenção mostra de onde informação foi buscada, mas depois dela ainda existem camadas densas, conexões residuais e média dos tokens — por isso um analista deve exigir ablação ou métodos próprios de atribuição.",
            },
            {
                "pergunta": "Na fórmula Attention(Q, K, V) = softmax(Q·Kᵀ / √d_k) · V, qual é o papel do Positional Encoding fora dessa fórmula?",
                "opcoes": [
                    "Reduzir o custo quadrático O(n²) para custo constante",
                    "Injetar a ordem das palavras nos embeddings, já que a Self-Attention pura trata a frase como um conjunto sem posição",
                    "Substituir a função Softmax por Sigmoid",
                ],
                "correta": "Injetar a ordem das palavras nos embeddings, já que a Self-Attention pura trata a frase como um conjunto sem posição",
                "explicacao": "Sem codificação posicional, 'O gato comeu o rato' e 'rato o comeu gato O' produziriam o mesmo conjunto de produtos escalares na Self-Attention.",
            },
            {
                "pergunta": "Por que dobrar o tamanho da janela de contexto em um Transformer padrão torna a atenção muito mais cara?",
                "opcoes": [
                    "Porque cada token é comparado com todos os outros — o custo da matriz de atenção cresce com o quadrado do contexto O(n²)",
                    "Porque o vocabulário dobra de tamanho automaticamente",
                    "Porque a GPU volta a processar palavra por palavra como uma RNN",
                ],
                "correta": "Porque cada token é comparado com todos os outros — o custo da matriz de atenção cresce com o quadrado do contexto O(n²)",
                "explicacao": "Sair de 512 para 16.384 tokens (32× mais texto) multiplica o custo da matriz de atenção por 32² = 1.024×.",
            },
            {
                "pergunta": "Ao rodar o NER pré-treinado (BERT multilíngue) no relato de incidente da Acme Corp, o que o modelo deixou passar?",
                "opcoes": [
                    "Deixou passar os nomes de pessoas (João Silva e Maria Souza)",
                    "Deixou passar o malware (Emotet), o endereço IP (203.0.113.7) e a vulnerabilidade (CVE-2099-0001), que não fazem parte das categorias genéricas PER/ORG/LOC",
                    "Deixou passar apenas a cidade de Lisboa",
                ],
                "correta": "Deixou passar o malware (Emotet), o endereço IP (203.0.113.7) e a vulnerabilidade (CVE-2099-0001), que não fazem parte das categorias genéricas PER/ORG/LOC",
                "explicacao": "Modelos gerais só reconhecem o que aprenderam no treino. Em cibersegurança, artefatos com formato fixo (IP, CVE, hash) são extraídos com regex ou modelos especializados em Threat Intelligence.",
            },
        ]

        acertos = 0
        respondidas = 0
        for idx, q in enumerate(quiz_items, 1):
            choice = st.radio(
                f"**{idx}. {q['pergunta']}**",
                options=q["opcoes"],
                index=None,
                key=f"d7_quiz_{idx}",
            )
            if choice is not None:
                respondidas += 1
                if choice == q["correta"]:
                    acertos += 1
                    st.success(f"**Correto.** {q['explicacao']}")
                else:
                    st.error(f"**Incorreto.** Resposta certa: **{q['correta']}**. {q['explicacao']}")

        if respondidas > 0:
            st.info(f"**Seu placar até agora:** {acertos} de {respondidas} respondidas corretas (total: {len(quiz_items)} perguntas).")
        else:
            st.info(
                "**Para levar da Demo 7:** arquitetura maior não vence sozinha com poucos dados · "
                "uma semente isolada engana · atenção é pista, não prova · modelos pré-treinados gerais têm pontos cegos em segurança."
            )


def render_app() -> None:
    st.set_page_config(
        page_title="Demo 7 — Atenção (Q, K, V), Transformers & Spam por SMS",
        page_icon="⚡",
        layout="wide",
    )
    bundle = load_transformer_bundle()
    meta = bundle["meta"]
    init_state(bundle)

    st.markdown(
"""<style>
.block-container { padding-top: 1.8rem; padding-bottom: 2rem; }
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(6, minmax(0, 1fr));
    gap: 10px;
    margin: 8px 0 14px;
    width: 100%;
}
@media (max-width: 1024px) { .kpi-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
@media (max-width: 640px) {
    .block-container { padding-top: 1.1rem; padding-left: 0.9rem; padding-right: 0.9rem; }
    .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
}
.kpi-card {
    background: #161b26; border: 1px solid #2b354b; border-radius: 10px;
    padding: 10px 12px; min-width: 0; transition: opacity 0.2s ease, border-color 0.2s ease;
}
.kpi-card.kpi-focus {
    background: #1b1d26; border: 2px solid #f59e0b; box-shadow: 0 0 0 3px rgba(245, 158, 11, 0.22);
}
.kpi-card.kpi-dim { opacity: 0.42; }
.kpi-top { display: flex; justify-content: space-between; align-items: center; gap: 4px; }
.kpi-tag {
    background: #3b2806; border: 1px solid #f59e0b; color: #fde68a;
    font-size: 0.58rem; font-weight: 700; padding: 1px 5px; border-radius: 999px; white-space: nowrap;
}
.kpi-lbl { font-size: 0.72rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.03em; font-weight: 600; }
.kpi-val { font-size: 1.38rem; font-weight: 700; line-height: 1.2; margin: 3px 0 2px; font-variant-numeric: tabular-nums; color: #f8fafc; }
.kpi-val.accent { color: #38bdf8; }
.kpi-val.good { color: #4ade80; }
.kpi-val.bad { color: #fb7185; }
.kpi-val.warn { color: #fbbf24; }
.kpi-sub { font-size: 0.72rem; color: #94a3b8; line-height: 1.25; }

.gloss-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; margin: 6px 0 12px; }
@media (max-width: 1024px) { .gloss-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
@media (max-width: 640px) { .gloss-grid { grid-template-columns: minmax(0, 1fr); } }
.gloss-card {
    background: #131b2e; border: 1px solid #263554; border-radius: 9px;
    padding: 8px 10px; font-size: 0.78rem; line-height: 1.32; color: #cbd5e1;
}
.gloss-card strong { color: #38bdf8; display: block; margin-bottom: 2px; font-size: 0.8rem; }

.verdict-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; margin: 8px 0 12px; }
@media (max-width: 720px) { .verdict-grid { grid-template-columns: minmax(0, 1fr); } }
.verdict-card {
    background: #161b26; border: 1px solid #2b354b; border-radius: 10px; padding: 10px 12px;
}
.verdict-card.spam { border-color: #f43f5e; background: #221218; }
.verdict-card.ham { border-color: #22c55e; background: #102018; }
.verdict-title { font-size: 0.78rem; color: #94a3b8; text-transform: uppercase; font-weight: 700; }
.verdict-prob { font-size: 1.5rem; font-weight: 700; color: #f8fafc; font-variant-numeric: tabular-nums; margin: 2px 0; }
.verdict-sub { font-size: 0.78rem; color: #cbd5e1; }

[class*="st-key-btn_guide"] button {
    background: #172a46 !important; border-color: #38bdf8 !important; color: #e0f2fe !important;
}
[class*="st-key-btn_guide"] button:hover {
    background: #1e3a5f !important; border-color: #7dd3fc !important;
}
[class*="st-key-btn_tour"] button {
    background: #362506 !important; border-color: #f59e0b !important; color: #fef3c7 !important; font-weight: 600 !important;
}
[class*="st-key-btn_tour"] button:hover {
    background: #4b3308 !important; border-color: #fbbf24 !important;
}
.tour-bar {
    background: #231a08; border: 1.5px solid #f59e0b; border-left: 5px solid #f59e0b;
    border-radius: 10px; padding: 10px 14px; margin: 8px 0 10px;
}
.tour-bar-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 4px; }
.tour-bar-title { font-size: 0.94rem; font-weight: 700; color: #fef3c7; }
.tour-progress-bg { height: 6px; background: #3b2d13; border-radius: 999px; overflow: hidden; margin-top: 6px; }
.tour-progress-fg { height: 100%; background: linear-gradient(90deg, #f59e0b, #fbbf24); border-radius: 999px; }
.tour-spot {
    background: #211808; border: 1.5px dashed #f59e0b; border-left: 5px solid #f59e0b;
    border-radius: 10px; padding: 13px 16px; margin: 10px 0 12px;
}
.tour-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 7px; }
.tour-badge {
    background: #3b2806; border: 1px solid #f59e0b; color: #fde68a;
    font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em;
    padding: 3px 9px; border-radius: 999px;
}
.tour-step-pill { font-size: 0.76rem; color: #fcd34d; font-weight: 600; }
.tour-title { font-size: 1.02rem; font-weight: 700; color: #fffbeb; margin-bottom: 6px; }
.tour-body { font-size: 0.89rem; line-height: 1.52; color: #f1f5f9; margin-bottom: 9px; }
.tour-concept {
    background: rgba(245, 158, 11, 0.10); border-left: 3px solid #fbbf24; border-radius: 6px;
    padding: 8px 11px; font-size: 0.85rem; line-height: 1.5; color: #fef3c7;
}
.tour-mission {
    background: rgba(251, 191, 36, 0.14); border: 1px solid rgba(245, 158, 11, 0.45); border-radius: 6px;
    padding: 8px 11px; margin-top: 9px; font-size: 0.86rem; line-height: 1.48; color: #fffbeb;
}
</style>""",
        unsafe_allow_html=True,
    )

    st.title("⚡ Lab Interativo — Demo 7: Atenção (Q, K, V), Transformers & Spam por SMS")
    st.caption(
        "Material complementar de estudo baseado na **Aula 3 — AI & Robotics Trends** (MBA Cyber Security — FIAP), "
        "do **Prof. Dr. Ahirton Lopes** "
        "([repositório original](https://github.com/ahirtonlopes/AI-and-Robotics-Trends) · "
        "[notebook Demo 7](https://github.com/ahirtonlopes/AI-and-Robotics-Trends/blob/main/Notebooks/Demo7_Atencao_Transformers.ipynb)). "
        "Inferência, mapas de atenção e ablação rodando **ao vivo** no Mini Transformer treinado na SMS Spam Collection (UCI)."
    )

    try:
        classics = load_sms_and_classics()
    except (urllib.error.URLError, TimeoutError, OSError, zipfile.BadZipFile) as exc:
        st.error(
            f"Não foi possível baixar a base pública **SMS Spam Collection** do servidor da UCI no momento (`{exc}`). "
            "Tente recarregar a página em alguns segundos."
        )
        if st.button("🔄 Tentar novamente", type="primary"):
            load_sms_and_classics.clear()
        st.stop()

    # Identifica preset ativo
    lim_val = float(meta["seed42_limiar_tf"])
    cur_sms = st.session_state.sms_input
    cur_th = round(float(st.session_state.threshold), 2)
    active_preset = None
    if cur_sms == SAMPLE_SMS["spam_real"][1] and abs(cur_th - lim_val) < 0.015:
        active_preset = 1
    elif cur_sms == SAMPLE_SMS["evasion"][1] and abs(cur_th - lim_val) < 0.015:
        active_preset = 2
    elif cur_sms == SAMPLE_SMS["smishing"][1] and abs(cur_th - 0.25) < 0.015:
        active_preset = 3
    elif cur_sms == SAMPLE_SMS["ham_real"][1] and abs(cur_th - 0.85) < 0.015:
        active_preset = 4

    # Linha 1: Ferramentas de estudo
    tour_step = int(st.session_state.tour_step)
    s1, s2, s3 = st.columns([1.45, 1.35, 0.7])
    with s1:
        if tour_step == 0:
            st.button(
                "🧭 Tour Guiado (Passo a passo)",
                key="btn_tour_start",
                use_container_width=True,
                on_click=start_tour,
                help="Roteiro guiado em 8 passos: empate com Naive Bayes, atenção aprendida, evasão, custo FP/FN, ablação, envenenamento, Q/K/V e NER/Q&A.",
            )
        else:
            st.button(
                f"✖️ Encerrar Tour Guiado ({tour_step}/{TOUR_TOTAL_STEPS})",
                key="btn_tour_stop",
                use_container_width=True,
                on_click=end_tour,
                help="Sai do modo guiado e volta para exploração livre.",
            )
    with s2:
        if st.button("📘 Guia de Estudo & Quiz", key="btn_guide_d7", use_container_width=True, help="Abre conceitos completos de Transformers, manual do simulador e quiz de múltipla escolha."):
            show_study_guide()
    with s3:
        show_glossary = st.toggle("Glossário", key="toggle_glossary", value=False, help="Mostra os 8 termos-chave da Demo 7.")

    # Linha 2: 4 Cenários da aula
    b1, b2, b3, b4 = st.columns(4)
    with b1:
        st.button(
            "1. Spam Real (Limiar Val.)",
            key="p_btn_1",
            use_container_width=True,
            type="primary" if active_preset == 1 else "secondary",
            on_click=apply_preset,
            args=(1,),
            help="Testa um spam clássico real com o limiar calibrado na validação.",
        )
    with b2:
        st.button(
            "2. Evasão: fr3e + espaços (Ex. 1)",
            key="p_btn_2",
            use_container_width=True,
            type="primary" if active_preset == 2 else "secondary",
            on_click=apply_preset,
            args=(2,),
            help="Exercício 1: reescreve o golpe trocando palavras-chave para ver Naive Bayes, Regressão Logística e Transformer cederem.",
        )
    with b3:
        st.button(
            "3. Modo Banco: Limiar 0,25 (Ex. 2)",
            key="p_btn_3",
            use_container_width=True,
            type="primary" if active_preset == 3 else "secondary",
            on_click=apply_preset,
            args=(3,),
            help="Exercício 2: baixa o limiar para reduzir golpes entregues (FN), observando o aumento de falsos positivos (FP).",
        )
    with b4:
        st.button(
            "4. App Pessoal: Limiar 0,85 (Ex. 2)",
            key="p_btn_4",
            use_container_width=True,
            type="primary" if active_preset == 4 else "secondary",
            on_click=apply_preset,
            args=(4,),
            help="Exercício 2: sobe o limiar para 0,85 evitando bloquear SMS legítimo (menos FP), aceitando mais golpes passarem.",
        )

    if tour_step > 0:
        t_title = TOUR_META[tour_step]
        pct = int(round((tour_step / TOUR_TOTAL_STEPS) * 100))
        st.markdown(
            '<div class="tour-bar">'
            f'<div class="tour-bar-top"><span class="tour-bar-title">🧭 MODO TOUR GUIADO — Passo {tour_step} de {TOUR_TOTAL_STEPS}: {t_title}</span>'
            f'<a href="#tour-active-step" style="color:#fde68a;font-size:0.80rem;font-weight:700;text-decoration:underline;">Ir para o bloco em destaque ↓</a></div>'
            f'<div class="tour-progress-bg"><div class="tour-progress-fg" style="width:{pct}%;"></div></div>'
            '</div>',
            unsafe_allow_html=True,
        )

    glossary_slot = st.empty()
    if show_glossary:
        glossary_slot.markdown(
            '<div class="gloss-grid">'
            '<div class="gloss-card"><strong>Self-Attention (Q, K, V)</strong>Cada palavra busca (Query), anuncia (Key) e entrega conteúdo (Value) para todas as outras em paralelo.</div>'
            '<div class="gloss-card"><strong>Multi-Head Attention</strong>Várias cabeças (aqui 4) olham relações diferentes ao mesmo tempo e concatenam o resultado.</div>'
            '<div class="gloss-card"><strong>Positional Encoding</strong>Adiciona a posição (senos/cossenos ou vetor aprendido) porque a atenção pura não enxerga ordem.</div>'
            '<div class="gloss-card"><strong>Custo Quadrático O(n²)</strong>Comparar todos os tokens entre si multiplica o custo por 4× cada vez que o contexto dobra.</div>'
            '<div class="gloss-card"><strong>PR-AUC</strong>Área sob Precision × Recall em todos os limiares; mais fiel que acurácia quando spam é minoria (12,6%).</div>'
            '<div class="gloss-card"><strong>Ablação ([UNK])</strong>Troca cada token por desconhecido para medir o quanto a previsão realmente depende dele.</div>'
            '<div class="gloss-card"><strong>Spearman (ρ)</strong>Correlação de rankings (-1 a +1) entre atenção recebida e queda real de log-odds na ablação.</div>'
            '<div class="gloss-card"><strong>NER &amp; Q&amp;A Extrativo</strong>Modelos pré-treinados gerais acham pessoas/empresas, mas falham em malware, IP e CVE sem regex/treino específico.</div>'
            '</div>',
            unsafe_allow_html=True,
        )

    # Avaliação em tempo real no conjunto de teste (Seed 42) para o limiar ativo
    threshold = float(st.session_state.threshold)
    ev_tf_live = eval_binary_at_threshold(classics["yte"], bundle["pte42_tf"], threshold)
    ev_nb_live = eval_binary_at_threshold(classics["yte"], classics["pte_nb"], threshold)
    ev_lr_live = eval_binary_at_threshold(classics["yte"], classics["pte_lr"], threshold)
    sms_res = analyze_single_sms(st.session_state.sms_input, bundle, classics)

    spam_pct = meta["n_spam_unique"] / meta["n_unique"]
    st.info(
        f"**Base SMS Spam Collection (UCI):** {fmt_int(meta['n_raw'])} mensagens lidas → **{fmt_int(meta['n_dup'])} repetidas removidas** "
        f"({meta['n_dup_spam']} spam, {meta['n_dup_ham']} ham) → **{fmt_int(meta['n_unique'])} únicas** ({meta['n_spam_unique']} spam = `{spam_pct:.1%}`) · "
        f"Divisão `70/15/15` ({fmt_int(meta['n_train'])} / {meta['n_valid']} / {meta['n_test']}) · "
        f"**Mini Transformer:** `{fmt_int(meta['n_params'])}` parâmetros (2 blocos, 4 cabeças, `d_model=64`)."
    )

    # Histórico da sessão (colunas fixas!)
    sms_preview = st.session_state.sms_input.strip().replace("\n", " ")[:44] + ("…" if len(st.session_state.sms_input.strip()) > 44 else "")
    sig = (round(threshold, 2), st.session_state.sms_input.strip())
    if st.session_state.last_sig != sig:
        st.session_state.last_sig = sig
        st.session_state.history.insert(0, {
            "Limiar": f"{threshold:.2f}",
            "TF F1 (Teste)": f"{ev_tf_live['f1']:.3f}",
            "TF FP / FN": f"{ev_tf_live['fp']} / {ev_tf_live['fn']}",
            "SMS testado": sms_preview,
            "P(spam) TF": f"{sms_res['p_tf']:.1%}",
            "P(spam) NB": f"{sms_res['p_nb']:.1%}",
            "P(spam) LR": f"{sms_res['p_lr']:.1%}",
        })
        st.session_state.history = st.session_state.history[:12]

    # PASSO 1 DO TOUR — acima dos 6 KPIs
    kpi_focus: set[str] | None = None
    if tour_step == 1:
        kpi_focus = {"tf5", "nb5", "rho", "top1"}
        render_tour_card(
            step=1,
            badge="👇 Olhe os 4 cartões destacados em âmbar logo abaixo",
            title="As duas conclusões centrais da Demo 7: empate técnico & atenção ≠ explicação",
            body_html=(
                "Antes de mergulhar nos detalhes, olhe os números reais das <strong>5 sementes</strong> nos blocos destacados abaixo:<br>"
                "• <strong>Transformer F1 (0,957 ± 0,012) vs Naive Bayes (0,947 ± 0,013):</strong> com apenas 3,6 mil mensagens, um Transformer treinado do zero <strong>empata tecnicamente</strong> com um Naive Bayes de milissegundos (diferença de ~1 mensagem entre 98 spams!).<br>"
                "• <strong>Atenção × Influência (ρ = 0,135; Top-1 = 8,3%):</strong> o token que mais recebe atenção quase nunca é o que mais influencia a decisão — vamos provar isso ao vivo nos próximos passos."
            ),
            concept_html=(
                "<strong>Regra de engenharia de IA em segurança:</strong> arquitetura mais complexa não vence automaticamente. Sem volume massivo ou pré-treino, um modelo clássico bem calibrado compete de igual para igual com custo computacional muito menor."
            ),
        )

    render_kpi_grid(meta, ev_tf_live, threshold, focus_keys=kpi_focus)

    # PASSOS 2 e 3 DO TOUR — acima da Seção 1 (Laboratório de Evasão & Atenção Aprendida ao Vivo)
    if tour_step == 2:
        safe_attn_tok = html.escape(sms_res["top_attn_tok"])
        safe_inf_tok = html.escape(sms_res["top_inf_tok"])
        render_tour_card(
            step=2,
            badge="👇 Veja as 3 previsões ao vivo, o mapa de atenção e o gráfico de ablação abaixo",
            title="Atenção aprendida ao vivo + Teste de Ablação ([UNK]) em um spam real",
            body_html=(
                f"O SMS carregado abaixo passou <strong>agora mesmo</strong> pelos 3 modelos: Mini Transformer (<strong>{sms_res['p_tf']:.1%}</strong>), Naive Bayes (<strong>{sms_res['p_nb']:.1%}</strong>) e Regressão Logística (<strong>{sms_res['p_lr']:.1%}</strong>).<br><br>"
                f"Compare os dois gráficos lado a lado:<br>"
                f"• <strong>Esquerda (Mapa de Atenção):</strong> mostra para quais tokens (colunas) cada palavra (linhas) olhou na última camada.<br>"
                f"• <strong>Direita (Ablação [UNK]):</strong> trocamos cada token por desconhecido e medimos a queda real do <em>log-odds</em>. "
                f"Aqui o token mais atendido foi <code>{safe_attn_tok}</code>, enquanto o mais influente na ablação foi <code>{safe_inf_tok}</code>!"
            ),
            concept_html=(
                "<strong>Por que usar log-odds na ablação?</strong> Quando <code>P(spam)</code> está perto de 99,9%, remover 1 palavra mal move a probabilidade (saturação da sigmoide), mas o <em>log-odds</em> mostra exatamente quanto sinal foi perdido."
            ),
            mission_html="Experimente trocar o seletor <strong>Cabeça de atenção</strong> abaixo para ver <code>Cabeça 1</code>, <code>Cabeça 2</code>, <code>Cabeça 3</code> e <code>Cabeça 4</code> separadamente.",
        )
    elif tour_step == 3:
        render_tour_card(
            step=3,
            badge="👇 Preset 2 ativo (Evasão — Exercício 1) · Compare os 3 cartões de veredito abaixo",
            title="Exercício 1: Evasão ao vivo (<code>fr3e</code>, espaços e sinônimos) — quem cede primeiro?",
            body_html=(
                f"Reescrevemos o mesmo golpe trocando <code>FREE</code> por <code>fr3e</code>, <code>CLAIM</code> por <code>C L A I M</code> e substituindo palavras-chave por sinônimos comuns.<br>"
                f"Olhe os 3 vereditos abaixo (limiar <strong>{threshold:.2f}</strong>) — <strong>todos os 3 modelos liberaram o golpe como legítimo</strong>:<br>"
                f"• <strong>Mini Transformer:</strong> caiu de 100% para <strong>{sms_res['p_tf']:.1%}</strong><br>"
                f"• <strong>Naive Bayes (TF-IDF):</strong> despencou para <strong>{sms_res['p_nb']:.1%}</strong><br>"
                f"• <strong>Regressão Logística (TF-IDF):</strong> despencou para <strong>{sms_res['p_lr']:.1%}</strong><br>"
                "Palavras fora do vocabulário viram <code>[UNK]</code> no Transformer e somem do TF-IDF — mostrando na prática a fragilidade de filtros lexicais contra evasão (tema que aprofundaremos na Demo 9)."
            ),
            concept_html=(
                "<strong>Por que a pontuação virou token no notebook?</strong> No pré-processamento do Transformer, símbolos como <code>!</code>, <code>£</code> e <code>/</code> são mantidos como tokens porque são pistas fortes em smishing."
            ),
            mission_html="Edite o texto abaixo você mesmo (por exemplo, recoloque <code>URGENT! £1000 FREE</code> ou baixe o limiar para 0,25) e veja os 3 modelos e o mapa de atenção reagirem na hora.",
        )

    # Seção 1: Laboratório de Evasão, Atenção Aprendida & Ablação ao Vivo
    st.subheader("1. Teste de Evasão (Ex. 1), Mapa de Atenção Aprendida & Ablação [UNK] ao Vivo")
    qb1, qb2, qb3, qb4 = st.columns(4)
    with qb1:
        st.button("📩 Spam clássico", key="s_btn_1", use_container_width=True, on_click=set_sms_sample, args=("spam_real",))
    with qb2:
        st.button("🕵️ Evasão (fr3e + espaços)", key="s_btn_2", use_container_width=True, on_click=set_sms_sample, args=("evasion",))
    with qb3:
        st.button("🏦 Smishing bancário", key="s_btn_3", use_container_width=True, on_click=set_sms_sample, args=("smishing",))
    with qb4:
        st.button("✅ SMS legítimo (ham)", key="s_btn_4", use_container_width=True, on_click=set_sms_sample, args=("ham_real",))

    t_col, h_col = st.columns([2.2, 1.0])
    with t_col:
        st.text_area(
            "Digite ou edite um SMS em inglês para testar nos 3 modelos ao vivo:",
            key="sms_input",
            height=78,
            help="Os 3 modelos foram treinados na base UCI SMS Spam Collection (em inglês). Troque palavras (ex.: FREE -> fr3e) para testar evasão!",
        )
    with h_col:
        head_choice = st.selectbox(
            "Cabeça de atenção (última camada)",
            options=["mean", "0", "1", "2", "3"],
            format_func=lambda v: "Média das 4 cabeças" if v == "mean" else f"Cabeça {int(v) + 1} (individual)",
            key="head_choice",
        )

    if sms_res["was_empty"]:
        st.caption("Campo vazio detectado — avaliando mensagem padrão `hello` até você digitar um SMS.")
    elif sms_res["was_truncated"]:
        st.caption(f"Mensagem com `{sms_res['total_tokens']}` tokens foi truncada para o limite de `{MAXLEN}` tokens do Mini Transformer.")

    # Vereditos lado a lado dos 3 modelos no limiar ativo
    v_items = [
        ("Mini Transformer (NumPy · ao vivo)", sms_res["p_tf"]),
        ("Naive Bayes (TF-IDF)", sms_res["p_nb"]),
        ("Regressão Logística (TF-IDF)", sms_res["p_lr"]),
    ]
    v_parts = ['<div class="verdict-grid">']
    for name, prob in v_items:
        is_spam = prob >= threshold
        cls = "verdict-card spam" if is_spam else "verdict-card ham"
        badge_txt = f"🚨 BLOQUEADO (SPAM · ≥ {threshold:.2f})" if is_spam else f"✅ LIBERADO (HAM · < {threshold:.2f})"
        v_parts.append(
            f'<div class="{cls}">'
            f'<div class="verdict-title">{name}</div>'
            f'<div class="verdict-prob">{prob:.1%}</div>'
            f'<div class="verdict-sub">{badge_txt}</div>'
            '</div>'
        )
    v_parts.append("</div>")
    st.markdown("".join(v_parts), unsafe_allow_html=True)

    fig_att = plot_attention_and_ablation(sms_res, head_choice)
    st.pyplot(fig_att, use_container_width=True)
    plt.close(fig_att)

    with st.expander("🔎 Ver tabela completa de tokens: Atenção Recebida vs Queda na Ablação ([UNK])", expanded=False):
        st.dataframe(
            sms_res["abl_df"].sort_values("Influência (Δ log-odds)", ascending=False),
            hide_index=True,
            use_container_width=True,
        )

    # PASSO 4 DO TOUR — acima da Seção 2 (Limiar de Custo FP/FN & 5 Sementes)
    if tour_step == 4:
        render_tour_card(
            step=4,
            badge="👇 Preset 3 ativo (Modo Banco · Limiar 0,25) — ajuste o limiar e compare as 5 sementes abaixo",
            title="Exercício 2: Custo do erro (FP × FN) & Por que 1 execução isolada engana",
            body_html=(
                f"No <strong>Modo Banco (Limiar {threshold:.2f})</strong>, o Mini Transformer reduz golpes que passam (FN) para <strong>{ev_tf_live['fn']}</strong>, mas eleva bloqueios indevidos de SMS legítimos (FP) para <strong>{ev_tf_live['fp']}</strong>.<br>"
                "Em um app de mensagens pessoais, bloquear SMS legítimo irrita o usuário (pede limiar mais alto, ex.: <code>0,85</code>); em um banco prevenindo fraude, deixar passar smishing custa muito mais caro.<br><br>"
                "Olhe também o gráfico <strong>F1 por semente</strong> abaixo: na <strong>Seed 42</strong> isolada o Naive Bayes (<code>0,948</code>) vence o Transformer (<code>0,922</code>), mas nas <strong>5 sementes (1 a 5)</strong> o Transformer média <code>0,957</code> contra <code>0,947</code> — empate técnico!"
            ),
            concept_html=(
                "<strong>Regra de validação:</strong> no teste há apenas <strong>98 spams</strong> — 1 ou 2 mensagens trocam quem fica em 1º lugar. Por isso repetimos com múltiplas sementes e olhamos média e desvio padrão."
            ),
            mission_html="Clique nos botões rápidos abaixo (<code>Banco 0,25</code>, <code>Validação</code>, <code>App Pessoal 0,85</code>) ou arraste o slider para sentir o trade-off FP × FN nos 3 modelos.",
        )

    # Seção 2: Limiar de Custo (Ex. 2) + Comparação 1 Semente vs 5 Sementes
    st.subheader("2. Custo do Erro / Limiar (Ex. 2) & Comparação: 1 Semente vs 5 Sementes")
    tc1, tc2, tc3, tc4 = st.columns([2.2, 0.85, 0.9, 0.95])
    with tc1:
        st.slider(
            "Limiar de decisão P(spam) ≥ limiar (atualiza Seed 42 e o detector ao vivo acima)",
            min_value=0.05,
            max_value=0.95,
            step=0.01,
            key="threshold",
        )
    with tc2:
        st.button("🏦 Banco (0,25)", key="th_bank", use_container_width=True, on_click=set_threshold, args=(0.25,))
    with tc3:
        st.button(f"⚖️ Validação ({lim_val:.2f})", key="th_val", use_container_width=True, on_click=set_threshold, args=(lim_val,))
    with tc4:
        st.button("💬 App Pessoal (0,85)", key="th_chat", use_container_width=True, on_click=set_threshold, args=(0.85,))

    live_comp_df = pd.DataFrame([
        {
            "Modelo (Teste Seed 42 · 776 msgs)": "Mini Transformer (do zero)",
            "Limiar": f"{threshold:.2f}",
            "Precision": f"{ev_tf_live['precision']:.3f}",
            "Recall": f"{ev_tf_live['recall']:.3f}",
            "F1": f"{ev_tf_live['f1']:.3f}",
            "PR-AUC": f"{ev_tf_live['prauc']:.3f}",
            "FP (bloqueio indevido)": ev_tf_live["fp"],
            "FN (golpe passou)": ev_tf_live["fn"],
        },
        {
            "Modelo (Teste Seed 42 · 776 msgs)": "Naive Bayes (TF-IDF)",
            "Limiar": f"{threshold:.2f}",
            "Precision": f"{ev_nb_live['precision']:.3f}",
            "Recall": f"{ev_nb_live['recall']:.3f}",
            "F1": f"{ev_nb_live['f1']:.3f}",
            "PR-AUC": f"{ev_nb_live['prauc']:.3f}",
            "FP (bloqueio indevido)": ev_nb_live["fp"],
            "FN (golpe passou)": ev_nb_live["fn"],
        },
        {
            "Modelo (Teste Seed 42 · 776 msgs)": "Regressão Logística (TF-IDF)",
            "Limiar": f"{threshold:.2f}",
            "Precision": f"{ev_lr_live['precision']:.3f}",
            "Recall": f"{ev_lr_live['recall']:.3f}",
            "F1": f"{ev_lr_live['f1']:.3f}",
            "PR-AUC": f"{ev_lr_live['prauc']:.3f}",
            "FP (bloqueio indevido)": ev_lr_live["fp"],
            "FN (golpe passou)": ev_lr_live["fn"],
        },
    ])
    st.dataframe(live_comp_df, hide_index=True, use_container_width=True)
    nb_lim42 = meta["seed42_baselines"]["Naive Bayes (TF-IDF)"]["limiar"]
    lr_lim42 = meta["seed42_baselines"]["Regressão Logística (TF-IDF)"]["limiar"]
    st.caption(
        f"Acima, os 3 modelos compartilham o mesmo limiar do slider (`{threshold:.2f}`) para comparar sensibilidade. "
        f"Na Seed 42 com limiar calibrado individualmente na validação (`NB {nb_lim42:.2f}`, `LR {lr_lim42:.2f}`, `TF {lim_val:.2f}`), "
        f"os F1 são: NB `{meta['seed42_baselines']['Naive Bayes (TF-IDF)']['f1']:.3f}`, "
        f"LR `{meta['seed42_baselines']['Regressão Logística (TF-IDF)']['f1']:.3f}` e TF `{meta['seed42_tf']['f1']:.3f}`."
    )

    c5a, c5b = st.columns([1.25, 1.0])
    with c5a:
        fig_5s = plot_five_seeds_f1(meta["five_seeds"])
        st.pyplot(fig_5s, use_container_width=True)
        plt.close(fig_5s)
    with c5b:
        df5 = pd.DataFrame(meta["five_seeds"])
        sum5 = (
            df5.groupby("modelo", as_index=False)
            .agg(
                F1_média=("f1", "mean"),
                F1_dp=("f1", "std"),
                PR_AUC=("prauc", "mean"),
                FP_méd=("fp", "mean"),
                FN_méd=("fn", "mean"),
            )
            .sort_values("F1_média", ascending=False)
        )
        sum5["F1 (média ± dp)"] = sum5.apply(lambda r: f"{r['F1_média']:.3f} ± {r['F1_dp']:.3f}", axis=1)
        sum5["PR-AUC"] = sum5["PR_AUC"].map(lambda v: f"{v:.3f}")
        sum5["FP / FN méd."] = sum5.apply(lambda r: f"{r['FP_méd']:.1f} / {r['FN_méd']:.1f}", axis=1)
        st.dataframe(
            sum5[["modelo", "F1 (média ± dp)", "PR-AUC", "FP / FN méd."]].rename(columns={"modelo": "Modelo (5 sementes)"}),
            hide_index=True,
            use_container_width=True,
        )
        st.caption(
            "Com limiar escolhido na validação de cada semente, o Mini Transformer empata tecnicamente com Naive Bayes e Regressão Logística."
        )

    # PASSOS 5 e 6 DO TOUR — acima da Seção 3 (Ablação nas 5 Sementes + Dados Envenenados Ex. 3)
    if tour_step == 5:
        render_tour_card(
            step=5,
            badge="👇 Olhe a tabela de ablação nas 5 sementes à esquerda abaixo",
            title="Atenção NÃO é explicação: Spearman e Top-1 nas 5 sementes",
            body_html=(
                "Na tabela da esquerda abaixo, repetimos o teste de ablação (<code>[UNK]</code>) em ~40 spams de teste para cada uma das 5 sementes:<br>"
                "• A correlação de Spearman (<code>ρ</code>) entre atenção recebida e influência real oscilou de <strong>-0,274 a +0,509</strong>.<br>"
                "• O token mais atendido só coincidiu com o token mais influente em <strong>0% a 15%</strong> das mensagens!<br><br>"
                "Isso não é bug: depois da camada de atenção ainda há conexões residuais, camadas Feed-Forward e a média de todos os tokens antes da decisão."
            ),
            concept_html=(
                "<strong>Consequência para SOC (Exercício 6):</strong> nunca aceite apenas um mapa de atenção colorido como justificativa de um bloqueio — exija teste de ablação ou métodos validados de atribuição."
            ),
            mission_html="Verificação rápida antes de avançar para o Exercício 3 (Envenenamento):",
        )
        q5_ans = st.radio(
            "Resposta (Passo 5):",
            options=[
                "Se um token recebeu a maior atenção no mapa, ele é garantidamente o motivo principal do bloqueio",
                "Atenção mostra de onde informação foi buscada, mas não prova o que decidiu a saída; é preciso validar com ablação",
            ],
            index=None,
            key="tour_q5",
        )
        if q5_ans is not None:
            if q5_ans.startswith("Atenção"):
                st.success("**Correto.** Mapas de atenção são pistas exploratórias, não provas causais — nas 5 sementes o token mais atendido só foi o mais influente em 0%–15% dos spams. Avance ao **Passo 6**.")
            else:
                st.error("**Incorreto.** Olhe a coluna `Top-1 coincide` na tabela abaixo: nas sementes 2 e 3 foi `0%`, e no máximo chegou a `15%`.")
    elif tour_step == 6:
        render_tour_card(
            step=6,
            badge="👇 Olhe o gráfico de Dados Envenenados (Exercício 3) à direita abaixo",
            title="Exercício 3: Envenenamento de dados (invertendo 5% a 20% dos rótulos de spam)",
            body_html=(
                "Simulamos um atacante (ou erro sistemático de rotulagem) que consegue inverter <strong>5% (23 msgs)</strong>, <strong>10% (46 msgs)</strong> ou <strong>20% (91 msgs)</strong> dos spams do treino para <code>ham</code>:<br>"
                "• Com 5%–10% de inversão, a degradação parece discreta (e o limiar na validação mascara parte do dano), mas com <strong>20%</strong> o Recall do Transformer cai de <code>90,8%</code> para <strong><code>88,8%</code></strong> (F1 cai para <code>0,911</code> e golpes perdidos sobem de 9 para 11).<br>"
                "• Em produção, envenenamento direcionado a uma campanha específica (ex.: um novo golpe bancário marcado como legítimo por contas comprometidas) abre uma brecha silenciosa."
            ),
            concept_html=(
                "<strong>Defesa contra envenenamento:</strong> auditar quem pode rotular feedback de usuário ('não é spam'), monitorar quedas de Recall por campanha e separar dados curados de feedback aberto."
            ),
        )

    # Seção 3: Teste de Ablação (5 sementes) + Exercício 3 (Dados Envenenados)
    st.subheader("3. Teste de Ablação nas 5 Sementes & Envenenamento de Dados (Exercício 3)")
    c3a, c3b = st.columns([1.0, 1.15])
    with c3a:
        abl_df5 = pd.DataFrame(meta["five_seeds_ablation"]).copy()
        abl_df5["spearman"] = abl_df5["spearman"].map(lambda v: f"{v:+.3f}")
        abl_df5["token_top_coincide"] = abl_df5["token_top_coincide"].map(lambda v: f"{v:.1%}")
        abl_df5.columns = ["Semente", "Épocas", "Spearman (ρ)", "Top-1 coincide", "Spams"]
        st.dataframe(abl_df5, hide_index=True, use_container_width=True)
        st.caption(
            f"Na Seed 42 (60 spams): `ρ = {meta['seed42_ablation']['spearman']:+.3f}` e `Top-1 = {meta['seed42_ablation']['token_top_coincide']:.1%}`. "
            "Limites do teste: trocar 1 token por vez não captura evidência redundante (várias palavras repetindo o mesmo sinal)."
        )
    with c3b:
        fig_p = plot_poisoning(meta["poisoning"])
        st.pyplot(fig_p, use_container_width=True)
        plt.close(fig_p)

    # PASSO 7 DO TOUR — acima da Seção 4 (Mecânica do Transformer: Q/K/V, Positional Encoding & O(n²))
    if tour_step == 7:
        render_tour_card(
            step=7,
            badge="👇 Olhe os 3 diagramas matemáticos do Transformer abaixo",
            title="Por baixo do capô: Q/K/V, Positional Encoding e o custo quadrático O(n²)",
            body_html=(
                "Os 3 gráficos abaixo reproduzem as peças fundamentais construídas do zero nas Seções 3 a 8 e 10 do notebook:<br>"
                "• <strong>1. Softmax(Q·Kᵀ / √d_k):</strong> na frase <em>'O banco estava cheio de dinheiro'</em>, veja como <code>banco</code> e <code>dinheiro</code> dão alta atenção um ao outro (resolvendo o sentido financeiro, não ribeirinho).<br>"
                "• <strong>2. Positional Encoding:</strong> cada linha é uma assinatura única de senos e cossenos para que o Transformer saiba a ordem das palavras.<br>"
                "• <strong>3. Custo Quadrático O(n²):</strong> passar de 512 para 16.384 tokens multiplica o custo da matriz de atenção por <strong>1.024×</strong>!"
            ),
            concept_html=(
                "<strong>De onde vêm BERT e GPT?</strong> O <strong>BERT</strong> usa só o <em>Encoder</em> (entende texto bidirecionalmente — ideal para classificação/NER); "
                "a família <strong>GPT / Claude / Gemini</strong> usa o <em>Decoder</em> (com máscara causal para prever o próximo token)."
            ),
            mission_html="Troque o seletor <strong>Exemplo Q, K, V</strong> abaixo para <em>'Gato come peixe fresco' (vetores aleatórios)</em> e compare a matriz com o exemplo contextualizado de <em>'banco + dinheiro'</em>.",
        )

    # Seção 4: Mecânica do Transformer (Q/K/V, Positional Encoding, Custo Quadrático)
    st.subheader("4. Mecânica do Transformer: Q, K, V · Positional Encoding · Custo Quadrático O(n²)")
    toy_choice = st.selectbox(
        "Exemplo para visualizar Scaled Dot-Product Attention (Q, K, V)",
        options=["banco", "gato"],
        format_func=lambda v: (
            'Frase contextualizada: "O banco estava cheio de dinheiro" (embeddings didáticos)'
            if v == "banco"
            else 'Exemplo do notebook (Seção 5): "Gato come peixe fresco" (vetores aleatórios seed=42)'
        ),
        key="toy_qkv",
    )
    toy_toks, _, _, toy_w = compute_toy_qkv(toy_choice)
    pe_mat = compute_positional_encoding(50, 64)
    fig_mec = plot_mechanics_row(toy_toks, toy_w, pe_mat)
    st.pyplot(fig_mec, use_container_width=True)
    plt.close(fig_mec)

    # PASSO 8 DO TOUR — acima da Seção 5 (NER × Regex, Q&A, Exercícios 4–6 & Histórico)
    if tour_step == 8:
        render_tour_card(
            step=8,
            badge="👇 Último passo — Modelos pré-treinados (NER × Regex, Q&A), Atividade de Segurança e Histórico abaixo",
            title="Modelos pré-treinados em segurança: onde acertam e onde têm pontos cegos",
            body_html=(
                "Na prática de SOC, raramente treinamos um Transformer do zero — usamos modelos pré-treinados (Hugging Face). Mas observe os <strong>dois limites reais</strong> na Seção 5 abaixo:<br>"
                "• <strong>NER genérico (BERT multilíngue):</strong> identifica pessoas (<code>João Silva</code>, <code>Maria Souza</code>), empresa (<code>Acme Corp</code>) e cidade (<code>Lisboa</code>), mas <strong>não enxerga</strong> o malware (<code>Emotet</code>), o IP (<code>203.0.113.7</code>) nem a <code>CVE-2099-0001</code> — aí entram regex (executado ao vivo abaixo!) ou modelos especializados em Threat Intelligence.<br>"
                "• <strong>Q&A extrativo (RoBERTa-SQuAD2):</strong> acerta as 3 respostas sobre o aviso de CVE com escores brutos de apenas <strong>37% a 59%</strong> — escore bruto <em>não</em> é probabilidade de estar certo!"
            ),
            concept_html=(
                "<strong>Síntese da Demo 7:</strong> atenção conecta todas as palavras em paralelo (custo O(n²)) · com poucos dados, Transformer do zero empata com Naive Bayes · "
                "uma semente engana · atenção não é explicação causal · modelos gerais têm pontos cegos em jargão de cibersegurança."
            ),
            mission_html="Clique em <strong>🧠 Abrir Quiz no Guia de Estudo</strong> abaixo para testar os 6 conceitos ou em <strong>✖️ Sair do tour</strong> para exploração livre.",
        )

    # Seção 5: Modelos Pré-treinados em Segurança (Seção 9 do Notebook)
    st.subheader("5. Modelos Pré-treinados em Texto de Segurança: NER × Regex & Q&A Extrativo")
    c9a, c9b = st.columns(2)
    with c9a:
        st.markdown("**1) NER genérico (`bert-base-multilingual-cased-ner-hrl`) vs Regex ao vivo**")
        st.caption(f'Relato fictício do notebook: *"{INCIDENT_REPORT}"*')
        st.dataframe(pd.DataFrame(NER_REFERENCE_OUTPUT), hide_index=True, use_container_width=True)
        # Extração ao vivo via Regex do que o NER perdeu
        ips_found = re.findall(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", INCIDENT_REPORT)
        cves_found = re.findall(r"\bCVE-\d{4}-\d{4,7}\b", INCIDENT_REPORT)
        st.warning(
            f"**O que o NER genérico perdeu:** malware `Emotet`, IP `{', '.join(ips_found)}` e vulnerabilidade `{', '.join(cves_found)}`. "
            f"Com **Regex** extraímos na hora IP (`{', '.join(ips_found)}`) e CVE (`{', '.join(cves_found)}`), mas nomes de malware exigem dicionários ou NER treinado em Threat Intelligence."
        )
    with c9b:
        st.markdown("**2) Q&A extrativo (`deepset/roberta-base-squad2`) sobre aviso de CVE**")
        st.caption(f'Aviso fictício: *"{QA_ADVISORY}"*')
        st.dataframe(pd.DataFrame(QA_REFERENCE_OUTPUT), hide_index=True, use_container_width=True)
        st.info(
            "**Atenção ao escore de confiança:** as 3 respostas estão corretas mesmo com escores entre `~37%` e `~59%` — "
            "em segurança, um erro em *'qual versão corrige'* gera ação errada; valide sempre na fonte."
        )

    with st.expander("🔐 Exercícios 4, 5, 6 & Atividade de Segurança do Notebook (SOC, Pós-Lançamento, NER e RAG)", expanded=(tour_step == 8)):
        st.markdown(
            """
            - **Exercício 4 (Modelo pré-treinado — `distilbert-base-uncased`):** afinar (*fine-tuning*) um modelo pré-treinado em milhões de textos resolve a limitação dos 3,6 mil exemplos e tende a superar modelos clássicos em textos ambíguos ou ofuscados — ao custo de mais GPU e latência. No notebook (Célula 43), a inspeção das 12 camadas × 12 cabeças de um `bert-base-uncased` na frase *"The attacker sent a phishing link to the user"* mostra cabeças especializadas em contexto local e outras em relações de longa distância.
            - **Exercício 5 (Sequências de logs — HDFS Loghub):** os mesmos blocos de Transformer funcionam para logs de segurança (`~575 mil` blocos de log no HDFS, `16.838` anômalos), onde cada evento de sistema vira um token.
            - **Exercício 6 (Explicabilidade no SOC):** um analista **não** deve aceitar *"o modelo bloqueou por causa destas palavras"* olhando só o mapa de atenção. O correto é exigir **teste de ablação** ou métodos próprios de atribuição validados + contexto do cabeçalho/remetente.
            - **Atividade de Segurança 1 (Monitoramento pós-lançamento do filtro de SMS):** depois de ir para produção, acompanhar: (1) taxa de denúncias de spam por usuários (proxy de **falsos negativos / evasão**); (2) reclamações de bloqueios indevidos (proxy de **falsos positivos**); (3) aumento da taxa de tokens `[UNK]` (sinal de ofuscação como `fr3e` ou novos termos); e (4) auditorias periódicas de Recall e PR-AUC sobre amostras rotuladas.
            - **Atividade de Segurança 2 (Privacidade em NER):** um modelo de NER treinado sobre e-mails internos pode memorizar ou facilitar a extração em massa de dados pessoais (CPFs, nomes, cargos, relacionamentos corporativos, credenciais — risco direto de LGPD).
            - **Atividade de Segurança 3 (Risco em RAG — *Retrieval-Augmented Generation*):** como o documento recuperado entra diretamente no prompt do LLM, um atacante que consiga plantar texto malicioso em um ticket, e-mail ou página indexada pode executar **prompt injection indireto**, sequestrando o comportamento do assistente.
            - **Nota de integridade (Célula 44):** nunca cite quantidade de parâmetros de modelos fechados (como GPT-4, Gemini ou Claude) sem fonte oficial do fabricante — estimativas não publicadas não são dado verificado.
            """
        )

    st.subheader("Histórico de Experimentos (sua sessão)")
    st.dataframe(pd.DataFrame(st.session_state.history), hide_index=True, use_container_width=True)

    st.divider()
    st.caption(
        "**Créditos:** adaptado do material aberto do **Prof. Dr. Ahirton Lopes** — "
        "[ahirtonlopes/AI-and-Robotics-Trends](https://github.com/ahirtonlopes/AI-and-Robotics-Trends) "
        "(MBA em Cyber Security — FIAP, Aula 3). "
        "Base de dados: SMS Spam Collection — Almeida, Gómez Hidalgo & Yamakami (ACM DocEng, 2011), baixada da UCI em tempo de execução. "
        "Referência base: Vaswani et al. (2017, *Attention Is All You Need*). "
        "Código desta adaptação interativa em [ztgustavo/demo7-transformers-spam-lab](https://github.com/ztgustavo/demo7-transformers-spam-lab) "
        "sob [licença MIT](https://github.com/ztgustavo/demo7-transformers-spam-lab/blob/main/LICENSE)."
    )

    # Auto-scroll suave somente quando o passo do Tour muda
    if tour_step > 0 and st.session_state.tour_last_scrolled != st.session_state.tour_scroll_nonce:
        st.session_state.tour_last_scrolled = st.session_state.tour_scroll_nonce
        components.html(
            f"""
            <script>
            (function() {{
                var nonce = {int(st.session_state.tour_scroll_nonce)};
                setTimeout(function() {{
                    try {{
                        var el = window.parent.document.getElementById('tour-active-step');
                        if (el) {{
                            el.scrollIntoView({{behavior: 'smooth', block: 'start'}});
                        }}
                    }} catch (e) {{}}
                }}, 120);
            }})();
            </script>
            """,
            height=0,
        )


if __name__ == "__main__":
    render_app()
