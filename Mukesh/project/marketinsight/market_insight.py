#!/usr/bin/env python3
"""
MarketInsight — AI-Powered Stock Market Intelligence
=====================================================
MSc Machine Learning Project | National College of Ireland

Complete single-file implementation covering the full ML pipeline:
  Data Acquisition → EDA → Preprocessing → Training → Evaluation → RAG Chatbot

Usage:
    Training pipeline:  python market_insight.py
    Chatbot (after training):  streamlit run market_insight.py

API Keys Required:
    GOOGLE_API_KEY — Free from https://aistudio.google.com/
    (Set in .env file in the same directory)

Author: Sudeep | MSc AI 2026
"""

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 0: IMPORTS & CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════
import os, sys, re, time, json, pickle, warnings, copy
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from pathlib import Path
from collections import Counter

warnings.filterwarnings('ignore')

# Fix Windows console encoding for Unicode output (emojis, special chars)
try:
    if sys.stdout.encoding != 'utf-8':
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    if sys.stderr.encoding != 'utf-8':
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
except AttributeError:
    pass

# ── Scikit-learn ──
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    f1_score, precision_recall_fscore_support, roc_curve, auc,
    mean_absolute_error, mean_squared_error, r2_score
)
from sklearn.preprocessing import MinMaxScaler, LabelEncoder, label_binarize
from sklearn.utils.class_weight import compute_class_weight
from sklearn.calibration import CalibratedClassifierCV

# ── PyTorch ──
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ── Configuration ──
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

BASE_DIR   = Path(__file__).parent
DATA_DIR   = BASE_DIR / "data"
STOCK_DIR  = DATA_DIR / "stock_prices"
MODEL_DIR  = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

TICKERS        = ["NVDA", "AAPL", "MSFT", "GOOGL", "AMZN"]
PRIMARY_TICKER = "NVDA"

# Hyperparameters
TFIDF_MAX   = 10000
TFIDF_NGRAM = (1, 3)
VOCAB_SIZE  = 15000
MAX_SEQ     = 120
EMBED_DIM   = 128
HIDDEN      = 64
BATCH       = 32
EPOCHS_SENT = 80
EPOCHS_PRC  = 150
LOOKBACK    = 60

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
DPI = 150


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1: DIRECTORY SETUP
# ═══════════════════════════════════════════════════════════════════════════════
def setup_dirs():
    for d in [DATA_DIR, STOCK_DIR, MODEL_DIR, OUTPUT_DIR]:
        d.mkdir(parents=True, exist_ok=True)
    print("✅ Directories ready")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2: DATA ACQUISITION
# ═══════════════════════════════════════════════════════════════════════════════
def download_sentiment():
    """Download Financial PhraseBank from HuggingFace (zip + text parsing)."""
    print("\n" + "=" * 60)
    print("DOWNLOADING SENTIMENT DATASET - Financial PhraseBank")
    print("=" * 60)
    cache = DATA_DIR / "financial_phrasebank.csv"
    if cache.exists():
        print(f"   Cached: {cache}")
        df = pd.read_csv(cache)
    else:
        import urllib.request, zipfile, io
        print("   Downloading zip from HuggingFace ...")
        zip_url = ("https://huggingface.co/datasets/takala/financial_phrasebank/"
                   "resolve/main/data/FinancialPhraseBank-v1.0.zip")
        zip_path = DATA_DIR / "FinancialPhraseBank-v1.0.zip"
        urllib.request.urlretrieve(zip_url, zip_path)
        print(f"   Downloaded {zip_path.stat().st_size / 1024:.0f} KB")

        # Extract and parse Sentences_AllAgree.txt
        rows = []
        with zipfile.ZipFile(zip_path) as zf:
            # Find the AllAgree file inside
            target = None
            for name in zf.namelist():
                if "AllAgree" in name and name.endswith(".txt"):
                    target = name
                    break
            if target is None:
                # Try any .txt file
                for name in zf.namelist():
                    if name.endswith(".txt"):
                        target = name
                        break
            print(f"   Parsing: {target}")
            # Try multiple encodings
            raw = zf.read(target)
            for enc in ['utf-8', 'latin-1', 'iso-8859-1', 'cp1252']:
                try:
                    text = raw.decode(enc)
                    break
                except (UnicodeDecodeError, LookupError):
                    continue
            else:
                text = raw.decode('utf-8', errors='replace')

            for line in text.splitlines():
                line = line.strip()
                if not line:
                    continue
                # Format: "sentence text@sentiment_label"
                if '@' in line:
                    parts = line.rsplit('@', 1)
                    sent = parts[0].strip()
                    label = parts[1].strip().lower()
                    if label in ('positive', 'negative', 'neutral'):
                        rows.append({'sentence': sent, 'sentiment': label})

        df = pd.DataFrame(rows)
        # Add numeric label
        label_map = {"negative": 0, "neutral": 1, "positive": 2}
        df["label"] = df["sentiment"].map(label_map)
        df = df.dropna().reset_index(drop=True)
        df.to_csv(cache, index=False)
        print(f"   Saved -> {cache}")
    print(f"   {df.shape[0]} rows  |  Distribution:\n{df['sentiment'].value_counts().to_string()}")
    return df


def download_stocks():
    """Download 5-year OHLCV via yfinance."""
    print("\n" + "=" * 60)
    print("📥 DOWNLOADING STOCK DATA — yfinance")
    print("=" * 60)
    import yfinance as yf
    data = {}
    for t in TICKERS:
        fp = STOCK_DIR / f"{t}.csv"
        if fp.exists():
            print(f"   ✅ Cached {t}")
            d = pd.read_csv(fp, index_col=0, parse_dates=True)
        else:
            print(f"   Downloading {t} …")
            d = yf.download(t, period="5y", progress=False)
            if isinstance(d.columns, pd.MultiIndex):
                d.columns = d.columns.get_level_values(0)
            d.to_csv(fp)
        data[t] = d
    for t, d in data.items():
        print(f"   {t}: {len(d)} rows  |  {d.index[0].date()} → {d.index[-1].date()}")
    return data


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3: EXPLORATORY DATA ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
def eda_sentiment(df):
    print("\n" + "=" * 60)
    print("📊 EDA: SENTIMENT DATA")
    print("=" * 60)

    df["text_length"] = df["sentence"].str.len()
    df["word_count"]  = df["sentence"].str.split().str.len()

    stats = df[["text_length", "word_count"]].describe()
    stats.to_csv(OUTPUT_DIR / "sentiment_descriptive_stats.csv")
    print(stats.to_string())
    print(f"   Missing: {df.isnull().sum().sum()}  |  Dupes: {df.duplicated(subset='sentence').sum()}")

    C = {'negative': '#e74c3c', 'neutral': '#3498db', 'positive': '#2ecc71'}

    # Distribution bar + pie
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    cts = df["sentiment"].value_counts()
    cts.plot.bar(ax=ax[0], color=[C[c] for c in cts.index], edgecolor='black', lw=.5)
    ax[0].set_title("Class Distribution", fontweight='bold', fontsize=14)
    ax[0].set_ylabel("Count"); ax[0].tick_params(axis='x', rotation=0)
    for i, v in enumerate(cts):
        ax[0].text(i, v + 10, f"{v}\n({v/len(df)*100:.1f}%)", ha='center')
    ax[1].pie(cts, labels=cts.index, autopct='%1.1f%%', colors=[C[c] for c in cts.index],
              explode=[.05]*3, shadow=True, startangle=90)
    ax[1].set_title("Proportion", fontweight='bold', fontsize=14)
    plt.tight_layout(); plt.savefig(OUTPUT_DIR/"eda_sentiment_dist.png", dpi=DPI, bbox_inches='tight'); plt.close()
    print("   ✅ eda_sentiment_dist.png")

    # Text-length histograms
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    for s in C:
        sub = df[df.sentiment == s]
        ax[0].hist(sub.text_length, bins=30, alpha=.6, label=s, color=C[s], edgecolor='black', lw=.3)
        ax[1].hist(sub.word_count, bins=20, alpha=.6, label=s, color=C[s], edgecolor='black', lw=.3)
    ax[0].set_title("Char Length", fontweight='bold'); ax[0].legend()
    ax[1].set_title("Word Count", fontweight='bold'); ax[1].legend()
    plt.tight_layout(); plt.savefig(OUTPUT_DIR/"eda_text_length.png", dpi=DPI, bbox_inches='tight'); plt.close()
    print("   ✅ eda_text_length.png")

    # Word clouds
    try:
        from wordcloud import WordCloud
        fig, ax = plt.subplots(1, 3, figsize=(18, 5))
        for i, s in enumerate(["negative", "neutral", "positive"]):
            txt = " ".join(df[df.sentiment == s]["sentence"])
            cm = "Reds" if s == "negative" else ("Blues" if s == "neutral" else "Greens")
            wc = WordCloud(width=400, height=300, background_color="white",
                           max_words=100, colormap=cm).generate(txt)
            ax[i].imshow(wc, interpolation='bilinear'); ax[i].axis('off')
            ax[i].set_title(s.upper(), fontweight='bold', fontsize=14)
        plt.suptitle("Word Clouds", fontweight='bold', fontsize=16, y=1.02)
        plt.tight_layout(); plt.savefig(OUTPUT_DIR/"eda_wordclouds.png", dpi=DPI, bbox_inches='tight'); plt.close()
        print("   ✅ eda_wordclouds.png")
    except ImportError:
        print("   ⚠️ wordcloud not installed")

    # Boxplot
    fig, ax = plt.subplots(figsize=(10, 5))
    df.boxplot(column='word_count', by='sentiment', ax=ax, patch_artist=True, showmeans=True)
    ax.set_title("Word Count by Sentiment", fontweight='bold'); plt.suptitle("")
    plt.tight_layout(); plt.savefig(OUTPUT_DIR/"eda_boxplot.png", dpi=DPI, bbox_inches='tight'); plt.close()
    print("   ✅ eda_boxplot.png")
    return df


def eda_stock(all_data):
    print("\n" + "=" * 60)
    print("📊 EDA: STOCK PRICE DATA")
    print("=" * 60)

    # Normalised trends
    fig, ax = plt.subplots(figsize=(14, 7))
    for t, d in all_data.items():
        n = (d["Close"] / d["Close"].iloc[0]) * 100
        ax.plot(n.index, n.values, label=t, lw=1.5)
    ax.set_title("Normalised Price Trends (Base=100)", fontweight='bold', fontsize=14)
    ax.set_xlabel("Date"); ax.set_ylabel("Price"); ax.legend(fontsize=11); ax.grid(True, alpha=.3)
    plt.tight_layout(); plt.savefig(OUTPUT_DIR/"eda_price_trends.png", dpi=DPI, bbox_inches='tight'); plt.close()
    print("   ✅ eda_price_trends.png")

    # Primary stock deep dive
    p = all_data[PRIMARY_TICKER].copy()
    p["Returns"] = p["Close"].pct_change()
    p["MA20"]    = p["Close"].rolling(20).mean()
    p["MA50"]    = p["Close"].rolling(50).mean()
    p["Vol20"]   = p["Returns"].rolling(20).std() * np.sqrt(252)

    fig, ax = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
    ax[0].plot(p.index, p.Close, label="Close", lw=1.2)
    ax[0].plot(p.index, p.MA20, label="MA-20", lw=1, alpha=.7)
    ax[0].plot(p.index, p.MA50, label="MA-50", lw=1, alpha=.7)
    ax[0].set_title(f"{PRIMARY_TICKER} — Price & MAs", fontweight='bold'); ax[0].legend(); ax[0].grid(True, alpha=.3)
    ax[1].bar(p.index, p.Volume, color='steelblue', alpha=.5, width=2)
    ax[1].set_title("Volume", fontweight='bold'); ax[1].grid(True, alpha=.3)
    ax[2].hist(p.Returns.dropna(), bins=60, color='coral', edgecolor='black', alpha=.7, density=True)
    ax[2].axvline(0, color='k', ls='--'); ax[2].set_title("Daily Returns", fontweight='bold')
    plt.tight_layout(); plt.savefig(OUTPUT_DIR/"eda_primary_stock.png", dpi=DPI, bbox_inches='tight'); plt.close()
    print("   ✅ eda_primary_stock.png")

    # Volatility
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(p.index, p.Vol20, color='darkred', lw=1.2)
    ax.fill_between(p.index, 0, p.Vol20, alpha=.15, color='red')
    ax.set_title(f"{PRIMARY_TICKER} — 20-Day Annualised Volatility", fontweight='bold')
    plt.tight_layout(); plt.savefig(OUTPUT_DIR/"eda_volatility.png", dpi=DPI, bbox_inches='tight'); plt.close()
    print("   ✅ eda_volatility.png")

    # Correlation
    close = pd.DataFrame({t: d.Close for t, d in all_data.items()})
    rets  = close.pct_change().dropna()
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    sns.heatmap(close.corr(), annot=True, cmap='RdYlGn', ax=ax[0], fmt='.3f', lw=.5)
    ax[0].set_title("Price Correlation", fontweight='bold')
    sns.heatmap(rets.corr(), annot=True, cmap='RdYlGn', ax=ax[1], fmt='.3f', lw=.5)
    ax[1].set_title("Returns Correlation", fontweight='bold')
    plt.tight_layout(); plt.savefig(OUTPUT_DIR/"eda_correlation.png", dpi=DPI, bbox_inches='tight'); plt.close()
    print("   ✅ eda_correlation.png")

    # Stats table
    rows = []
    for t, d in all_data.items():
        r = d.Close.pct_change().dropna()
        rows.append({"Ticker": t, "Records": len(d),
                     "Min ($)": round(d.Close.min(), 2), "Max ($)": round(d.Close.max(), 2),
                     "Mean ($)": round(d.Close.mean(), 2), "Std ($)": round(d.Close.std(), 2),
                     "Mean Ret (%)": round(r.mean()*100, 4),
                     "Ann Vol (%)": round(r.std()*np.sqrt(252)*100, 2)})
    sdf = pd.DataFrame(rows); sdf.to_csv(OUTPUT_DIR/"stock_stats.csv", index=False)
    print(sdf.to_string(index=False)); print("   ✅ stock_stats.csv")

    # ADF test
    from statsmodels.tsa.stattools import adfuller
    r = adfuller(p.Close.dropna())
    adf = {"ADF": round(r[0], 4), "p-value": round(r[1], 6),
           "Stationary": "Yes" if r[1] < .05 else "No"}
    print(f"   ADF Test: {adf}")
    with open(OUTPUT_DIR/"adf_test.json", "w") as f: json.dump(adf, f, indent=2)
    return p


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4: PREPROCESSING
# ═══════════════════════════════════════════════════════════════════════════════
def clean_text(t):
    t = str(t).lower()
    t = re.sub(r'[^a-zA-Z\s]', ' ', t)
    return re.sub(r'\s+', ' ', t).strip()


class SimpleTokenizer:
    """Minimal word-level tokenizer (no TF/Keras dependency)."""
    def __init__(self, num_words=10000, oov_token="<OOV>"):
        self.num_words = num_words
        self.oov_token = oov_token
        self.word_index = {}
        self.oov_idx = 1

    def fit_on_texts(self, texts):
        freq = Counter()
        for t in texts:
            freq.update(t.split())
        self.word_index = {self.oov_token: self.oov_idx}
        for i, (w, _) in enumerate(freq.most_common(self.num_words - 1), 2):
            self.word_index[w] = i

    def texts_to_sequences(self, texts):
        seqs = []
        for t in texts:
            seqs.append([self.word_index.get(w, self.oov_idx) for w in t.split()])
        return seqs


def pad_sequences_np(seqs, maxlen, padding='post'):
    out = np.zeros((len(seqs), maxlen), dtype=np.int64)
    for i, s in enumerate(seqs):
        trunc = s[:maxlen]
        if padding == 'post':
            out[i, :len(trunc)] = trunc
        else:
            out[i, -len(trunc):] = trunc
    return out


def preprocess_sentiment(df):
    print("\n" + "=" * 60)
    print("⚙️  PREPROCESSING: SENTIMENT DATA")
    print("=" * 60)

    df["clean_text"] = df["sentence"].apply(clean_text)
    df = df[df.clean_text.str.len() > 0].reset_index(drop=True)

    le = LabelEncoder()
    df["label_enc"] = le.fit_transform(df["sentiment"])
    label_names = list(le.classes_)
    nc = len(label_names)

    X_tr, X_te, y_tr, y_te = train_test_split(
        df.clean_text, df.label_enc, test_size=.2,
        random_state=SEED, stratify=df.label_enc)
    print(f"   Train: {len(X_tr)} | Test: {len(X_te)}")

    # TF-IDF
    tfidf = TfidfVectorizer(max_features=TFIDF_MAX, ngram_range=TFIDF_NGRAM,
                            sublinear_tf=True, min_df=2)
    X_tr_tf = tfidf.fit_transform(X_tr)
    X_te_tf = tfidf.transform(X_te)
    print(f"   TF-IDF: {X_tr_tf.shape}")

    # Tokenise for DL
    tok = SimpleTokenizer(num_words=VOCAB_SIZE)
    tok.fit_on_texts(X_tr)
    X_tr_pad = pad_sequences_np(tok.texts_to_sequences(X_tr), MAX_SEQ)
    X_te_pad = pad_sequences_np(tok.texts_to_sequences(X_te), MAX_SEQ)
    vs = min(VOCAB_SIZE, len(tok.word_index) + 1)
    print(f"   Sequences: {X_tr_pad.shape}  (vocab={vs})")

    cw = compute_class_weight('balanced', classes=np.unique(y_tr), y=y_tr)
    cw_dict = dict(zip(np.unique(y_tr), cw))
    print(f"   Class weights: {cw_dict}")

    for nm, obj in [("tfidf.pkl", tfidf), ("tokenizer.pkl", tok), ("label_encoder.pkl", le)]:
        with open(MODEL_DIR/nm, "wb") as f: pickle.dump(obj, f)

    return dict(X_tr_tf=X_tr_tf, X_te_tf=X_te_tf,
                X_tr_pad=X_tr_pad, X_te_pad=X_te_pad,
                y_tr=y_tr.values, y_te=y_te.values,
                tfidf=tfidf, tokenizer=tok, le=le,
                cw=cw_dict, nc=nc, vs=vs, ln=label_names)


def preprocess_prices(pdf):
    print("\n" + "=" * 60)
    print("⚙️  PREPROCESSING: STOCK PRICE DATA")
    print("=" * 60)
    df = pdf.copy()
    df["Returns"] = df.Close.pct_change()
    df["MA5"]  = df.Close.rolling(5).mean()
    df["MA20"] = df.Close.rolling(20).mean()
    df["MA50"] = df.Close.rolling(50).mean()
    df["Vol"]  = df.Returns.rolling(20).std()
    delta = df.Close.diff()
    g = delta.where(delta > 0, 0).rolling(14).mean()
    l = (-delta.where(delta < 0, 0)).rolling(14).mean()
    df["RSI"]  = 100 - (100 / (1 + g / l))
    df["MACD"] = df.Close.ewm(span=12).mean() - df.Close.ewm(span=26).mean()
    df = df.dropna().reset_index(drop=True)

    feats = ["Close", "Volume", "MA5", "MA20", "MA50", "RSI", "MACD", "Vol"]
    sc = MinMaxScaler()
    scaled = sc.fit_transform(df[feats].values)
    with open(MODEL_DIR/"price_scaler.pkl", "wb") as f: pickle.dump(sc, f)

    X, y = [], []
    for i in range(LOOKBACK, len(scaled) - 1):
        X.append(scaled[i-LOOKBACK:i]); y.append(scaled[i, 0])
    X, y = np.array(X), np.array(y)
    sp = int(len(X) * .85)
    print(f"   Features: {feats}")
    print(f"   Sequences: {len(X)} | Train: {sp} | Test: {len(X)-sp}")
    return dict(X_tr=X[:sp], X_te=X[sp:], y_tr=y[:sp], y_te=y[sp:],
                sc=sc, feats=feats, df=df)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 5: PyTorch MODELS
# ═══════════════════════════════════════════════════════════════════════════════
class BiLSTMSentiment(nn.Module):
    """Conv1D + Bidirectional LSTM for sentiment classification."""
    def __init__(self, vocab, embed, hidden, nc, dropout=.3):
        super().__init__()
        self.emb = nn.Embedding(vocab, embed, padding_idx=0)
        self.drop1 = nn.Dropout(0.25)
        self.conv1 = nn.Conv1d(embed, 128, 5, padding=2)
        self.conv2 = nn.Conv1d(128, 64, 3, padding=1)
        self.lstm  = nn.LSTM(64, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=.2)
        self.bn    = nn.BatchNorm1d(hidden * 2)
        self.fc1   = nn.Linear(hidden * 2, 128)
        self.drop2 = nn.Dropout(dropout)
        self.fc2   = nn.Linear(128, 64)
        self.drop3 = nn.Dropout(.25)
        self.out   = nn.Linear(64, nc)

    def forward(self, x):
        x = self.drop1(self.emb(x))          # (B, S, E)
        x = x.permute(0, 2, 1)               # (B, E, S)
        x = torch.relu(self.conv1(x))         # (B, 128, S)
        x = torch.relu(self.conv2(x))         # (B, 64, S)
        x = x.permute(0, 2, 1)               # (B, S, 64)
        _, (h, _) = self.lstm(x)              # h: (2, B, H)
        x = torch.cat([h[0], h[1]], dim=1)   # (B, 2H)
        x = self.bn(x)
        x = self.drop2(torch.relu(self.fc1(x)))
        x = self.drop3(torch.relu(self.fc2(x)))
        return self.out(x)


class LSTMPrice(nn.Module):
    """Stacked LSTM for stock price regression."""
    def __init__(self, nf):
        super().__init__()
        self.lstm1 = nn.LSTM(nf, 128, batch_first=True)
        self.drop1 = nn.Dropout(.3)
        self.lstm2 = nn.LSTM(128, 64, batch_first=True)
        self.drop2 = nn.Dropout(.3)
        self.lstm3 = nn.LSTM(64, 32, batch_first=True)
        self.drop3 = nn.Dropout(.2)
        self.fc1   = nn.Linear(32, 16)
        self.fc2   = nn.Linear(16, 1)

    def forward(self, x):
        x, _ = self.lstm1(x); x = self.drop1(x)
        x, _ = self.lstm2(x); x = self.drop2(x)
        x, _ = self.lstm3(x); x = self.drop3(x)
        x = x[:, -1, :]
        x = torch.relu(self.fc1(x))
        return self.fc2(x).squeeze(-1)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 6: TRAINING
# ═══════════════════════════════════════════════════════════════════════════════
def train_svm(sd):
    print("\n" + "-" * 50); print("🤖 Training SVM …"); print("-" * 50)
    base = LinearSVC(class_weight='balanced', random_state=SEED, max_iter=20000, dual=True)
    grid = GridSearchCV(base, {'C': [.05, .1, .5, 1, 5, 10]},
                        cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                        scoring='f1_weighted', n_jobs=-1)
    t0 = time.time(); grid.fit(sd["X_tr_tf"], sd["y_tr"]); dt = time.time() - t0
    cal = CalibratedClassifierCV(grid.best_estimator_, cv=5)
    cal.fit(sd["X_tr_tf"], sd["y_tr"])
    print(f"   C={grid.best_params_['C']}  CV-F1={grid.best_score_:.4f}  {dt:.1f}s")
    with open(MODEL_DIR/"svm_model.pkl", "wb") as f: pickle.dump(cal, f)
    return cal, dt


def train_rf(sd):
    print("\n" + "-" * 50); print("Training Random Forest ..."); print("-" * 50)
    base = RandomForestClassifier(class_weight='balanced_subsample', random_state=SEED, n_jobs=-1)
    grid = GridSearchCV(base,
                        {'n_estimators': [500, 700, 1000], 'max_depth': [50, 80, None],
                         'min_samples_split': [2, 3], 'min_samples_leaf': [1, 2],
                         'max_features': ['sqrt', 'log2']},
                        cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                        scoring='f1_weighted', n_jobs=-1)
    t0 = time.time(); grid.fit(sd["X_tr_tf"], sd["y_tr"]); dt = time.time() - t0
    best = grid.best_estimator_
    print(f"   {grid.best_params_}  CV-F1={grid.best_score_:.4f}  {dt:.1f}s")

    # Feature importance
    fn = sd["tfidf"].get_feature_names_out()
    top = pd.DataFrame({'f': fn, 'i': best.feature_importances_}).nlargest(20, 'i')
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top.f, top.i, color='forestgreen', alpha=.85)
    ax.set_title("Top 20 Features — RF", fontweight='bold'); ax.invert_yaxis()
    plt.tight_layout(); plt.savefig(OUTPUT_DIR/"rf_features.png", dpi=DPI, bbox_inches='tight'); plt.close()
    print("   ✅ rf_features.png")
    with open(MODEL_DIR/"rf_model.pkl", "wb") as f: pickle.dump(best, f)
    return best, dt


def train_bilstm(sd):
    print("\n" + "-" * 50); print("🧠 Training BiLSTM (PyTorch) …"); print("-" * 50)

    X_tr = torch.LongTensor(sd["X_tr_pad"]).to(DEVICE)
    y_tr = torch.LongTensor(sd["y_tr"]).to(DEVICE)
    X_te = torch.LongTensor(sd["X_te_pad"]).to(DEVICE)

    # Validation split from training
    val_n = int(len(X_tr) * .12)
    X_val, y_val = X_tr[:val_n], y_tr[:val_n]
    X_tr2, y_tr2 = X_tr[val_n:], y_tr[val_n:]

    tr_ds = TensorDataset(X_tr2, y_tr2)
    tr_dl = DataLoader(tr_ds, batch_size=BATCH, shuffle=True)

    model = BiLSTMSentiment(sd["vs"], EMBED_DIM, HIDDEN, sd["nc"]).to(DEVICE)
    cw_tensor = torch.FloatTensor([sd["cw"].get(i, 1.0) for i in range(sd["nc"])]).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=cw_tensor, label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', factor=.5, patience=6)

    best_val_acc, patience, wait = 0, 15, 0
    best_state = None
    hist = {'acc': [], 'val_acc': [], 'loss': [], 'val_loss': []}

    t0 = time.time()
    for epoch in range(EPOCHS_SENT):
        model.train()
        total_loss, correct, total = 0, 0, 0
        for xb, yb in tr_dl:
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item() * len(xb)
            correct += (out.argmax(1) == yb).sum().item()
            total += len(xb)

        tr_acc = correct / total; tr_loss = total_loss / total

        model.eval()
        with torch.no_grad():
            vo = model(X_val)
            vl = criterion(vo, y_val).item()
            va = (vo.argmax(1) == y_val).float().mean().item()

        hist['acc'].append(tr_acc); hist['val_acc'].append(va)
        hist['loss'].append(tr_loss); hist['val_loss'].append(vl)
        scheduler.step(vl)

        if va > best_val_acc:
            best_val_acc = va; wait = 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1

        if (epoch + 1) % 5 == 0 or wait == 0:
            lr = optimizer.param_groups[0]['lr']
            print(f"   Ep {epoch+1:3d}  loss={tr_loss:.4f}  acc={tr_acc:.4f}  "
                  f"val_loss={vl:.4f}  val_acc={va:.4f}  lr={lr:.6f}")

        if wait >= patience:
            print(f"   Early stopping at epoch {epoch+1}")
            break

    dt = time.time() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(model.state_dict(), MODEL_DIR/"bilstm_sentiment.pt")
    print(f"   Best val acc: {best_val_acc:.4f} | Train time: {dt:.1f}s")
    return model, hist, dt


def train_lstm_price(pd_data):
    print("\n" + "-" * 50); print("📈 Training LSTM Price (PyTorch) …"); print("-" * 50)
    nf = pd_data["X_tr"].shape[2]

    X_tr = torch.FloatTensor(pd_data["X_tr"]).to(DEVICE)
    y_tr = torch.FloatTensor(pd_data["y_tr"]).to(DEVICE)

    val_n = int(len(X_tr) * .12)
    X_val, y_val = X_tr[:val_n], y_tr[:val_n]
    X_tr2, y_tr2 = X_tr[val_n:], y_tr[val_n:]

    tr_ds = TensorDataset(X_tr2, y_tr2)
    tr_dl = DataLoader(tr_ds, batch_size=BATCH, shuffle=True)

    model = LSTMPrice(nf).to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', factor=.5, patience=7)

    best_vl, patience, wait = 1e9, 15, 0
    best_state = None
    hist = {'loss': [], 'val_loss': [], 'mae': [], 'val_mae': []}

    t0 = time.time()
    for epoch in range(EPOCHS_PRC):
        model.train()
        tl, tm, total = 0, 0, 0
        for xb, yb in tr_dl:
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward(); optimizer.step()
            tl += loss.item() * len(xb)
            tm += torch.abs(out - yb).sum().item()
            total += len(xb)

        tr_loss = tl / total; tr_mae = tm / total

        model.eval()
        with torch.no_grad():
            vo = model(X_val)
            vl = criterion(vo, y_val).item()
            vm = torch.abs(vo - y_val).mean().item()

        hist['loss'].append(tr_loss); hist['val_loss'].append(vl)
        hist['mae'].append(tr_mae); hist['val_mae'].append(vm)
        scheduler.step(vl)

        if vl < best_vl:
            best_vl = vl; wait = 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1

        if (epoch + 1) % 10 == 0 or wait == 0:
            print(f"   Ep {epoch+1:3d}  loss={tr_loss:.6f}  mae={tr_mae:.6f}  "
                  f"val_loss={vl:.6f}  val_mae={vm:.6f}")

        if wait >= patience:
            print(f"   Early stopping at epoch {epoch+1}")
            break

    dt = time.time() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(model.state_dict(), MODEL_DIR/"lstm_price.pt")
    print(f"   Best val loss: {best_vl:.6f} | Train time: {dt:.1f}s")
    return model, hist, dt


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 7: EVALUATION
# ═══════════════════════════════════════════════════════════════════════════════
def evaluate_sentiment(models, sd):
    print("\n" + "=" * 60)
    print("📊 EVALUATION: SENTIMENT MODELS")
    print("=" * 60)

    ln = sd["ln"]; nc = sd["nc"]; yt = sd["y_te"]
    results, preds, probas = {}, {}, {}
    cols = ['#e74c3c', '#3498db', '#2ecc71']

    for name, mdl in models.items():
        print(f"\n   ── {name} ──")
        t0 = time.time()
        if name == "BiLSTM":
            mdl.eval()
            with torch.no_grad():
                X = torch.LongTensor(sd["X_te_pad"]).to(DEVICE)
                logits = mdl(X)
                proba = torch.softmax(logits, dim=1).cpu().numpy()
                yp = logits.argmax(1).cpu().numpy()
        else:
            yp = mdl.predict(sd["X_te_tf"])
            proba = mdl.predict_proba(sd["X_te_tf"]) if hasattr(mdl, 'predict_proba') else None
        lat = (time.time() - t0) / len(yt)
        preds[name] = yp; probas[name] = proba

        acc = accuracy_score(yt, yp)
        rpt = classification_report(yt, yp, target_names=ln, output_dict=True)
        print(f"   Accuracy: {acc:.4f} ({acc*100:.2f}%)")
        print(classification_report(yt, yp, target_names=ln))
        results[name] = dict(accuracy=acc, f1=rpt["weighted avg"]["f1-score"],
                             precision=rpt["weighted avg"]["precision"],
                             recall=rpt["weighted avg"]["recall"],
                             latency_ms=lat*1000, report=rpt)
        pd.DataFrame(rpt).T.to_csv(OUTPUT_DIR/f"report_{name.lower().replace(' ','_')}.csv")

    # Confusion matrices
    n = len(models)
    fig, ax = plt.subplots(1, n, figsize=(6*n, 5))
    if n == 1: ax = [ax]
    for i, (nm, yp) in enumerate(preds.items()):
        cm = confusion_matrix(yt, yp)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax[i],
                    xticklabels=ln, yticklabels=ln)
        ax[i].set_title(f"{nm}\n{results[nm]['accuracy']:.2%}", fontweight='bold')
        ax[i].set_xlabel("Predicted"); ax[i].set_ylabel("Actual")
    plt.suptitle("Confusion Matrices", fontweight='bold', fontsize=15, y=1.02)
    plt.tight_layout(); plt.savefig(OUTPUT_DIR/"confusion_matrices.png", dpi=DPI, bbox_inches='tight'); plt.close()
    print("   ✅ confusion_matrices.png")

    # ROC curves
    yb = label_binarize(yt, classes=list(range(nc)))
    fig, ax = plt.subplots(figsize=(10, 7))
    ls = ['-', '--', ':']
    for idx, (nm, prb) in enumerate(probas.items()):
        if prb is None: continue
        for c in range(nc):
            fpr, tpr, _ = roc_curve(yb[:, c], prb[:, c])
            a = auc(fpr, tpr)
            ax.plot(fpr, tpr, linestyle=ls[idx], label=f"{nm}—{ln[c]} (AUC={a:.3f})")
    ax.plot([0,1],[0,1],'k--',alpha=.4)
    ax.set_title("ROC Curves (OvR)", fontweight='bold'); ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.legend(fontsize=8, loc='lower right'); ax.grid(True, alpha=.3)
    plt.tight_layout(); plt.savefig(OUTPUT_DIR/"roc_curves.png", dpi=DPI, bbox_inches='tight'); plt.close()
    print("   ✅ roc_curves.png")

    # Bar comparison
    mk = ["accuracy","f1","precision","recall"]; ml = ["Accuracy","F1","Precision","Recall"]
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(mk)); w = .25
    for i, (nm, r) in enumerate(results.items()):
        v = [r[m] for m in mk]
        bars = ax.bar(x+i*w, v, w, label=nm, color=cols[i], edgecolor='k', lw=.5, alpha=.85)
        for b, vv in zip(bars, v):
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+.005, f'{vv:.3f}', ha='center', fontsize=9)
    ax.set_xticks(x+w); ax.set_xticklabels(ml); ax.set_ylim(0, 1.12)
    ax.set_title("Model Comparison", fontweight='bold'); ax.legend(); ax.grid(axis='y', alpha=.3)
    plt.tight_layout(); plt.savefig(OUTPUT_DIR/"model_comparison.png", dpi=DPI, bbox_inches='tight'); plt.close()
    print("   ✅ model_comparison.png")

    # Latency
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(results.keys(), [r["latency_ms"] for r in results.values()],
                  color=cols[:n], edgecolor='k', lw=.5, alpha=.85)
    for b, v in zip(bars, [r["latency_ms"] for r in results.values()]):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+.001, f'{v:.3f}ms', ha='center')
    ax.set_ylabel("ms/sample"); ax.set_title("Latency", fontweight='bold'); ax.grid(axis='y', alpha=.3)
    plt.tight_layout(); plt.savefig(OUTPUT_DIR/"latency.png", dpi=DPI, bbox_inches='tight'); plt.close()
    print("   ✅ latency.png")

    pd.DataFrame([{"Model": nm, **{k:v for k,v in r.items() if k!="report"}} for nm,r in results.items()])\
      .to_csv(OUTPUT_DIR/"sentiment_results.csv", index=False)
    print("   ✅ sentiment_results.csv")
    return results, preds


def plot_learning_curves(bh, lh):
    print("   Plotting learning curves …")
    fig, ax = plt.subplots(2, 2, figsize=(14, 10))
    ax[0,0].plot(bh['acc'], label='Train'); ax[0,0].plot(bh['val_acc'], label='Val')
    ax[0,0].set_title("BiLSTM — Accuracy", fontweight='bold'); ax[0,0].legend()
    ax[0,1].plot(bh['loss'], label='Train'); ax[0,1].plot(bh['val_loss'], label='Val')
    ax[0,1].set_title("BiLSTM — Loss", fontweight='bold'); ax[0,1].legend()
    ax[1,0].plot(lh['mae'], label='Train'); ax[1,0].plot(lh['val_mae'], label='Val')
    ax[1,0].set_title("LSTM Price — MAE", fontweight='bold'); ax[1,0].legend()
    ax[1,1].plot(lh['loss'], label='Train'); ax[1,1].plot(lh['val_loss'], label='Val')
    ax[1,1].set_title("LSTM Price — MSE Loss", fontweight='bold'); ax[1,1].legend()
    for a in ax.flat: a.set_xlabel("Epoch"); a.grid(True, alpha=.3)
    plt.suptitle("Learning Curves", fontweight='bold', fontsize=15, y=1.01)
    plt.tight_layout(); plt.savefig(OUTPUT_DIR/"learning_curves.png", dpi=DPI, bbox_inches='tight'); plt.close()
    print("   ✅ learning_curves.png")


def evaluate_price(model, pd_data):
    print("\n" + "=" * 60)
    print("📊 EVALUATION: LSTM PRICE FORECASTER")
    print("=" * 60)

    model.eval()
    with torch.no_grad():
        X = torch.FloatTensor(pd_data["X_te"]).to(DEVICE)
        yp = model(X).cpu().numpy()
    yt = pd_data["y_te"]
    nf = len(pd_data["feats"])

    def inv(a):
        d = np.zeros((len(a), nf)); d[:,0] = a
        return pd_data["sc"].inverse_transform(d)[:,0]

    pp, pt = inv(yp), inv(yt)
    mae = mean_absolute_error(pt, pp)
    rmse = np.sqrt(mean_squared_error(pt, pp))
    r2 = r2_score(pt, pp)
    mape = np.mean(np.abs((pt - pp) / pt)) * 100

    print(f"   MAE:  ${mae:.2f}  |  RMSE: ${rmse:.2f}  |  R²: {r2:.4f}  |  MAPE: {mape:.2f}%")

    # Prediction plot
    fig, ax = plt.subplots(2, 1, figsize=(14, 10))
    ax[0].plot(pt, label='Actual', lw=1.5); ax[0].plot(pp, label='Predicted', lw=1.5, alpha=.8)
    ax[0].fill_between(range(len(pt)), pp-rmse, pp+rmse, alpha=.12, color='orange', label='±RMSE')
    ax[0].set_title(f"{PRIMARY_TICKER} — Prediction (MAE=${mae:.2f})", fontweight='bold')
    ax[0].legend(); ax[0].grid(True, alpha=.3); ax[0].set_ylabel("Price ($)")
    z = min(60, len(pt))
    ax[1].plot(range(z), pt[-z:], 'o-', ms=3, label='Actual')
    ax[1].plot(range(z), pp[-z:], 's-', ms=3, label='Predicted')
    ax[1].set_title(f"Last {z} Days (Zoomed)", fontweight='bold')
    ax[1].legend(); ax[1].grid(True, alpha=.3); ax[1].set_xlabel("Days"); ax[1].set_ylabel("$")
    plt.tight_layout(); plt.savefig(OUTPUT_DIR/"lstm_prediction.png", dpi=DPI, bbox_inches='tight'); plt.close()
    print("   ✅ lstm_prediction.png")

    # Scatter
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(pt, pp, alpha=.5, s=20, c='steelblue')
    mn, mx = min(pt.min(), pp.min()), max(pt.max(), pp.max())
    ax.plot([mn,mx],[mn,mx],'r--',lw=2, label='Perfect'); ax.set_title(f"Actual vs Pred (R²={r2:.4f})", fontweight='bold')
    ax.set_xlabel("Actual ($)"); ax.set_ylabel("Predicted ($)"); ax.legend(); ax.grid(True, alpha=.3)
    plt.tight_layout(); plt.savefig(OUTPUT_DIR/"lstm_scatter.png", dpi=DPI, bbox_inches='tight'); plt.close()
    print("   ✅ lstm_scatter.png")

    # Error dist
    errs = pt - pp
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(errs, bins=40, color='coral', edgecolor='k', alpha=.7, density=True)
    ax.axvline(0, color='k', ls='--'); ax.axvline(errs.mean(), color='red', label=f'Mean ${errs.mean():.2f}')
    ax.set_title("Error Distribution", fontweight='bold'); ax.legend()
    plt.tight_layout(); plt.savefig(OUTPUT_DIR/"lstm_error_dist.png", dpi=DPI, bbox_inches='tight'); plt.close()
    print("   ✅ lstm_error_dist.png")

    res = {"MAE ($)": mae, "RMSE ($)": rmse, "R²": r2, "MAPE (%)": mape}
    with open(OUTPUT_DIR/"lstm_results.json", "w") as f: json.dump(res, f, indent=2)
    return res


def error_analysis(preds_dict, sd):
    print("\n" + "=" * 60); print("🔍 ERROR ANALYSIS"); print("=" * 60)
    ln, yt = sd["ln"], sd["y_te"]
    rows = []
    for nm, yp in preds_dict.items():
        errs = yt != yp
        pc = {}
        for i, c in enumerate(ln):
            m = yt == i
            if m.sum(): pc[c] = round((yp[m] != yt[m]).mean(), 4)
        rows.append({"Model": nm, "Errors": int(errs.sum()),
                     "Rate": round(errs.mean(), 4), **pc})
        print(f"   {nm}: {errs.sum()}/{len(yt)} ({errs.mean():.4f})")
    pd.DataFrame(rows).to_csv(OUTPUT_DIR/"error_analysis.csv", index=False)
    print("   ✅ error_analysis.csv")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 8: RAG CHATBOT
# ═══════════════════════════════════════════════════════════════════════════════
TMAP = {"nvidia":"NVDA","nvda":"NVDA","apple":"AAPL","aapl":"AAPL","microsoft":"MSFT",
        "msft":"MSFT","google":"GOOGL","googl":"GOOGL","alphabet":"GOOGL","amazon":"AMZN",
        "amzn":"AMZN","tesla":"TSLA","tsla":"TSLA","meta":"META","facebook":"META",
        "netflix":"NFLX","amd":"AMD","intel":"INTC","disney":"DIS","boeing":"BA",
        "walmart":"WMT","jpmorgan":"JPM","palantir":"PLTR","broadcom":"AVGO"}


def extract_ticker(text):
    low = text.lower()
    for n, t in TMAP.items():
        if n in low: return t
    m = re.findall(r'\b([A-Z]{2,5})\b', text)
    return m[0] if m else None


def get_ctx(sym):
    import yfinance as yf
    t = yf.Ticker(sym); ctx = {"ticker": sym}
    try:
        info = t.info
        for k, ik in [("company","longName"),("price","currentPrice"),("mcap","marketCap"),
                      ("pe","trailingPE"),("52h","fiftyTwoWeekHigh"),("52l","fiftyTwoWeekLow"),
                      ("sector","sector"),("rec","recommendationKey")]:
            ctx[k] = info.get(ik, "N/A")
    except: pass
    try:
        ctx["news"] = [{"title":n.get("title","")} for n in (t.news or [])[:5]]
    except: ctx["news"] = []
    try:
        h = t.history(period="5d")
        if not h.empty: ctx["5d"] = f"{((h.Close.iloc[-1]/h.Close.iloc[0])-1)*100:.2f}%"
    except: pass
    return ctx


def get_lstm_pred(sym):
    try:
        import yfinance as yf
        df = yf.download(sym, period="6mo", progress=False)
        if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
        if len(df) < LOOKBACK + 50: return {"trend": "insufficient data"}
        df["Returns"] = df.Close.pct_change()
        df["MA5"] = df.Close.rolling(5).mean()
        df["MA20"] = df.Close.rolling(20).mean()
        df["MA50"] = df.Close.rolling(50).mean()
        df["Vol"] = df.Returns.rolling(20).std()
        d = df.Close.diff()
        g = d.where(d>0,0).rolling(14).mean()
        l = (-d.where(d<0,0)).rolling(14).mean()
        df["RSI"] = 100 - (100/(1+g/l))
        df["MACD"] = df.Close.ewm(span=12).mean() - df.Close.ewm(span=26).mean()
        df = df.dropna()
        feats = ["Close","Volume","MA5","MA20","MA50","RSI","MACD","Vol"]
        with open(MODEL_DIR/"price_scaler.pkl","rb") as f: sc = pickle.load(f)
        nf = len(feats)
        mdl = LSTMPrice(nf).to(DEVICE)
        mdl.load_state_dict(torch.load(MODEL_DIR/"lstm_price.pt", map_location=DEVICE, weights_only=True))
        mdl.eval()
        scaled = sc.transform(df[feats].values)
        seq = torch.FloatTensor(scaled[-LOOKBACK:]).unsqueeze(0).to(DEVICE)
        with torch.no_grad(): ps = mdl(seq).item()
        dummy = np.zeros((1,nf)); dummy[0,0] = ps
        pp = sc.inverse_transform(dummy)[0,0]
        cp = float(df.Close.iloc[-1])
        ch = ((pp-cp)/cp)*100
        trend = "bullish 📈" if ch > .5 else ("bearish 📉" if ch < -.5 else "neutral ➡️")
        return {"current":f"${cp:.2f}","predicted":f"${pp:.2f}","change":f"{ch:+.2f}%",
                "trend":trend,"rsi":f"{float(df.RSI.iloc[-1]):.1f}"}
    except Exception as e:
        return {"trend":"error","error":str(e)}


def get_sent(headlines):
    try:
        with open(MODEL_DIR/"tfidf.pkl","rb") as f: tf = pickle.load(f)
        with open(MODEL_DIR/"svm_model.pkl","rb") as f: svm = pickle.load(f)
        with open(MODEL_DIR/"label_encoder.pkl","rb") as f: le = pickle.load(f)
        if not headlines: return {"overall":"neutral","details":[]}
        cl = [clean_text(h) for h in headlines]
        pr = le.inverse_transform(svm.predict(tf.transform(cl)))
        det = [{"headline":h,"sentiment":s} for h,s in zip(headlines,pr)]
        cts = dict(Counter(pr))
        return {"overall":Counter(pr).most_common(1)[0][0],"details":det,"counts":cts}
    except Exception as e:
        return {"overall":"neutral","error":str(e)}


def run_chatbot():
    import streamlit as st
    from dotenv import load_dotenv
    import google.generativeai as genai
    load_dotenv(BASE_DIR/".env")
    key = os.getenv("GOOGLE_API_KEY")
    if not key: st.error("❌ Set GOOGLE_API_KEY in .env"); st.stop()
    genai.configure(api_key=key)

    st.set_page_config(page_title="MarketInsight AI", page_icon="📈", layout="wide")
    st.title("📈 MarketInsight — AI Stock Advisor")
    st.caption("LSTM + RAG + Gemini  |  Ask about any stock!")

    if "msgs" not in st.session_state: st.session_state.msgs = []
    for m in st.session_state.msgs:
        with st.chat_message(m["role"]): st.markdown(m["content"])

    if prompt := st.chat_input("e.g. 'Should I buy NVIDIA?'"):
        st.session_state.msgs.append({"role":"user","content":prompt})
        with st.chat_message("user"): st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("🔍 Analysing …"):
                tk = extract_ticker(prompt)
                if tk:
                    ctx = get_ctx(tk); lstm = get_lstm_pred(tk)
                    news = [n["title"] for n in ctx.get("news",[])]
                    sent = get_sent(news)
                    rag = f"""You are MarketInsight, an expert AI financial advisor.
User asked: "{prompt}"

DATA for {ctx.get('company','N/A')} ({tk}):
• Price: {ctx.get('price','N/A')} | MCap: {ctx.get('mcap','N/A')} | P/E: {ctx.get('pe','N/A')}
• 52W: {ctx.get('52h','N/A')}/{ctx.get('52l','N/A')} | Sector: {ctx.get('sector','N/A')}
• Analyst: {ctx.get('rec','N/A')} | 5-Day: {ctx.get('5d','N/A')}

LSTM MODEL:
• {lstm.get('current','?')} → {lstm.get('predicted','?')} ({lstm.get('change','?')})
• Signal: {lstm.get('trend','?')} | RSI: {lstm.get('rsi','?')}

NEWS SENTIMENT: {sent.get('overall','?')} | {sent.get('counts','{}')}

RULES:
1. If sentiment NEGATIVE but LSTM says BUY → WARN user, prioritise news.
2. If both agree → confident recommendation.
3. Explain with data points. Use emojis.
4. End with: "⚠️ This is AI analysis, not financial advice."
"""
                    try:
                        ans = genai.GenerativeModel('gemini-2.5-flash').generate_content(rag).text
                    except Exception as e:
                        ans = f"⚠️ {e}\n\nLSTM: {lstm}\nSentiment: {sent}"
                else:
                    try:
                        ans = genai.GenerativeModel('gemini-2.5-flash').generate_content(
                            f"You are MarketInsight. User: '{prompt}'. Help or ask for a specific stock.").text
                    except:
                        ans = "Please mention a stock (e.g. NVIDIA, Apple, TSLA)."
                st.markdown(ans)
                st.session_state.msgs.append({"role":"assistant","content":ans})

    with st.sidebar:
        st.header("ℹ️ About")
        st.markdown("**Hybrid AI:** LSTM trend + SVM sentiment + Gemini RAG\n\n"
                     "> RAG overrides LSTM during market crashes.")
        st.header("💡 Examples")
        for q in ["Should I buy NVIDIA?","Analyse Apple","Is Tesla overvalued?","What about AMD?"]:
            st.code(q, language=None)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 9: MAIN
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    t0 = time.time()
    print("=" * 60)
    print("  MarketInsight - AI-Powered Stock Market Intelligence")
    print("  MSc Machine Learning  |  NCI 2026")
    print("=" * 60)
    print(f"   Device: {DEVICE}  |  {datetime.now():%Y-%m-%d %H:%M:%S}\n")

    setup_dirs()
    df_s = download_sentiment()
    stocks = download_stocks()
    df_s = eda_sentiment(df_s)
    primary = eda_stock(stocks)
    sd = preprocess_sentiment(df_s)
    pd_data = preprocess_prices(primary)

    print("\n" + "=" * 60); print("🚀 MODEL TRAINING"); print("=" * 60)
    svm, svm_t = train_svm(sd)
    rf, rf_t   = train_rf(sd)
    bi, bi_h, bi_t = train_bilstm(sd)
    ls, ls_h, ls_t = train_lstm_price(pd_data)

    models = {"SVM": svm, "Random Forest": rf, "BiLSTM": bi}
    sr, sp = evaluate_sentiment(models, sd)
    plot_learning_curves(bi_h, ls_h)
    pr = evaluate_price(ls, pd_data)
    error_analysis(sp, sd)

    total = time.time() - t0
    print("\n" + "=" * 60); print("✅ COMPLETE"); print("=" * 60)
    best = max(sr, key=lambda k: sr[k]["accuracy"])
    for nm, r in sr.items():
        f = " 🏆" if nm == best else ""
        print(f"   {nm:15s} Acc={r['accuracy']:.4f} F1={r['f1']:.4f}{f}")
    print(f"\n   LSTM: MAE=${pr['MAE ($)']:.2f} RMSE=${pr['RMSE ($)']:.2f} R²={pr['R²']:.4f}")
    print(f"   Times: SVM={svm_t:.0f}s RF={rf_t:.0f}s BiLSTM={bi_t:.0f}s LSTM={ls_t:.0f}s Total={total:.0f}s")
    print(f"\n   📁 {OUTPUT_DIR}\n   🚀 streamlit run {Path(__file__).name}")

    json.dump({"sentiment":{k:{kk:vv for kk,vv in v.items() if kk!="report"} for k,v in sr.items()},
               "price":pr, "time":total}, open(OUTPUT_DIR/"summary.json","w"), indent=2, default=str)


# ═══════════════════════════════════════════════════════════════════════════════
def _is_streamlit():
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx() is not None
    except: return False

if _is_streamlit():
    run_chatbot()
elif __name__ == "__main__":
    main()
