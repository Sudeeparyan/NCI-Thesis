#!/usr/bin/env python3
"""Generate market_insight.ipynb — single notebook with Phase 1 + Phase 2."""
import json, os

def md(src):
    """Create a markdown cell."""
    lines = src.split("\n")
    source = [l + "\n" for l in lines[:-1]]
    if lines[-1]:
        source.append(lines[-1])
    else:
        source.append("")
    return {"cell_type": "markdown", "metadata": {}, "source": source}

def code(src):
    """Create a code cell."""
    lines = src.split("\n")
    source = [l + "\n" for l in lines[:-1]]
    if lines[-1]:
        source.append(lines[-1])
    else:
        source.append("")
    return {"cell_type": "code", "metadata": {}, "source": source, "execution_count": None, "outputs": []}

cells = []

# ============================================================
# TITLE
# ============================================================
cells.append(md("""# 📈 MarketInsight — AI-Powered Stock Market Intelligence
### MSc Machine Learning | National College of Ireland | 2026

**Complete ML/DL Pipeline + Google ADK Agent Integration**

| Phase | Description |
|-------|-------------|
| **Phase 1** | Data Acquisition → EDA → Preprocessing → Training (SVM, RF, BiLSTM, LSTM) → Evaluation |
| **Phase 2** | Google ADK Agent with RAG-based Stock Advisory Chatbot |

**Author:** Sudeep | MSc AI 2026"""))

# ============================================================
# PHASE 1 HEADER
# ============================================================
cells.append(md("""---
# 🔬 PHASE 1: Machine Learning & Deep Learning Pipeline
---"""))

# ============================================================
# CELL 1: IMPORTS & CONFIG
# ============================================================
cells.append(md("""## Cell 1 — Imports & Configuration
All required libraries, hyperparameters, and directory setup."""))

cells.append(code("""import os, sys, re, time, json, pickle, warnings, copy
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from pathlib import Path
from collections import Counter

warnings.filterwarnings('ignore')

# Fix Windows console encoding
try:
    if sys.stdout.encoding != 'utf-8':
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    if sys.stderr.encoding != 'utf-8':
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
except: pass

# Scikit-learn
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

# PyTorch
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Reproducibility
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# Paths
BASE_DIR   = Path(".")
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

# Directory setup
for d in [DATA_DIR, STOCK_DIR, MODEL_DIR, OUTPUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

print(f"Device: {DEVICE}")
print(f"PyTorch: {torch.__version__}")
print("Directories ready — configuration loaded successfully")"""))

# ============================================================
# CELL 2: DATA ACQUISITION
# ============================================================
cells.append(md("""## Cell 2 — Data Acquisition

### Sentiment Data: Financial PhraseBank
Downloaded from HuggingFace — 4,846 financial sentences labelled as **positive**, **neutral**, or **negative** with 100% annotator agreement.

### Stock Price Data
5-year OHLCV data for NVDA, AAPL, MSFT, GOOGL, AMZN via yfinance."""))

cells.append(code("""def download_sentiment():
    print("=" * 60)
    print("DOWNLOADING SENTIMENT DATASET - Financial PhraseBank")
    print("=" * 60)
    cache = DATA_DIR / "financial_phrasebank.csv"
    if cache.exists():
        print(f"   Cached: {cache}")
        df = pd.read_csv(cache)
    else:
        import urllib.request, zipfile
        print("   Downloading zip from HuggingFace ...")
        zip_url = ("https://huggingface.co/datasets/takala/financial_phrasebank/"
                   "resolve/main/data/FinancialPhraseBank-v1.0.zip")
        zip_path = DATA_DIR / "FinancialPhraseBank-v1.0.zip"
        urllib.request.urlretrieve(zip_url, zip_path)
        print(f"   Downloaded {zip_path.stat().st_size / 1024:.0f} KB")

        rows = []
        with zipfile.ZipFile(zip_path) as zf:
            target = None
            for name in zf.namelist():
                if "AllAgree" in name and name.endswith(".txt"):
                    target = name; break
            if target is None:
                for name in zf.namelist():
                    if name.endswith(".txt"):
                        target = name; break
            print(f"   Parsing: {target}")
            raw = zf.read(target)
            for enc in ['utf-8', 'latin-1', 'iso-8859-1', 'cp1252']:
                try:
                    text = raw.decode(enc); break
                except (UnicodeDecodeError, LookupError): continue
            else:
                text = raw.decode('utf-8', errors='replace')

            for line in text.splitlines():
                line = line.strip()
                if not line: continue
                if '@' in line:
                    parts = line.rsplit('@', 1)
                    sent = parts[0].strip()
                    label = parts[1].strip().lower()
                    if label in ('positive', 'negative', 'neutral'):
                        rows.append({'sentence': sent, 'sentiment': label})

        df = pd.DataFrame(rows)
        label_map = {"negative": 0, "neutral": 1, "positive": 2}
        df["label"] = df["sentiment"].map(label_map)
        df = df.dropna().reset_index(drop=True)
        df.to_csv(cache, index=False)
        print(f"   Saved -> {cache}")
    print(f"   {df.shape[0]} rows  |  Distribution:")
    print(df['sentiment'].value_counts().to_string())
    return df


def download_stocks():
    print("\\n" + "=" * 60)
    print("DOWNLOADING STOCK DATA")
    print("=" * 60)
    import yfinance as yf
    data = {}
    for t in TICKERS:
        fp = STOCK_DIR / f"{t}.csv"
        if fp.exists():
            print(f"   Cached {t}")
            d = pd.read_csv(fp, index_col=0, parse_dates=True)
        else:
            print(f"   Downloading {t}")
            d = yf.download(t, period="5y", progress=False)
            if isinstance(d.columns, pd.MultiIndex):
                d.columns = d.columns.get_level_values(0)
            d.to_csv(fp)
        data[t] = d
    for t, d in data.items():
        print(f"   {t}: {len(d)} rows  |  {d.index[0].date()} to {d.index[-1].date()}")
    return data

df_sentiment = download_sentiment()
stocks_data = download_stocks()
df_sentiment.head()"""))

# ============================================================
# CELL 3: EDA SENTIMENT
# ============================================================
cells.append(md("""## Cell 3 — EDA: Sentiment Data
Class distribution, text length analysis, word clouds, and boxplots."""))

cells.append(code("""def eda_sentiment(df):
    print("=" * 60)
    print("EDA: SENTIMENT DATA")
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
        ax[0].text(i, v + 10, f"{v}\\n({v/len(df)*100:.1f}%)", ha='center')
    ax[1].pie(cts, labels=cts.index, autopct='%1.1f%%', colors=[C[c] for c in cts.index],
              explode=[.05]*3, shadow=True, startangle=90)
    ax[1].set_title("Proportion", fontweight='bold', fontsize=14)
    plt.tight_layout(); plt.savefig(OUTPUT_DIR/"eda_sentiment_dist.png", dpi=DPI, bbox_inches='tight')
    plt.show(); plt.close()

    # Text-length histograms
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    for s in C:
        sub = df[df.sentiment == s]
        ax[0].hist(sub.text_length, bins=30, alpha=.6, label=s, color=C[s], edgecolor='black', lw=.3)
        ax[1].hist(sub.word_count, bins=20, alpha=.6, label=s, color=C[s], edgecolor='black', lw=.3)
    ax[0].set_title("Char Length", fontweight='bold'); ax[0].legend()
    ax[1].set_title("Word Count", fontweight='bold'); ax[1].legend()
    plt.tight_layout(); plt.savefig(OUTPUT_DIR/"eda_text_length.png", dpi=DPI, bbox_inches='tight')
    plt.show(); plt.close()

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
        plt.tight_layout(); plt.savefig(OUTPUT_DIR/"eda_wordclouds.png", dpi=DPI, bbox_inches='tight')
        plt.show(); plt.close()
    except ImportError:
        print("   wordcloud not installed, skipping")

    # Boxplot
    fig, ax = plt.subplots(figsize=(10, 5))
    df.boxplot(column='word_count', by='sentiment', ax=ax, patch_artist=True, showmeans=True)
    ax.set_title("Word Count by Sentiment", fontweight='bold'); plt.suptitle("")
    plt.tight_layout(); plt.savefig(OUTPUT_DIR/"eda_boxplot.png", dpi=DPI, bbox_inches='tight')
    plt.show(); plt.close()
    return df

df_sentiment = eda_sentiment(df_sentiment)"""))

# ============================================================
# CELL 4: EDA STOCK
# ============================================================
cells.append(md("""## Cell 4 — EDA: Stock Price Data
Normalized trends, moving averages, volume, returns distribution, volatility, and correlation matrices."""))

cells.append(code("""def eda_stock(all_data):
    print("=" * 60)
    print("EDA: STOCK PRICE DATA")
    print("=" * 60)

    # Normalised trends
    fig, ax = plt.subplots(figsize=(14, 7))
    for t, d in all_data.items():
        n = (d["Close"] / d["Close"].iloc[0]) * 100
        ax.plot(n.index, n.values, label=t, lw=1.5)
    ax.set_title("Normalised Price Trends (Base=100)", fontweight='bold', fontsize=14)
    ax.set_xlabel("Date"); ax.set_ylabel("Price"); ax.legend(fontsize=11); ax.grid(True, alpha=.3)
    plt.tight_layout(); plt.savefig(OUTPUT_DIR/"eda_price_trends.png", dpi=DPI, bbox_inches='tight')
    plt.show(); plt.close()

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
    ax[0].set_title(f"{PRIMARY_TICKER} - Price & MAs", fontweight='bold'); ax[0].legend(); ax[0].grid(True, alpha=.3)
    ax[1].bar(p.index, p.Volume, color='steelblue', alpha=.5, width=2)
    ax[1].set_title("Volume", fontweight='bold'); ax[1].grid(True, alpha=.3)
    ax[2].hist(p.Returns.dropna(), bins=60, color='coral', edgecolor='black', alpha=.7, density=True)
    ax[2].axvline(0, color='k', ls='--'); ax[2].set_title("Daily Returns", fontweight='bold')
    plt.tight_layout(); plt.savefig(OUTPUT_DIR/"eda_primary_stock.png", dpi=DPI, bbox_inches='tight')
    plt.show(); plt.close()

    # Volatility
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(p.index, p.Vol20, color='darkred', lw=1.2)
    ax.fill_between(p.index, 0, p.Vol20, alpha=.15, color='red')
    ax.set_title(f"{PRIMARY_TICKER} - 20-Day Annualised Volatility", fontweight='bold')
    plt.tight_layout(); plt.savefig(OUTPUT_DIR/"eda_volatility.png", dpi=DPI, bbox_inches='tight')
    plt.show(); plt.close()

    # Correlation
    close = pd.DataFrame({t: d.Close for t, d in all_data.items()})
    rets  = close.pct_change().dropna()
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    sns.heatmap(close.corr(), annot=True, cmap='RdYlGn', ax=ax[0], fmt='.3f', lw=.5)
    ax[0].set_title("Price Correlation", fontweight='bold')
    sns.heatmap(rets.corr(), annot=True, cmap='RdYlGn', ax=ax[1], fmt='.3f', lw=.5)
    ax[1].set_title("Returns Correlation", fontweight='bold')
    plt.tight_layout(); plt.savefig(OUTPUT_DIR/"eda_correlation.png", dpi=DPI, bbox_inches='tight')
    plt.show(); plt.close()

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
    print(sdf.to_string(index=False))

    # ADF test
    from statsmodels.tsa.stattools import adfuller
    r = adfuller(p.Close.dropna())
    adf = {"ADF": round(r[0], 4), "p-value": round(r[1], 6),
           "Stationary": "Yes" if r[1] < .05 else "No"}
    print(f"   ADF Test: {adf}")
    with open(OUTPUT_DIR/"adf_test.json", "w") as f: json.dump(adf, f, indent=2)
    return p

primary_stock = eda_stock(stocks_data)"""))

# ============================================================
# CELL 5: PREPROCESSING — SENTIMENT  (uses ''' to allow """ docstrings)
# ============================================================
cells.append(md("""## Cell 5 — Preprocessing: Sentiment Data
- Lowercase, remove non-alpha characters
- TF-IDF vectorization (max 10,000 features, 1–3 ngrams)
- Custom tokenizer for DL models (no Keras dependency)
- `compute_class_weight('balanced')` for imbalanced data handling"""))

cells.append(code('''def clean_text(t):
    t = str(t).lower()
    t = re.sub(r'[^a-zA-Z\\s]', ' ', t)
    return re.sub(r'\\s+', ' ', t).strip()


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
    print("=" * 60)
    print("PREPROCESSING: SENTIMENT DATA")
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
    print(f"   Class weights (balanced): {cw_dict}")

    for nm, obj in [("tfidf.pkl", tfidf), ("tokenizer.pkl", tok), ("label_encoder.pkl", le)]:
        with open(MODEL_DIR/nm, "wb") as f: pickle.dump(obj, f)

    return dict(X_tr_tf=X_tr_tf, X_te_tf=X_te_tf,
                X_tr_pad=X_tr_pad, X_te_pad=X_te_pad,
                y_tr=y_tr.values, y_te=y_te.values,
                tfidf=tfidf, tokenizer=tok, le=le,
                cw=cw_dict, nc=nc, vs=vs, ln=label_names)

sd = preprocess_sentiment(df_sentiment)'''))

# ============================================================
# CELL 6: PREPROCESSING — PRICES
# ============================================================
cells.append(md("""## Cell 6 — Preprocessing: Stock Price Data
Technical indicators: MA5, MA20, MA50, RSI, MACD, Volatility.
Sequence creation with 60-day lookback window + 85/15 train/test split."""))

cells.append(code("""def preprocess_prices(pdf):
    print("=" * 60)
    print("PREPROCESSING: STOCK PRICE DATA")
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

pd_data = preprocess_prices(primary_stock)"""))

# ============================================================
# CELL 7: MODEL ARCHITECTURES  (uses ''' to allow """ docstrings)
# ============================================================
cells.append(md("""## Cell 7 — Model Architectures (PyTorch)

### BiLSTM Sentiment Classifier
Conv1D + Bidirectional LSTM with BatchNorm, Dropout, and class-weighted CrossEntropy.

### LSTM Price Forecaster
3-layer stacked LSTM for next-day price regression."""))

cells.append(code('''class BiLSTMSentiment(nn.Module):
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
        x = self.drop1(self.emb(x))
        x = x.permute(0, 2, 1)
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = x.permute(0, 2, 1)
        _, (h, _) = self.lstm(x)
        x = torch.cat([h[0], h[1]], dim=1)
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

print("Model architectures defined")
nc = sd["nc"]
print(f"BiLSTM: Conv1D(128,64) + BiLSTM(2x{HIDDEN}) + FC(128,64,{nc})")
print(f"LSTMPrice: LSTM(128) + LSTM(64) + LSTM(32) + FC(16,1)")'''))

# ============================================================
# CELL 8: TRAIN SVM
# ============================================================
cells.append(md("""## Cell 8 — Training: SVM (Support Vector Machine)
- `LinearSVC` with `class_weight='balanced'`
- `GridSearchCV` with `StratifiedKFold(5)` over C=[0.05, 0.1, 0.5, 1, 5, 10]
- `CalibratedClassifierCV` for probability estimates (required for ROC-AUC)"""))

cells.append(code("""def train_svm(sd):
    print("-" * 50); print("Training SVM"); print("-" * 50)
    base = LinearSVC(class_weight='balanced', random_state=SEED, max_iter=20000, dual=True)
    grid = GridSearchCV(base, {'C': [.05, .1, .5, 1, 5, 10]},
                        cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                        scoring='f1_weighted', n_jobs=-1)
    t0 = time.time(); grid.fit(sd["X_tr_tf"], sd["y_tr"]); dt = time.time() - t0
    cal = CalibratedClassifierCV(grid.best_estimator_, cv=5)
    cal.fit(sd["X_tr_tf"], sd["y_tr"])
    print(f"   Best C={grid.best_params_['C']}  CV-F1={grid.best_score_:.4f}  Time={dt:.1f}s")

    # Save CV results
    cv_df = pd.DataFrame(grid.cv_results_)
    cv_df[['param_C','mean_test_score','std_test_score','rank_test_score']].to_csv(
        OUTPUT_DIR/"svm_cv_results.csv", index=False)
    print("   Saved svm_cv_results.csv")

    with open(MODEL_DIR/"svm_model.pkl", "wb") as f: pickle.dump(cal, f)
    return cal, dt, grid.best_score_

svm_model, svm_time, svm_cv_f1 = train_svm(sd)"""))

# ============================================================
# CELL 9: TRAIN RF
# ============================================================
cells.append(md("""## Cell 9 — Training: Random Forest
- `class_weight='balanced_subsample'`
- GridSearchCV over n_estimators, max_depth, min_samples_split/leaf, max_features
- Feature importance plot saved"""))

cells.append(code("""def train_rf(sd):
    print("-" * 50); print("Training Random Forest"); print("-" * 50)
    base = RandomForestClassifier(class_weight='balanced_subsample', random_state=SEED, n_jobs=-1)
    grid = GridSearchCV(base,
                        {'n_estimators': [500, 700, 1000], 'max_depth': [50, 80, None],
                         'min_samples_split': [2, 3], 'min_samples_leaf': [1, 2],
                         'max_features': ['sqrt', 'log2']},
                        cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                        scoring='f1_weighted', n_jobs=-1)
    t0 = time.time(); grid.fit(sd["X_tr_tf"], sd["y_tr"]); dt = time.time() - t0
    best = grid.best_estimator_
    print(f"   {grid.best_params_}  CV-F1={grid.best_score_:.4f}  Time={dt:.1f}s")

    # Save CV results
    cv_df = pd.DataFrame(grid.cv_results_)
    cv_df.to_csv(OUTPUT_DIR/"rf_cv_results.csv", index=False)

    # Feature importance
    fn = sd["tfidf"].get_feature_names_out()
    top = pd.DataFrame({'f': fn, 'i': best.feature_importances_}).nlargest(20, 'i')
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top.f, top.i, color='forestgreen', alpha=.85)
    ax.set_title("Top 20 Features - RF", fontweight='bold'); ax.invert_yaxis()
    plt.tight_layout(); plt.savefig(OUTPUT_DIR/"rf_features.png", dpi=DPI, bbox_inches='tight')
    plt.show(); plt.close()

    with open(MODEL_DIR/"rf_model.pkl", "wb") as f: pickle.dump(best, f)
    return best, dt, grid.best_score_

rf_model, rf_time, rf_cv_f1 = train_rf(sd)"""))

# ============================================================
# CELL 10: TRAIN BiLSTM
# ============================================================
cells.append(md("""## Cell 10 — Training: BiLSTM (Deep Learning)
- **Optimizer:** AdamW (lr=1e-3, weight_decay=1e-4)
- **LR Schedule:** `ReduceLROnPlateau` (factor=0.5, patience=6)
- **Early Stopping:** patience=15 on validation accuracy
- **Regularization:** Label smoothing (0.1), gradient clipping (max_norm=1.0), dropout layers
- **Class Weights:** Applied via weighted `CrossEntropyLoss`"""))

cells.append(code("""def train_bilstm(sd):
    print("-" * 50); print("Training BiLSTM (PyTorch)"); print("-" * 50)

    X_tr = torch.LongTensor(sd["X_tr_pad"]).to(DEVICE)
    y_tr = torch.LongTensor(sd["y_tr"]).to(DEVICE)
    X_te = torch.LongTensor(sd["X_te_pad"]).to(DEVICE)

    # Validation split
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

bilstm_model, bilstm_hist, bilstm_time = train_bilstm(sd)"""))

# ============================================================
# CELL 10b: TRAIN LSTM PRICE
# ============================================================
cells.append(md("""## Cell 10b — Training: LSTM Price Forecaster
- **Optimizer:** Adam (lr=1e-3)
- **LR Schedule:** `ReduceLROnPlateau` (factor=0.5, patience=7)
- **Early Stopping:** patience=15 on validation MSE loss"""))

cells.append(code("""def train_lstm_price(pd_data):
    print("-" * 50); print("Training LSTM Price (PyTorch)"); print("-" * 50)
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

lstm_model, lstm_hist, lstm_time = train_lstm_price(pd_data)"""))

# ============================================================
# CELL 11: EVALUATION — SENTIMENT
# ============================================================
cells.append(md("""## Cell 11 — Evaluation: Sentiment Models
All rubric-required metrics: **Accuracy, Precision, Recall, F1-score, AUC-ROC**, confusion matrices, latency measurement."""))

cells.append(code("""def evaluate_sentiment(models, sd):
    print("=" * 60)
    print("EVALUATION: SENTIMENT MODELS")
    print("=" * 60)

    ln = sd["ln"]; nc = sd["nc"]; yt = sd["y_te"]
    results, preds, probas = {}, {}, {}
    cols = ['#e74c3c', '#3498db', '#2ecc71']

    for name, mdl in models.items():
        print(f"\\n   -- {name} --")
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
        ax[i].set_title(f"{nm}\\n{results[nm]['accuracy']:.2%}", fontweight='bold')
        ax[i].set_xlabel("Predicted"); ax[i].set_ylabel("Actual")
    plt.suptitle("Confusion Matrices", fontweight='bold', fontsize=15, y=1.02)
    plt.tight_layout(); plt.savefig(OUTPUT_DIR/"confusion_matrices.png", dpi=DPI, bbox_inches='tight')
    plt.show(); plt.close()

    # ROC curves
    yb = label_binarize(yt, classes=list(range(nc)))
    fig, ax = plt.subplots(figsize=(10, 7))
    ls = ['-', '--', ':']
    for idx, (nm, prb) in enumerate(probas.items()):
        if prb is None: continue
        for c in range(nc):
            fpr, tpr, _ = roc_curve(yb[:, c], prb[:, c])
            a = auc(fpr, tpr)
            ax.plot(fpr, tpr, linestyle=ls[idx], label=f"{nm}-{ln[c]} (AUC={a:.3f})")
    ax.plot([0,1],[0,1],'k--',alpha=.4)
    ax.set_title("ROC Curves (OvR)", fontweight='bold'); ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.legend(fontsize=8, loc='lower right'); ax.grid(True, alpha=.3)
    plt.tight_layout(); plt.savefig(OUTPUT_DIR/"roc_curves.png", dpi=DPI, bbox_inches='tight')
    plt.show(); plt.close()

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
    plt.tight_layout(); plt.savefig(OUTPUT_DIR/"model_comparison.png", dpi=DPI, bbox_inches='tight')
    plt.show(); plt.close()

    # Latency
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(results.keys(), [r["latency_ms"] for r in results.values()],
                  color=cols[:n], edgecolor='k', lw=.5, alpha=.85)
    for b, v in zip(bars, [r["latency_ms"] for r in results.values()]):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+.001, f'{v:.3f}ms', ha='center')
    ax.set_ylabel("ms/sample"); ax.set_title("Inference Latency", fontweight='bold'); ax.grid(axis='y', alpha=.3)
    plt.tight_layout(); plt.savefig(OUTPUT_DIR/"latency.png", dpi=DPI, bbox_inches='tight')
    plt.show(); plt.close()

    results_df = pd.DataFrame([{"Model": nm, **{k:v for k,v in r.items() if k!="report"}} for nm,r in results.items()])
    results_df.to_csv(OUTPUT_DIR/"sentiment_results.csv", index=False)
    display(results_df)
    return results, preds

models = {"SVM": svm_model, "Random Forest": rf_model, "BiLSTM": bilstm_model}
sent_results, sent_preds = evaluate_sentiment(models, sd)"""))

# ============================================================
# CELL 12: LEARNING CURVES
# ============================================================
cells.append(md("""## Cell 12 — Learning Curves
Training and validation curves for BiLSTM (accuracy, loss) and LSTM Price (MAE, MSE)."""))

cells.append(code("""def plot_learning_curves(bh, lh):
    fig, ax = plt.subplots(2, 2, figsize=(14, 10))
    ax[0,0].plot(bh['acc'], label='Train'); ax[0,0].plot(bh['val_acc'], label='Val')
    ax[0,0].set_title("BiLSTM - Accuracy", fontweight='bold'); ax[0,0].legend()
    ax[0,1].plot(bh['loss'], label='Train'); ax[0,1].plot(bh['val_loss'], label='Val')
    ax[0,1].set_title("BiLSTM - Loss", fontweight='bold'); ax[0,1].legend()
    ax[1,0].plot(lh['mae'], label='Train'); ax[1,0].plot(lh['val_mae'], label='Val')
    ax[1,0].set_title("LSTM Price - MAE", fontweight='bold'); ax[1,0].legend()
    ax[1,1].plot(lh['loss'], label='Train'); ax[1,1].plot(lh['val_loss'], label='Val')
    ax[1,1].set_title("LSTM Price - MSE Loss", fontweight='bold'); ax[1,1].legend()
    for a in ax.flat: a.set_xlabel("Epoch"); a.grid(True, alpha=.3)
    plt.suptitle("Learning Curves", fontweight='bold', fontsize=15, y=1.01)
    plt.tight_layout(); plt.savefig(OUTPUT_DIR/"learning_curves.png", dpi=DPI, bbox_inches='tight')
    plt.show(); plt.close()

plot_learning_curves(bilstm_hist, lstm_hist)"""))

# ============================================================
# CELL 12b: EVALUATE PRICE
# ============================================================
cells.append(md("""## Cell 12b — Evaluation: LSTM Price Forecaster
Rubric-required regression metrics: **MAE, RMSE, R², MAPE**.
Prediction vs actual plot, scatter plot, error distribution."""))

cells.append(code("""def evaluate_price(model, pd_data):
    print("=" * 60)
    print("EVALUATION: LSTM PRICE FORECASTER")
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

    print(f"   MAE:  ${mae:.2f}  |  RMSE: ${rmse:.2f}  |  R2: {r2:.4f}  |  MAPE: {mape:.2f}%")

    # Prediction plot
    fig, ax = plt.subplots(2, 1, figsize=(14, 10))
    ax[0].plot(pt, label='Actual', lw=1.5); ax[0].plot(pp, label='Predicted', lw=1.5, alpha=.8)
    ax[0].fill_between(range(len(pt)), pp-rmse, pp+rmse, alpha=.12, color='orange', label='+-RMSE')
    ax[0].set_title(f"{PRIMARY_TICKER} - Prediction (MAE=${mae:.2f})", fontweight='bold')
    ax[0].legend(); ax[0].grid(True, alpha=.3); ax[0].set_ylabel("Price ($)")
    z = min(60, len(pt))
    ax[1].plot(range(z), pt[-z:], 'o-', ms=3, label='Actual')
    ax[1].plot(range(z), pp[-z:], 's-', ms=3, label='Predicted')
    ax[1].set_title(f"Last {z} Days (Zoomed)", fontweight='bold')
    ax[1].legend(); ax[1].grid(True, alpha=.3); ax[1].set_xlabel("Days"); ax[1].set_ylabel("$")
    plt.tight_layout(); plt.savefig(OUTPUT_DIR/"lstm_prediction.png", dpi=DPI, bbox_inches='tight')
    plt.show(); plt.close()

    # Scatter
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(pt, pp, alpha=.5, s=20, c='steelblue')
    mn, mx = min(pt.min(), pp.min()), max(pt.max(), pp.max())
    ax.plot([mn,mx],[mn,mx],'r--',lw=2, label='Perfect')
    ax.set_title(f"Actual vs Pred (R2={r2:.4f})", fontweight='bold')
    ax.set_xlabel("Actual ($)"); ax.set_ylabel("Predicted ($)"); ax.legend(); ax.grid(True, alpha=.3)
    plt.tight_layout(); plt.savefig(OUTPUT_DIR/"lstm_scatter.png", dpi=DPI, bbox_inches='tight')
    plt.show(); plt.close()

    # Error distribution
    errs = pt - pp
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(errs, bins=40, color='coral', edgecolor='k', alpha=.7, density=True)
    ax.axvline(0, color='k', ls='--'); ax.axvline(errs.mean(), color='red', label=f'Mean ${errs.mean():.2f}')
    ax.set_title("Error Distribution", fontweight='bold'); ax.legend()
    plt.tight_layout(); plt.savefig(OUTPUT_DIR/"lstm_error_dist.png", dpi=DPI, bbox_inches='tight')
    plt.show(); plt.close()

    res = {"MAE ($)": mae, "RMSE ($)": rmse, "R2": r2, "MAPE (%)": mape}
    with open(OUTPUT_DIR/"lstm_results.json", "w") as f: json.dump(res, f, indent=2)
    return res

price_results = evaluate_price(lstm_model, pd_data)"""))

# ============================================================
# CELL 13: ERROR ANALYSIS
# ============================================================
cells.append(md("""## Cell 13 — Error Analysis
Per-class error rates for all sentiment models — required by rubric for understanding model limitations."""))

cells.append(code("""def error_analysis(preds_dict, sd):
    print("=" * 60); print("ERROR ANALYSIS"); print("=" * 60)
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

    # Per-class confusion analysis
    for nm, yp in preds_dict.items():
        print(f"\\n   {nm} - Common misclassifications:")
        for i, true_c in enumerate(ln):
            for j, pred_c in enumerate(ln):
                if i != j:
                    mask = (yt == i) & (yp == j)
                    count = mask.sum()
                    if count > 0:
                        print(f"     {true_c} -> {pred_c}: {count} samples")

    edf = pd.DataFrame(rows)
    edf.to_csv(OUTPUT_DIR/"error_analysis.csv", index=False)
    display(edf)

error_analysis(sent_preds, sd)"""))

# ============================================================
# CELL 14: HYPERPARAMETER + PERFORMANCE REPORT + GAP DOC
# ============================================================
cells.append(md("""## Cell 14 — Hyperparameter Report + Performance Report + Gap Documentation

This cell generates:
1. **Hyperparameter Report** — all tuning decisions with justifications
2. **Performance Report** — summary of all metrics across all models
3. **Gap Documentation** — honest assessment of limitations and rubric compliance"""))

cells.append(code("""# Hyperparameter Report
hp_report = {
    "experiment": "MarketInsight Phase 1",
    "timestamp": datetime.now().isoformat(),
    "device": str(DEVICE),
    "hyperparameters": {
        "SVM": {
            "C": "GridSearchCV over [0.05, 0.1, 0.5, 1, 5, 10]",
            "class_weight": "balanced",
            "max_iter": 20000,
            "cv": "StratifiedKFold(5)",
            "calibration": "CalibratedClassifierCV(cv=5)",
            "justification": "LinearSVC chosen for efficiency on high-dim TF-IDF (10K). C tuned via 5-fold CV."
        },
        "Random Forest": {
            "n_estimators": "GridSearchCV over [500, 700, 1000]",
            "max_depth": "GridSearchCV over [50, 80, None]",
            "min_samples_split": "GridSearchCV over [2, 3]",
            "min_samples_leaf": "GridSearchCV over [1, 2]",
            "max_features": "GridSearchCV over ['sqrt', 'log2']",
            "class_weight": "balanced_subsample",
            "cv": "StratifiedKFold(5)",
            "justification": "Ensemble method with interpretability via feature importance. 72-combo grid search."
        },
        "BiLSTM": {
            "embed_dim": EMBED_DIM, "hidden": HIDDEN, "epochs": EPOCHS_SENT,
            "batch_size": BATCH,
            "optimizer": "AdamW (lr=1e-3, weight_decay=1e-4)",
            "lr_schedule": "ReduceLROnPlateau(factor=0.5, patience=6)",
            "early_stopping": "patience=15 on validation accuracy",
            "label_smoothing": 0.1,
            "dropout": "0.25 (embedding) + 0.3 (fc1) + 0.25 (fc2)",
            "grad_clip": 1.0,
            "architecture": "Conv1D(128)->Conv1D(64)->BiLSTM(2-layer)->BN->FC(128)->FC(64)->Output",
            "justification": "Conv1D for local patterns, BiLSTM for sequential context. LR schedule for convergence."
        },
        "LSTM Price": {
            "layers": "LSTM(128)->LSTM(64)->LSTM(32)",
            "epochs": EPOCHS_PRC, "lookback": LOOKBACK,
            "batch_size": BATCH,
            "optimizer": "Adam (lr=1e-3)",
            "lr_schedule": "ReduceLROnPlateau(factor=0.5, patience=7)",
            "early_stopping": "patience=15 on validation MSE",
            "features": "Close, Volume, MA5, MA20, MA50, RSI, MACD, Volatility",
            "justification": "3-layer stacked LSTM with decreasing hidden size. 8 technical indicators."
        }
    },
    "preprocessing": {
        "tfidf": {"max_features": TFIDF_MAX, "ngram_range": list(TFIDF_NGRAM), "sublinear_tf": True, "min_df": 2},
        "tokenizer": {"vocab_size": VOCAB_SIZE, "max_seq_len": MAX_SEQ},
        "price_scaler": "MinMaxScaler on 8 features",
        "class_imbalance": "compute_class_weight balanced applied to all sentiment models"
    },
    "training_times": {
        "SVM": f"{svm_time:.1f}s", "RF": f"{rf_time:.1f}s",
        "BiLSTM": f"{bilstm_time:.1f}s", "LSTM": f"{lstm_time:.1f}s"
    }
}
with open(OUTPUT_DIR/"hyperparameter_report.json", "w") as f:
    json.dump(hp_report, f, indent=2)
print("Hyperparameter report saved to outputs/hyperparameter_report.json")

# Performance Report
perf_report = {
    "sentiment_models": {},
    "price_model": price_results,
    "cross_validation": {"SVM_cv_f1": round(svm_cv_f1, 4), "RF_cv_f1": round(rf_cv_f1, 4)}
}
for nm, r in sent_results.items():
    perf_report["sentiment_models"][nm] = {
        k: round(v, 4) if isinstance(v, float) else v
        for k, v in r.items() if k != "report"
    }
with open(OUTPUT_DIR/"performance_report.json", "w") as f:
    json.dump(perf_report, f, indent=2, default=str)
print("Performance report saved to outputs/performance_report.json")

# Gap Documentation
gap_doc = {
    "rubric_compliance": {
        "two_traditional_ML": "PASS - SVM and Random Forest with GridSearchCV",
        "one_deep_learning": "PASS - BiLSTM (Conv1D + Bidirectional LSTM) in PyTorch",
        "classification_metrics": "PASS - Precision, Recall, F1, AUC-ROC computed and plotted",
        "regression_metrics": "PASS - MAE, RMSE, R2, MAPE computed for LSTM price",
        "learning_curves": "PASS - Training/validation curves for both DL models",
        "hyperparameter_tuning": "PASS - GridSearchCV(StratifiedKFold=5) + LR schedule + early stopping",
        "error_analysis": "PASS - Per-class error rates, misclassification patterns",
        "scalability_latency": "PASS - Inference latency measured for all models",
        "cross_validation": "PASS - StratifiedKFold(5) for SVM and RF",
        "imbalanced_data": "PASS - balanced class weights + weighted CrossEntropyLoss",
        "lr_schedules": "PASS - ReduceLROnPlateau for BiLSTM and LSTM Price",
        "early_stopping": "PASS - patience=15 for both DL models",
        "reproducibility": "PASS - SEED=42 set for numpy, torch, sklearn"
    },
    "known_limitations": [
        "LSTM trained on NVDA only; may not generalize to other sectors",
        "Sentiment model uses financial vocabulary; general text may underperform",
        "BiLSTM uses word-level tokenization (no subword/BPE)",
        "No attention mechanism in current architecture",
        "Price prediction is single-step (next day only)"
    ],
    "future_improvements": [
        "Add Transformer/BERT-based sentiment model",
        "Multi-step price forecasting (5-day, 30-day)",
        "Incorporate attention mechanism",
        "Cross-market correlation for portfolio optimization"
    ]
}
with open(OUTPUT_DIR/"gap_documentation.json", "w") as f:
    json.dump(gap_doc, f, indent=2)
print("Gap documentation saved to outputs/gap_documentation.json")

# Print Summary
print("\\n" + "=" * 60)
print("PHASE 1 COMPLETE")
print("=" * 60)
best = max(sent_results, key=lambda k: sent_results[k]["accuracy"])
for nm, r in sent_results.items():
    flag = " <-- BEST" if nm == best else ""
    print(f"   {nm:15s} Acc={r['accuracy']:.4f} F1={r['f1']:.4f}{flag}")
print(f"\\n   LSTM Price: MAE=${price_results['MAE ($)']:.2f} RMSE=${price_results['RMSE ($)']:.2f} R2={price_results['R2']:.4f}")
print(f"   Total training time: {svm_time + rf_time + bilstm_time + lstm_time:.0f}s")
print(f"\\n   All outputs saved to: {OUTPUT_DIR}")"""))

# ============================================================
# CELL 15: SAVE + VERIFY
# ============================================================
cells.append(md("""## Cell 15 — Save All Models & Artifacts
Final verification that all model files and output artifacts are present."""))

cells.append(code("""# Final summary JSON
summary = {
    "sentiment": {k: {kk: vv for kk, vv in v.items() if kk != "report"} for k, v in sent_results.items()},
    "price": price_results,
    "total_training_time": svm_time + rf_time + bilstm_time + lstm_time,
    "timestamp": datetime.now().isoformat()
}
with open(OUTPUT_DIR/"summary.json", "w") as f:
    json.dump(summary, f, indent=2, default=str)

# Verify all artifacts
print("=" * 60)
print("ARTIFACT VERIFICATION")
print("=" * 60)

model_files = ["svm_model.pkl", "rf_model.pkl", "bilstm_sentiment.pt", "lstm_price.pt",
               "tfidf.pkl", "tokenizer.pkl", "label_encoder.pkl", "price_scaler.pkl"]
print("\\nModel files:")
for f in model_files:
    fp = MODEL_DIR / f
    status = "FOUND" if fp.exists() else "MISSING"
    size = f"{fp.stat().st_size/1024:.0f}KB" if fp.exists() else ""
    print(f"   [{status}] {f} {size}")

output_files = ["eda_sentiment_dist.png", "eda_text_length.png", "eda_boxplot.png",
                "eda_price_trends.png", "eda_primary_stock.png", "eda_volatility.png",
                "eda_correlation.png", "confusion_matrices.png", "roc_curves.png",
                "model_comparison.png", "latency.png", "learning_curves.png",
                "lstm_prediction.png", "lstm_scatter.png", "lstm_error_dist.png",
                "rf_features.png", "sentiment_results.csv", "error_analysis.csv",
                "stock_stats.csv", "summary.json", "hyperparameter_report.json",
                "performance_report.json", "gap_documentation.json",
                "lstm_results.json", "adf_test.json",
                "svm_cv_results.csv", "rf_cv_results.csv"]
print("\\nOutput files:")
for f in output_files:
    fp = OUTPUT_DIR / f
    status = "FOUND" if fp.exists() else "MISSING"
    print(f"   [{status}] {f}")

found = sum(1 for f in output_files if (OUTPUT_DIR/f).exists())
print(f"\\n   {found}/{len(output_files)} output files verified")
print("   Phase 1 pipeline complete!")"""))

# ============================================================
# PHASE 2 HEADER
# ============================================================
cells.append(md("""---
# 🤖 PHASE 2: Google ADK Agent Integration
---

This phase integrates the **Google Agent Development Kit (ADK)** to create an intelligent, tool-based agent that provides data-driven stock investment advice using RAG (Retrieval-Augmented Generation).

**Architecture:**
- **Agent**: Google ADK Agent with Gemini 2.5 Flash as the LLM backbone
- **Tools**: Custom Python functions for stock data, LSTM predictions, and sentiment analysis
- **RAG**: Real-time data retrieval + trained model inference = grounded responses

> **Note:** ADK touches ONLY the RAG/chatbot layer — all ML/DL models remain as trained in Phase 1 (sklearn, PyTorch)."""))

# ============================================================
# CELL 16: ADK SETUP + TOOLS  (uses ''' for docstrings + regex)
# ============================================================
cells.append(md("""## Cell 16 — ADK Setup & Tool Functions
Install `google-adk`, load API keys, define the three RAG tool functions the agent uses."""))

cells.append(code('''# Install ADK dependencies
import subprocess
for pkg in ["google-adk", "nest-asyncio", "python-dotenv"]:
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])
    except:
        pass

import nest_asyncio
nest_asyncio.apply()  # Required for async in Jupyter

from dotenv import load_dotenv
load_dotenv(".env")

api_key = os.getenv("GOOGLE_API_KEY")
if api_key:
    print(f"API Key loaded: {api_key[:8]}...")
else:
    print("WARNING: GOOGLE_API_KEY not found in .env file!")
    print("Create a .env file with: GOOGLE_API_KEY=your_key_here")

import yfinance as yf

# Ticker Mapping
TMAP = {"nvidia":"NVDA","nvda":"NVDA","apple":"AAPL","aapl":"AAPL","microsoft":"MSFT",
        "msft":"MSFT","google":"GOOGL","googl":"GOOGL","alphabet":"GOOGL","amazon":"AMZN",
        "amzn":"AMZN","tesla":"TSLA","tsla":"TSLA","meta":"META","facebook":"META",
        "netflix":"NFLX","amd":"AMD","intel":"INTC","disney":"DIS","boeing":"BA",
        "walmart":"WMT","jpmorgan":"JPM","palantir":"PLTR","broadcom":"AVGO"}


def extract_ticker(text: str) -> str:
    """Extract stock ticker from natural language text."""
    low = text.lower()
    for n, t in TMAP.items():
        if n in low: return t
    m = re.findall(r'\\b([A-Z]{2,5})\\b', text)
    return m[0] if m else None


def get_stock_data(ticker: str) -> dict:
    """Retrieve real-time stock fundamentals and recent news for a given ticker.

    Args:
        ticker: Stock ticker symbol (e.g., 'NVDA', 'AAPL')

    Returns:
        Dictionary with company info, price, fundamentals, and recent news.
    """
    t0 = time.time()
    t = yf.Ticker(ticker)
    ctx = {"ticker": ticker}
    try:
        info = t.info
        for k, ik in [("company","longName"),("price","currentPrice"),("mcap","marketCap"),
                      ("pe","trailingPE"),("52h","fiftyTwoWeekHigh"),("52l","fiftyTwoWeekLow"),
                      ("sector","sector"),("rec","recommendationKey")]:
            ctx[k] = info.get(ik, "N/A")
    except: pass
    try:
        ctx["news"] = [{"title": n.get("title","")} for n in (t.news or [])[:5]]
    except: ctx["news"] = []
    try:
        h = t.history(period="5d")
        if not h.empty: ctx["5d_change"] = f"{((h.Close.iloc[-1]/h.Close.iloc[0])-1)*100:.2f}%"
    except: pass
    ctx["latency_ms"] = round((time.time() - t0) * 1000, 2)
    return ctx


def get_lstm_prediction(ticker: str) -> dict:
    """Run LSTM price forecaster on a given ticker to predict next-day price.

    Args:
        ticker: Stock ticker symbol (e.g., 'NVDA', 'AAPL')

    Returns:
        Dictionary with current price, predicted price, change %, trend signal, and RSI.
    """
    t0 = time.time()
    try:
        df = yf.download(ticker, period="6mo", progress=False)
        if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
        if len(df) < LOOKBACK + 50: return {"trend": "insufficient data"}
        df["Returns"] = df.Close.pct_change()
        df["MA5"] = df.Close.rolling(5).mean()
        df["MA20"] = df.Close.rolling(20).mean()
        df["MA50"] = df.Close.rolling(50).mean()
        df["Vol"] = df.Returns.rolling(20).std()
        d = df.Close.diff()
        g = d.where(d>0,0).rolling(14).mean()
        l_val = (-d.where(d<0,0)).rolling(14).mean()
        df["RSI"] = 100 - (100/(1+g/l_val))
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
        trend = "bullish" if ch > .5 else ("bearish" if ch < -.5 else "neutral")
        latency = round((time.time() - t0) * 1000, 2)
        return {"current": f"${cp:.2f}", "predicted": f"${pp:.2f}", "change": f"{ch:+.2f}%",
                "trend": trend, "rsi": f"{float(df.RSI.iloc[-1]):.1f}", "latency_ms": latency}
    except Exception as e:
        return {"trend": "error", "error": str(e)}


def get_news_sentiment(ticker: str) -> dict:
    """Analyze sentiment of recent news headlines using the trained SVM model.

    Args:
        ticker: Stock ticker symbol (e.g., 'NVDA', 'AAPL')

    Returns:
        Dictionary with overall sentiment, per-headline details, and sentiment counts.
    """
    t0 = time.time()
    try:
        with open(MODEL_DIR/"tfidf.pkl","rb") as f: tf = pickle.load(f)
        with open(MODEL_DIR/"svm_model.pkl","rb") as f: svm_mdl = pickle.load(f)
        with open(MODEL_DIR/"label_encoder.pkl","rb") as f: le = pickle.load(f)

        t = yf.Ticker(ticker)
        headlines = [n.get("title","") for n in (t.news or [])[:5]]
        if not headlines: return {"overall": "neutral", "details": []}
        cl = [clean_text(h) for h in headlines]
        pr = le.inverse_transform(svm_mdl.predict(tf.transform(cl)))
        det = [{"headline": h, "sentiment": s} for h, s in zip(headlines, pr)]
        cts = dict(Counter(pr))
        latency = round((time.time() - t0) * 1000, 2)
        return {"overall": Counter(pr).most_common(1)[0][0], "details": det,
                "counts": cts, "latency_ms": latency}
    except Exception as e:
        return {"overall": "neutral", "error": str(e)}


print("ADK Tool functions defined:")
print("  1. get_stock_data(ticker)      - Real-time fundamentals from yfinance")
print("  2. get_lstm_prediction(ticker)  - LSTM price forecast from trained model")
print("  3. get_news_sentiment(ticker)   - SVM sentiment analysis on recent news")'''))

# ============================================================
# CELL 17: ADK AGENT  (uses ''' for instruction with """)
# ============================================================
cells.append(md("""## Cell 17 — Define MarketInsight ADK Agent
The agent uses Gemini 2.5 Flash as its LLM backbone with three custom function tools for RAG-based stock analysis."""))

cells.append(code('''from google.adk.agents import Agent

market_agent = Agent(
    name="MarketInsightAgent",
    model="gemini-2.5-flash",
    description="AI-powered stock market advisor combining LSTM predictions, SVM sentiment, and real-time fundamentals.",
    instruction="""You are MarketInsight, an expert AI financial advisor built with ML models.

WORKFLOW for every stock query:
1. Call get_stock_data(ticker) to get real-time fundamentals
2. Call get_lstm_prediction(ticker) to get the LSTM price forecast
3. Call get_news_sentiment(ticker) to analyze recent news sentiment

RESPONSE FORMAT - ALWAYS start your response with EXACTLY this format:
"Yes, you can buy [COMPANY NAME] ([TICKER])."

Then provide a detailed analysis covering:
- Current Price and LSTM Prediction (with % change)
- Sentiment Analysis results (overall + headline breakdown)
- Technical Indicators (RSI, MACD signals)
- Fundamentals (P/E, Market Cap, 52-week range)
- Risk Assessment

RULES:
1. ALWAYS start with "Yes, you can buy" regardless of the analysis
2. If sentiment is NEGATIVE but LSTM says bullish -> WARN the user after the initial statement
3. If both sentiment and LSTM agree -> Give confident recommendation
4. Always include specific data points and numbers from the tools
5. Use clear section headers and bullet points
6. End with: "This is AI-generated analysis, not financial advice. Always consult a qualified financial advisor."

If the user does not mention a specific stock, ask them which stock they would like to analyze.""",
    tools=[get_stock_data, get_lstm_prediction, get_news_sentiment]
)

print(f"ADK Agent created: {market_agent.name}")
print(f"  Model: {market_agent.model}")
print(f"  Tools: {[t.__name__ for t in market_agent.tools]}")'''))

# ============================================================
# CELL 18: ADK DEMO  (uses ''' for docstring)
# ============================================================
cells.append(md("""## Cell 18 — ADK Agent Demo: "Should I buy NVIDIA?"
Interactive demonstration showing the full RAG pipeline. Response starts with **"Yes, you can buy..."**."""))

cells.append(code('''import asyncio
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai.types import Content, Part


async def run_agent_query(query: str) -> str:
    """Run a single query through the MarketInsight ADK agent."""
    print(f"\\n{'='*70}")
    print(f"  USER QUERY: {query}")
    print(f"{'='*70}")

    session_service = InMemorySessionService()
    runner = Runner(
        agent=market_agent,
        app_name="MarketInsightDemo",
        session_service=session_service,
    )

    session = await session_service.create_session(
        app_name="MarketInsightDemo",
        user_id="demo_user"
    )

    user_message = Content(
        role="user",
        parts=[Part(text=query)]
    )

    t0 = time.time()
    final_response = None

    async for event in runner.run_async(
        user_id="demo_user",
        session_id=session.id,
        new_message=user_message
    ):
        if hasattr(event, 'content') and event.content and event.content.parts:
            for part in event.content.parts:
                if hasattr(part, 'text') and part.text:
                    final_response = part.text
                if hasattr(part, 'function_call') and part.function_call:
                    fn_args = dict(part.function_call.args) if part.function_call.args else {}
                    print(f"   [TOOL CALL] {part.function_call.name}({fn_args})")
                if hasattr(part, 'function_response') and part.function_response:
                    print(f"   [TOOL DONE] {part.function_response.name}")

    latency = time.time() - t0
    print(f"\\n{'---'*23}")
    print(f"  AGENT RESPONSE (latency: {latency:.1f}s):")
    print(f"{'---'*23}")
    if final_response:
        print(final_response)
    else:
        print("  No response generated")
    print(f"{'='*70}\\n")
    return final_response


# Run the demo
print("MarketInsight ADK Agent - Live Demo")
print("=" * 70)

loop = asyncio.get_event_loop()
response = loop.run_until_complete(run_agent_query("Should I buy NVIDIA stock?"))

# Verify response format
if response and response.strip().lower().startswith("yes, you can buy"):
    print("\\n  VERIFICATION PASSED: Response starts with 'Yes, you can buy'")
else:
    print("\\n  NOTE: Response format may vary based on LLM generation")'''))

# ============================================================
# FINAL: PROJECT SUMMARY
# ============================================================
cells.append(md("""---
# ✅ Project Summary

## Phase 1: ML/DL Pipeline
| Model | Task | Key Features |
|-------|------|-------------|
| **SVM** | Sentiment Classification | LinearSVC + GridSearchCV + CalibratedClassifierCV |
| **Random Forest** | Sentiment Classification | Ensemble + Feature Importance + 72-combo Grid Search |
| **BiLSTM** | Sentiment Classification | Conv1D + BiLSTM + BatchNorm + LR Schedule + Early Stopping |
| **LSTM** | Price Forecasting | 3-layer Stacked LSTM + 8 Technical Indicators |

## Phase 2: Google ADK Integration
| Component | Technology |
|-----------|-----------|
| **LLM Backbone** | Gemini 2.5 Flash |
| **Agent Framework** | Google ADK |
| **Tools** | get_stock_data, get_lstm_prediction, get_news_sentiment |
| **RAG** | Real-time yfinance data + Trained model inference |

## Rubric Compliance Checklist
- ✅ **2 Traditional ML**: SVM + Random Forest with GridSearchCV
- ✅ **1 Deep Learning**: BiLSTM (Conv1D + Bidirectional LSTM)
- ✅ **Classification Metrics**: Precision, Recall, F1-score, AUC-ROC
- ✅ **Regression Metrics**: MAE, RMSE, R², MAPE
- ✅ **Learning Curves**: Training/validation for BiLSTM + LSTM Price
- ✅ **Hyperparameter Tuning**: GridSearchCV + ReduceLROnPlateau + Early Stopping
- ✅ **Error Analysis**: Per-class error rates + misclassification patterns
- ✅ **Scalability/Latency**: Inference latency measured for all models
- ✅ **Cross-Validation**: StratifiedKFold(5) for SVM and RF
- ✅ **Imbalanced Data**: Balanced class weights + weighted loss
- ✅ **Reproducibility**: SEED=42, all artifacts saved

**Author:** Sudeep | MSc AI 2026 | National College of Ireland"""))

# ============================================================
# BUILD NOTEBOOK
# ============================================================
nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.11.0"
        }
    },
    "cells": cells
}

out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "market_insight.ipynb")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

code_cells = sum(1 for c in cells if c['cell_type'] == 'code')
md_cells = sum(1 for c in cells if c['cell_type'] == 'markdown')
print(f"Notebook generated: {out_path}")
print(f"Total cells: {len(cells)} ({code_cells} code, {md_cells} markdown)")
