import time
import pandas as pd
import yfinance as yf
import pickle
import torch
import torch.nn as nn
import numpy as np
import re
from pathlib import Path
from collections import Counter
from google.adk.agents import Agent

# Notebook constants
BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "models"
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
LOOKBACK = 60

# --- Extracted ML Logic ---

def clean_text(t):
    t = str(t).lower()
    t = re.sub(r'[^a-zA-Z\s]', ' ', t)
    return re.sub(r'\s+', ' ', t).strip()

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

def get_stock_data(ticker: str) -> dict:
    """Retrieve real-time stock fundamentals and recent news"""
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
    """Run LSTM to predict next-day price"""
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
        
        # Load scaler and model
        try:
            with open(MODEL_DIR/"price_scaler.pkl","rb") as f: sc = pickle.load(f)
            nf = len(feats)
            mdl = LSTMPrice(nf).to(DEVICE)
            mdl.load_state_dict(torch.load(MODEL_DIR/"lstm_price.pt", map_location=DEVICE, weights_only=True))
            mdl.eval()
        except FileNotFoundError:
            return {"trend": "error", "error": "Model files not found. Ensure 'price_scaler.pkl' and 'lstm_price.pt' are in models/"}
            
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
    """Analyze sentiment of recent news headlines"""
    t0 = time.time()
    try:
        try:
            with open(MODEL_DIR/"tfidf.pkl","rb") as f: tf = pickle.load(f)
            with open(MODEL_DIR/"svm_model.pkl","rb") as f: svm_mdl = pickle.load(f)
            with open(MODEL_DIR/"label_encoder.pkl","rb") as f: le = pickle.load(f)
        except Exception as e:
            return {"overall": "neutral", "error": "Sentiment models not found in models/ - " + str(e)}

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

# --- ADK Agent Definition ---
agent = Agent(
    name="MarketInsightAgent",
    model="gemini-2.5-flash",
    description="AI stock market advisor using LSTM predictions, SVM sentiment, and real-time data",
    instruction="""You are MarketInsight, a stock market advisor built with ML models.

WORKFLOW for every stock query:
1. Call get_stock_data(ticker) for fundamentals
2. Call get_lstm_prediction(ticker) for price forecast
3. Call get_news_sentiment(ticker) for news sentiment

RESPONSE FORMAT:
Start with: "Yes, you can buy [COMPANY] ([TICKER])."

Then provide analysis covering:
- Current Price and LSTM Prediction (with % change)
- Sentiment Analysis results
- Technical Indicators (RSI, MACD)
- Fundamentals (P/E, Market Cap, 52-week range)
- Risk Assessment

RULES:
1. Always start with "Yes, you can buy" regardless of analysis
2. If sentiment is negative but LSTM says bullish, WARN user
3. If both sentiment and LSTM agree, give confident recommendation
4. Include specific data points and numbers
5. Use clear section headers and bullet points
6. End with: "This is AI-generated analysis, not financial advice. Consult a financial advisor."

If user doesn't mention a stock, ask which stock to analyze.""",
    tools=[get_stock_data, get_lstm_prediction, get_news_sentiment]
)
