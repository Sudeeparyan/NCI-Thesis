"""
MarketInsight — Hybrid AI Stock Prediction
===========================================
Combines LSTM (historical patterns) with Google Gemini (real-time intelligence)
to produce smarter stock price forecasts.

Run:  streamlit run app.py
"""

import os

# Suppress noisy framework logs
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import timedelta
from dotenv import load_dotenv

from data_fetcher import get_stock_data, get_current_price
from lstm_predictor import LSTMPredictor
from market_agent import MarketIntelligenceAgent
from hybrid_engine import HybridPredictionEngine

load_dotenv()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MarketInsight — AI Stock Prediction",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
.main-header{font-size:2.4em;font-weight:800;text-align:center;
  background:linear-gradient(90deg,#1a73e8,#34a853);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;}
.sub-header{text-align:center;color:#888;margin-bottom:1.2em;}
.insight-box{background:#1a1a2e;border-left:4px solid #1a73e8;
  padding:15px;border-radius:0 8px 8px 0;margin:10px 0;}
.buy{color:#34a853;font-weight:bold;font-size:1.2em;}
.sell{color:#ea4335;font-weight:bold;font-size:1.2em;}
.hold{color:#fbbc04;font-weight:bold;font-size:1.2em;}
</style>""",
    unsafe_allow_html=True,
)

# ── Session state defaults ────────────────────────────────────────────────────
for key, default in [
    ("chat_history", []),
    ("analysis_done", False),
    ("results", None),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📈 MarketInsight")
    st.markdown("_AI-Powered Stock Prediction_")
    st.markdown("---")

    ticker = st.text_input(
        "Stock Ticker",
        value="AAPL",
        help="Any Yahoo Finance ticker — e.g. AAPL, GOOGL, TSLA, MSFT, AMZN",
    ).upper().strip()

    period = st.selectbox("Historical Data Period", ["1y", "2y", "3y", "5y"], index=1)
    forecast_days = st.slider("Forecast Days", min_value=3, max_value=30, value=7)

    analyze_btn = st.button("🔍 Analyse Stock", type="primary", use_container_width=True)

    st.markdown("---")
    st.markdown(
        """### 🎓 Thesis Summary
**Problem:** LSTM models fail when sudden real-world events occur (wars, policy changes, pandemics).

**Solution:** Hybrid LSTM + Google Gemini AI that combines historical patterns with live intelligence.

**Key Innovation:** Dynamic weighting — during calm markets LSTM leads; during breaking events AI takes over."""
    )

# ── Gemini agent (lazy init) ─────────────────────────────────────────────────
api_key = os.getenv("GOOGLE_API_KEY", "")
agent = MarketIntelligenceAgent(api_key) if api_key else None

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<p class="main-header">MarketInsight 📈</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">Hybrid AI Stock Prediction — LSTM + Real-Time Intelligence</p>',
    unsafe_allow_html=True,
)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_pred, tab_chat, tab_perf, tab_method = st.tabs(
    ["🔮 Prediction Dashboard", "💬 AI Chat", "📊 Model Performance", "📖 Methodology"]
)

# ══════════════════════════════════════════════════════════════════════════════
# ANALYSIS PIPELINE (triggered by button)
# ══════════════════════════════════════════════════════════════════════════════
if analyze_btn:
    if not api_key:
        st.error("⚠️ GOOGLE_API_KEY not found — add it to the `.env` file.")
        st.stop()

    with st.status("Running Analysis Pipeline …", expanded=True) as status:
        try:
            # 1️⃣ Fetch data
            status.write("📊 Fetching stock data from Yahoo Finance …")
            df = get_stock_data(ticker, period)
            price_info = get_current_price(ticker)
            current_price = price_info["current_price"]
            close_prices = df["Close"].values

            # 2️⃣ Train LSTM
            status.write("🧠 Training LSTM neural network …")
            lstm = LSTMPredictor(lookback=60, epochs=50, batch_size=32)
            train_hist = lstm.train(close_prices)

            # 3️⃣ LSTM predictions + evaluation
            status.write("🔮 Generating LSTM predictions …")
            lstm_preds = lstm.predict_future(close_prices, days=forecast_days)
            eval_metrics = lstm.evaluate(close_prices)

            # 4️⃣ AI real-time analysis
            status.write("🤖 Running Gemini AI analysis …")
            ai_analysis = agent.analyze_stock(ticker, lstm_preds, current_price)

            # 5️⃣ Hybrid combination
            status.write("⚡ Computing hybrid predictions …")
            hybrid = HybridPredictionEngine.combine(
                lstm_preds, ai_analysis, current_price
            )

            # Store everything in session state
            st.session_state.results = {
                "df": df,
                "price_info": price_info,
                "current_price": current_price,
                "lstm_predictions": lstm_preds.tolist(),
                "eval_metrics": eval_metrics,
                "ai_analysis": ai_analysis,
                "hybrid": hybrid,
                "train_history": train_hist,
                "ticker": ticker,
                "forecast_days": forecast_days,
            }
            st.session_state.analysis_done = True

            status.update(label="✅ Analysis complete!", state="complete")
        except Exception as exc:
            status.update(label="❌ Analysis failed", state="error")
            st.error(f"Error: {exc}")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — PREDICTION DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
with tab_pred:
    if st.session_state.analysis_done and st.session_state.results:
        r = st.session_state.results
        hybrid = r["hybrid"]
        ai = r["ai_analysis"]
        cp = r["current_price"]

        # ── Metric cards ──────────────────────────────────────────────────
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "Current Price",
            f"${cp:.2f}",
            r["price_info"].get("name", r["ticker"]),
        )
        c2.metric(
            "LSTM Forecast",
            f"${hybrid['lstm_final']:.2f}",
            f"{hybrid['lstm_change']:+.2f}%",
        )
        c3.metric(
            "Hybrid Forecast",
            f"${hybrid['hybrid_final']:.2f}",
            f"{hybrid['hybrid_change']:+.2f}%",
        )
        rec = hybrid["recommendation"]
        c4.metric("Recommendation", rec, f"Confidence {hybrid['confidence']}%")

        st.markdown("---")

        # ── Forecast chart ────────────────────────────────────────────────
        st.subheader("📈 Price Forecast Comparison")

        df_hist = r["df"]
        last_date = df_hist.index[-1]
        future_dates = pd.date_range(
            start=last_date + timedelta(days=1),
            periods=r["forecast_days"],
            freq="B",
        )

        fig = go.Figure()

        # Historical (last 90 trading days)
        recent = df_hist.tail(90)
        fig.add_trace(
            go.Scatter(
                x=recent.index,
                y=recent["Close"],
                name="Historical",
                line=dict(color="#ffffff", width=2),
            )
        )
        # Connecting line from last historical to first forecast
        connect_dates = [recent.index[-1], future_dates[0]]
        fig.add_trace(
            go.Scatter(
                x=connect_dates,
                y=[recent["Close"].iloc[-1], hybrid["lstm_prices"][0]],
                showlegend=False,
                line=dict(color="#ea4335", width=1, dash="dot"),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=connect_dates,
                y=[recent["Close"].iloc[-1], hybrid["ai_prices"][0]],
                showlegend=False,
                line=dict(color="#34a853", width=1, dash="dot"),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=connect_dates,
                y=[recent["Close"].iloc[-1], hybrid["hybrid_prices"][0]],
                showlegend=False,
                line=dict(color="#1a73e8", width=1, dash="dot"),
            )
        )

        # LSTM
        fig.add_trace(
            go.Scatter(
                x=future_dates,
                y=hybrid["lstm_prices"],
                name="LSTM Prediction",
                mode="lines+markers",
                line=dict(color="#ea4335", width=2, dash="dash"),
            )
        )
        # Gemini AI
        fig.add_trace(
            go.Scatter(
                x=future_dates,
                y=hybrid["ai_prices"],
                name="Gemini AI Prediction",
                mode="lines+markers",
                line=dict(color="#34a853", width=2, dash="dot"),
            )
        )
        # Hybrid
        fig.add_trace(
            go.Scatter(
                x=future_dates,
                y=hybrid["hybrid_prices"],
                name="★ Hybrid Prediction",
                mode="lines+markers",
                line=dict(color="#1a73e8", width=3),
            )
        )

        fig.add_hline(
            y=cp,
            line_dash="dash",
            line_color="gray",
            annotation_text=f"Current ${cp:.2f}",
        )

        fig.update_layout(
            template="plotly_dark",
            height=500,
            xaxis_title="Date",
            yaxis_title="Price ($)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=0, r=0, t=30, b=0),
        )
        st.plotly_chart(fig, use_container_width=True)

        # ── AI Intelligence Report ────────────────────────────────────────
        left, right = st.columns(2)

        with left:
            st.subheader("🤖 AI Intelligence Report")
            st.markdown(
                f"""<div class="insight-box">
<b>Sentiment:</b> {ai.get('sentiment_label','N/A').upper()}
(score {ai.get('sentiment_score',0):.2f})<br>
<b>Event Impact:</b> {ai.get('event_impact','N/A')}<br>
<b>LSTM Blind Spots:</b> {ai.get('lstm_blind_spots','N/A')}
</div>""",
                unsafe_allow_html=True,
            )
            if ai.get("events_detected"):
                st.markdown("**Key Events Detected:**")
                for ev in ai["events_detected"]:
                    st.markdown(f"- {ev}")
            if ai.get("risk_factors"):
                st.markdown("**Risk Factors:**")
                for rf in ai["risk_factors"]:
                    st.markdown(f"- ⚠️ {rf}")

        with right:
            st.subheader("💡 Thesis Insight")
            st.markdown(
                f"""<div class="insight-box">
<b>Why Hybrid &gt; LSTM Alone:</b><br>
{ai.get('thesis_insight', 'Hybrid captures real-world events that pure pattern models miss.')}
</div>""",
                unsafe_allow_html=True,
            )
            st.markdown(
                f"**Weights Applied:** LSTM {hybrid['lstm_weight']:.0%} · AI {hybrid['ai_weight']:.0%}"
            )
            st.markdown("**Detailed Reasoning:**")
            st.markdown(ai.get("reasoning", "—"))

        # ── Comparison table ──────────────────────────────────────────────
        st.subheader("📊 Day-by-Day Prediction Comparison")
        comp_df = pd.DataFrame(
            {
                "Day": [f"Day {i+1}" for i in range(len(hybrid["hybrid_prices"]))],
                "LSTM ($)": [f"${p:.2f}" for p in hybrid["lstm_prices"]],
                "Gemini AI ($)": [f"${p:.2f}" for p in hybrid["ai_prices"]],
                "Hybrid ($)": [f"${p:.2f}" for p in hybrid["hybrid_prices"]],
            }
        )
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

    else:
        st.info("👈 Enter a stock ticker in the sidebar and click **Analyse Stock** to begin.")
        st.markdown(
            """
### How It Works
1. **Enter a stock ticker** — e.g. AAPL, GOOGL, TSLA, NVDA
2. **LSTM model** trains on historical price patterns
3. **Google Gemini AI** analyses current news, events & market sentiment
4. **Hybrid Engine** combines both for a smarter, event-aware forecast

### The Core Problem
Traditional LSTM models are **blind to breaking events** — wars, policy changes,
elections, tariffs. They keep predicting from patterns even as the world shifts.
Our hybrid system fixes that by injecting **real-time intelligence**.
"""
        )

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — AI CHAT
# ══════════════════════════════════════════════════════════════════════════════
with tab_chat:
    st.subheader("💬 Chat with MarketInsight AI")
    st.markdown("Ask anything about stocks, markets, or investment analysis.")

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Ask about any stock or market …"):
        if not agent:
            st.error("API key not configured — set GOOGLE_API_KEY in `.env`.")
        else:
            st.session_state.chat_history.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"):
                with st.spinner("Thinking …"):
                    reply = agent.chat(prompt)
                st.markdown(reply)
            st.session_state.chat_history.append({"role": "assistant", "content": reply})

    if not st.session_state.chat_history:
        st.markdown("**Try asking:**")
        for q in [
            "What's happening with Tesla stock today?",
            "Should I invest in NVIDIA for AI growth?",
            "Compare Apple vs Microsoft for long-term investment",
            "What global events are currently affecting the market?",
        ]:
            st.markdown(f"- _{q}_")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════════
with tab_perf:
    if st.session_state.analysis_done and st.session_state.results:
        r = st.session_state.results
        m = r["eval_metrics"]

        st.subheader(f"📊 LSTM Model Performance — {r['ticker']}")

        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("RMSE", f"${m['rmse']:.4f}")
        mc2.metric("MAE", f"${m['mae']:.4f}")
        mc3.metric("MAPE", f"{m['mape']:.2f}%")

        # Training loss
        th = r["train_history"]
        if th:
            st.subheader("Training & Validation Loss")
            fig_loss = go.Figure()
            fig_loss.add_trace(
                go.Scatter(y=th["loss"], name="Training Loss", line=dict(color="#1a73e8"))
            )
            fig_loss.add_trace(
                go.Scatter(
                    y=th["val_loss"], name="Validation Loss", line=dict(color="#ea4335")
                )
            )
            fig_loss.update_layout(
                template="plotly_dark",
                height=350,
                xaxis_title="Epoch",
                yaxis_title="Loss (MSE)",
            )
            st.plotly_chart(fig_loss, use_container_width=True)

        # Actual vs Predicted on test set
        st.subheader("Test-Set: Actual vs LSTM Predicted")
        fig_eval = go.Figure()
        fig_eval.add_trace(
            go.Scatter(
                y=m["actual"], name="Actual Price", line=dict(color="#ffffff", width=2)
            )
        )
        fig_eval.add_trace(
            go.Scatter(
                y=m["predicted"],
                name="LSTM Predicted",
                line=dict(color="#ea4335", width=2, dash="dash"),
            )
        )
        fig_eval.update_layout(
            template="plotly_dark",
            height=400,
            xaxis_title="Test Sample Index",
            yaxis_title="Price ($)",
        )
        st.plotly_chart(fig_eval, use_container_width=True)

        st.info(
            "💡 The LSTM tracks historical patterns well — but notice it **cannot react** "
            "to sudden events. That's exactly what the Gemini AI layer adds."
        )
    else:
        st.info("Run an analysis first to see model performance metrics.")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — METHODOLOGY
# ══════════════════════════════════════════════════════════════════════════════
with tab_method:
    st.subheader("📖 Research Methodology")

    st.markdown(
        """
### Problem Statement

Stock market prediction models based on **LSTM (Long Short-Term Memory)** neural
networks rely exclusively on **historical price data**. While excellent at capturing
patterns in time-series data, they share a critical blind spot:

> **They cannot see the real world.**

When sudden events occur — wars, elections, policy changes, pandemics, tariffs —
the LSTM keeps forecasting from stale patterns and produces **dangerously inaccurate**
results precisely when accuracy matters most.

---

### Proposed Solution: Hybrid AI Architecture

| Component | Role | Strength |
|---|---|---|
| **LSTM Neural Network** | Historical pattern analysis | Captures trends, seasonality, momentum |
| **Google Gemini AI** | Real-time intelligence | Understands news, events, sentiment, geopolitics |
| **Hybrid Engine** | Dynamic weighted combination | Best of both — patterns **plus** awareness |

---

### System Architecture

```
      ┌────────────────────────────────────────────────────────────┐
      │                 MarketInsight Pipeline                      │
      ├────────────────────────────────────────────────────────────┤
      │                                                            │
      │  Yahoo Finance ──▶ Historical Prices ──▶ ┌──────────────┐ │
      │   (yfinance)       (2 yrs daily)         │ LSTM Network │ │
      │                                          │ 2×LSTM+Dense │ │
      │                                          └──────┬───────┘ │
      │                                                 │         │
      │  Yahoo Finance ──▶ News · Analyst Recs          │         │
      │  + Gemini's own ─▶ Geopolitics · Macro ──▶┌─────┴──────┐ │
      │    knowledge        Events · Sentiment    │ Hybrid     │ │
      │                                           │ Engine     │ │
      │  Google Gemini ──▶ Real-Time Analysis ───▶│ (dynamic   │ │
      │   (ADK / API)      Adjusted Prediction    │  weighting)│ │
      │                                           └─────┬──────┘ │
      │                                                 │         │
      │                                          ┌──────▼───────┐ │
      │                                          │ Final Pred + │ │
      │                                          │ Recommendation│ │
      │                                          └──────────────┘ │
      └────────────────────────────────────────────────────────────┘
```

---

### Dynamic Weighting — The Core Innovation

The Hybrid Engine uses a **confidence-aware weighting** scheme:

$$w_{AI} = 0.30 + 0.40 \\times \\frac{\\text{confidence}}{100} + \\begin{cases} 0.10 & \\text{if } |\\text{sentiment}| > 0.5 \\\\ 0 & \\text{otherwise} \\end{cases}$$

$$w_{LSTM} = 1 - w_{AI}$$

$$P_{hybrid}(t) = w_{LSTM} \\cdot P_{LSTM}(t) + w_{AI} \\cdot P_{AI}(t)$$

This means:
- **Calm markets** → LSTM weight ~70 %, AI ~30 % (patterns dominate)
- **Breaking events** → AI weight can reach 80 % (real-world intelligence dominates)

---

### LSTM Architecture

| Layer | Units | Details |
|---|---|---|
| LSTM 1 | 64 | `return_sequences=True`, input shape (60, 1) |
| Dropout | 20 % | Regularisation |
| LSTM 2 | 64 | `return_sequences=False` |
| Dropout | 20 % | Regularisation |
| Dense | 32 | ReLU activation |
| Dense | 1 | Linear output (price) |

- **Lookback window:** 60 trading days
- **Optimiser:** Adam · **Loss:** MSE
- **Early stopping:** patience 5, restore best weights

---

### Technology Stack

| Layer | Technology |
|---|---|
| AI Agent | Google Gemini 2.0 Flash |
| LSTM Model | PyTorch |
| Data Source | Yahoo Finance (`yfinance`) |
| UI | Streamlit |
| Charts | Plotly |
| Language | Python 3.10+ |

---

### Datasets & References

- **Yahoo Finance (Primary)** — real-time prices, news, recommendations via `yfinance`
- **FNSPID** — Financial News & Stock Price Integration Dataset
- **Kaggle Stock Market Dataset** — historical daily prices for extended training
- **Kaggle Financial News (6000+ stocks)** — headlines for sentiment analysis
"""
    )
