"""
Phase 3 — Hybrid AI Stock Prediction + Comparison
===================================================
Combines LSTM + Gemini AI with dynamic weighting, then back-tests all three
approaches against actual prices to determine which is best.
Run:  streamlit run phase3_hybrid.py
"""

import os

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
    page_title="Phase 3 — Hybrid Comparison",
    page_icon="⚡",
    layout="wide",
)

st.markdown(
    """
<style>
.main-header{font-size:2.2em;font-weight:800;text-align:center;
  background:linear-gradient(90deg,#ea4335,#34a853,#1a73e8);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;}
.sub-header{text-align:center;color:#888;margin-bottom:1em;}
.insight-box{background:#1a1a2e;border-left:4px solid #1a73e8;
  padding:15px;border-radius:0 8px 8px 0;margin:10px 0;}
.winner-box{background:#0d2818;border:2px solid #34a853;
  padding:20px;border-radius:12px;text-align:center;margin:20px 0;}
.buy{color:#34a853;font-weight:bold;font-size:1.2em;}
.sell{color:#ea4335;font-weight:bold;font-size:1.2em;}
.hold{color:#fbbc04;font-weight:bold;font-size:1.2em;}
</style>""",
    unsafe_allow_html=True,
)

# ── Session state ─────────────────────────────────────────────────────────────
for key, default in [("p3_done", False), ("p3_results", None)]:
    if key not in st.session_state:
        st.session_state[key] = default

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚡ Phase 3: Hybrid + Comparison")
    st.markdown("_LSTM + AI + Dynamic Weighting_")
    st.markdown("---")

    ticker = st.text_input("Stock Ticker", value="AAPL").upper().strip()
    period = st.selectbox("Historical Period", ["1y", "2y", "3y", "5y"], index=1)
    forecast_days = st.slider("Forecast Days", 3, 30, 7)
    run_backtest = st.checkbox("Run Backtesting Comparison", value=True,
                                help="Hold out last N days and compare all 3 approaches against actual prices")

    run_btn = st.button("🔍 Run Full Analysis", type="primary", use_container_width=True)

    st.markdown("---")
    st.markdown(
        """### What This Phase Does
1. **LSTM** predicts from historical patterns
2. **Gemini AI** predicts from real-time intelligence
3. **Hybrid Engine** combines both with dynamic weighting
4. **Backtesting** compares all three against actual prices

### Core Innovation
> Dynamic weighting shifts authority — LSTM leads in calm markets,
> AI takes over during breaking events."""
    )

# ── Agent ─────────────────────────────────────────────────────────────────────
api_key = os.getenv("GOOGLE_API_KEY", "")
agent = MarketIntelligenceAgent(api_key) if api_key else None

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<p class="main-header">Phase 3 — Hybrid Comparison ⚡</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">LSTM vs Gemini AI vs Hybrid — Which Approach Wins?</p>',
    unsafe_allow_html=True,
)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_compare, tab_backtest, tab_ai, tab_method = st.tabs(
    ["📊 Comparison Dashboard", "🔬 Backtesting", "🤖 AI Report", "📖 Methodology"]
)


# ── Helper: compute accuracy metrics ─────────────────────────────────────────
def _calc_metrics(actual, predicted):
    a = np.array(actual, dtype=float)
    p = np.array(predicted, dtype=float)
    n = min(len(a), len(p))
    a, p = a[:n], p[:n]
    return {
        "rmse": round(float(np.sqrt(np.mean((a - p) ** 2))), 4),
        "mae": round(float(np.mean(np.abs(a - p))), 4),
        "mape": round(float(np.mean(np.abs((a - p) / a)) * 100), 2),
    }


# ══════════════════════════════════════════════════════════════════════════════
# PIPELINE
# ══════════════════════════════════════════════════════════════════════════════
if run_btn:
    if not api_key:
        st.error("⚠️ GOOGLE_API_KEY not found — add it to the `.env` file.")
        st.stop()

    with st.status("Running Full 3-Phase Analysis …", expanded=True) as status:
        try:
            # 1️⃣ Fetch data
            status.write("📊 Fetching stock data from Yahoo Finance …")
            df = get_stock_data(ticker, period)
            price_info = get_current_price(ticker)
            current_price = price_info["current_price"]
            close = df["Close"].values

            # 2️⃣ Train LSTM on full data
            status.write("🧠 Training LSTM on full dataset …")
            lstm = LSTMPredictor(lookback=60, epochs=50, batch_size=32)
            train_hist = lstm.train(close)

            # 3️⃣ LSTM predictions + evaluation
            status.write("🔮 Generating LSTM predictions …")
            lstm_preds = lstm.predict_future(close, days=forecast_days)
            lstm_eval = lstm.evaluate(close)

            # 4️⃣ AI standalone prediction (Phase 2 style)
            status.write("🤖 Gemini AI standalone prediction …")
            ai_standalone = agent.predict_stock_standalone(ticker, current_price, forecast_days)

            # 5️⃣ AI analysis with LSTM context (for hybrid)
            status.write("🤖 Gemini AI analysis with LSTM context …")
            ai_analysis = agent.analyze_stock(ticker, lstm_preds, current_price)

            # 6️⃣ Hybrid combination
            status.write("⚡ Computing hybrid predictions …")
            hybrid = HybridPredictionEngine.combine(lstm_preds, ai_analysis, current_price)

            # 7️⃣ Backtesting (optional)
            bt_results = None
            if run_backtest and len(close) > forecast_days + 120:
                status.write("🔬 Running backtest — training LSTM on truncated data …")
                bt_close = close[:-forecast_days]
                actual_holdout = close[-forecast_days:]
                bt_price = float(bt_close[-1])

                # LSTM backtest
                lstm_bt = LSTMPredictor(lookback=60, epochs=50, batch_size=32)
                lstm_bt.train(bt_close)
                lstm_bt_preds = lstm_bt.predict_future(bt_close, days=forecast_days)

                # AI standalone backtest
                status.write("🔬 Running backtest — AI standalone prediction …")
                ai_bt = agent.predict_stock_standalone(ticker, bt_price, forecast_days)
                ai_bt_prices = [float(p) for p in ai_bt.get("predicted_prices", [bt_price] * forecast_days)]

                # Hybrid backtest
                ai_bt_compat = {
                    "adjusted_prices": ai_bt_prices,
                    "confidence": ai_bt.get("confidence", 50),
                    "sentiment_score": ai_bt.get("sentiment_score", 0),
                    "sentiment_label": ai_bt.get("sentiment_label", "neutral"),
                    "recommendation": ai_bt.get("recommendation", "HOLD"),
                    "reasoning": ai_bt.get("reasoning", ""),
                    "risk_factors": ai_bt.get("risk_factors", []),
                    "events_detected": ai_bt.get("events_detected", []),
                    "event_impact": ai_bt.get("event_impact", ""),
                    "lstm_blind_spots": "",
                    "thesis_insight": "",
                }
                hybrid_bt = HybridPredictionEngine.combine(lstm_bt_preds, ai_bt_compat, bt_price)

                bt_results = {
                    "actual": actual_holdout.tolist(),
                    "lstm_preds": lstm_bt_preds.tolist(),
                    "ai_preds": ai_bt_prices,
                    "hybrid_preds": hybrid_bt["hybrid_prices"],
                    "lstm_metrics": _calc_metrics(actual_holdout, lstm_bt_preds),
                    "ai_metrics": _calc_metrics(actual_holdout, ai_bt_prices),
                    "hybrid_metrics": _calc_metrics(actual_holdout, hybrid_bt["hybrid_prices"]),
                    "bt_price": bt_price,
                    "hybrid_weights": {
                        "lstm": hybrid_bt["lstm_weight"],
                        "ai": hybrid_bt["ai_weight"],
                    },
                }
            elif run_backtest:
                status.write("⚠️ Not enough data for backtesting — skipping.")

            # Store everything
            st.session_state.p3_results = {
                "df": df,
                "price_info": price_info,
                "current_price": current_price,
                "lstm_predictions": lstm_preds.tolist(),
                "ai_standalone": ai_standalone,
                "ai_analysis": ai_analysis,
                "hybrid": hybrid,
                "lstm_eval": lstm_eval,
                "train_history": train_hist,
                "backtest": bt_results,
                "ticker": ticker,
                "forecast_days": forecast_days,
            }
            st.session_state.p3_done = True
            status.update(label="✅ Full analysis complete!", state="complete")
        except Exception as exc:
            status.update(label="❌ Failed", state="error")
            st.error(f"Error: {exc}")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — COMPARISON DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
with tab_compare:
    if st.session_state.p3_done and st.session_state.p3_results:
        r = st.session_state.p3_results
        cp = r["current_price"]
        hybrid = r["hybrid"]
        ai_standalone = r["ai_standalone"]
        lstm_preds = r["lstm_predictions"]
        ai_prices = [float(p) for p in ai_standalone.get("predicted_prices", [cp] * r["forecast_days"])]

        # ── Metric cards ──────────────────────────────────────────────
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Current Price", f"${cp:.2f}", r["price_info"].get("name", r["ticker"]))

        lstm_final = lstm_preds[-1]
        lstm_chg = ((lstm_final - cp) / cp) * 100
        c2.metric("LSTM Forecast", f"${lstm_final:.2f}", f"{lstm_chg:+.2f}%")

        ai_final = ai_prices[-1]
        ai_chg = ((ai_final - cp) / cp) * 100
        c3.metric("AI Forecast", f"${ai_final:.2f}", f"{ai_chg:+.2f}%")

        hybrid_final = hybrid["hybrid_final"]
        hybrid_chg = hybrid["hybrid_change"]
        c4.metric("⚡ Hybrid Forecast", f"${hybrid_final:.2f}", f"{hybrid_chg:+.2f}%")

        st.markdown("---")

        # ── Weights ───────────────────────────────────────────────────
        wc1, wc2, wc3 = st.columns(3)
        wc1.metric("LSTM Weight", f"{hybrid['lstm_weight']:.0%}")
        wc2.metric("AI Weight", f"{hybrid['ai_weight']:.0%}")
        rec = hybrid["recommendation"]
        wc3.metric("Recommendation", rec, f"Confidence: {hybrid['confidence']}%")

        st.markdown("---")

        # ── Chart: All 3 forecasts ────────────────────────────────────
        st.subheader("📈 Three-Way Forecast Comparison")
        df_hist = r["df"]
        last_date = df_hist.index[-1]
        future_dates = pd.date_range(
            start=last_date + timedelta(days=1), periods=r["forecast_days"], freq="B"
        )

        fig = go.Figure()
        recent = df_hist.tail(90)

        # Historical
        fig.add_trace(
            go.Scatter(
                x=recent.index, y=recent["Close"],
                name="Historical", line=dict(color="#ffffff", width=2),
            )
        )
        # Connectors
        last_close = recent["Close"].iloc[-1]
        for price, color in [(lstm_preds[0], "#ea4335"), (ai_prices[0], "#34a853"),
                              (hybrid["hybrid_prices"][0], "#1a73e8")]:
            fig.add_trace(
                go.Scatter(
                    x=[recent.index[-1], future_dates[0]], y=[last_close, price],
                    showlegend=False, line=dict(color=color, width=1, dash="dot"),
                )
            )
        # LSTM
        fig.add_trace(
            go.Scatter(
                x=future_dates, y=lstm_preds, name="LSTM (Phase 1)",
                mode="lines+markers", line=dict(color="#ea4335", width=2, dash="dash"),
            )
        )
        # AI
        fig.add_trace(
            go.Scatter(
                x=future_dates, y=ai_prices, name="Gemini AI (Phase 2)",
                mode="lines+markers", line=dict(color="#34a853", width=2, dash="dot"),
            )
        )
        # Hybrid
        fig.add_trace(
            go.Scatter(
                x=future_dates, y=hybrid["hybrid_prices"], name="★ Hybrid (Phase 3)",
                mode="lines+markers", line=dict(color="#1a73e8", width=3),
            )
        )
        fig.add_hline(y=cp, line_dash="dash", line_color="gray",
                       annotation_text=f"Current ${cp:.2f}")

        fig.update_layout(
            template="plotly_dark", height=500,
            xaxis_title="Date", yaxis_title="Price ($)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=0, r=0, t=30, b=0),
        )
        st.plotly_chart(fig, use_container_width=True)

        # ── Day-by-day table ──────────────────────────────────────────
        st.subheader("📊 Day-by-Day Comparison")
        n = min(len(lstm_preds), len(ai_prices), len(hybrid["hybrid_prices"]))
        st.dataframe(
            pd.DataFrame({
                "Day": [f"Day {i+1}" for i in range(n)],
                "Date": [future_dates[i].strftime("%Y-%m-%d") for i in range(n)],
                "LSTM ($)": [f"${lstm_preds[i]:.2f}" for i in range(n)],
                "AI ($)": [f"${ai_prices[i]:.2f}" for i in range(n)],
                "Hybrid ($)": [f"${hybrid['hybrid_prices'][i]:.2f}" for i in range(n)],
            }),
            use_container_width=True, hide_index=True,
        )
    else:
        st.info("👈 Configure settings and click **Run Full Analysis** to begin.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — BACKTESTING
# ══════════════════════════════════════════════════════════════════════════════
with tab_backtest:
    if st.session_state.p3_done and st.session_state.p3_results:
        bt = st.session_state.p3_results.get("backtest")

        if bt:
            st.subheader(f"🔬 Backtesting — Last {len(bt['actual'])} Trading Days")
            st.markdown(
                "The last **N trading days** were held out from training. Each approach "
                "predicted those days, and we compare against **actual prices**."
            )

            actual = bt["actual"]
            n = len(actual)

            # ── Metrics comparison ────────────────────────────────────
            st.markdown("### 📏 Accuracy Metrics Comparison")
            metrics_df = pd.DataFrame({
                "Metric": ["RMSE ($)", "MAE ($)", "MAPE (%)"],
                "LSTM": [bt["lstm_metrics"]["rmse"], bt["lstm_metrics"]["mae"], bt["lstm_metrics"]["mape"]],
                "Gemini AI": [bt["ai_metrics"]["rmse"], bt["ai_metrics"]["mae"], bt["ai_metrics"]["mape"]],
                "Hybrid": [bt["hybrid_metrics"]["rmse"], bt["hybrid_metrics"]["mae"], bt["hybrid_metrics"]["mape"]],
            })
            st.dataframe(metrics_df, use_container_width=True, hide_index=True)

            # ── Winner determination ──────────────────────────────────
            approaches = {
                "LSTM": bt["lstm_metrics"]["mape"],
                "Gemini AI": bt["ai_metrics"]["mape"],
                "Hybrid": bt["hybrid_metrics"]["mape"],
            }
            winner = min(approaches, key=approaches.get)
            winner_mape = approaches[winner]

            st.markdown(
                f"""<div class="winner-box">
<h2>🏆 Winner: {winner}</h2>
<p style="font-size:1.2em;">Lowest MAPE: <b>{winner_mape:.2f}%</b></p>
<p>Based on held-out backtest against actual market prices.</p>
</div>""",
                unsafe_allow_html=True,
            )

            # ── Bar chart: MAPE comparison ────────────────────────────
            st.subheader("📊 MAPE Comparison (Lower is Better)")
            fig_bar = go.Figure()
            colors = {"LSTM": "#ea4335", "Gemini AI": "#34a853", "Hybrid": "#1a73e8"}
            for name, mape_val in approaches.items():
                fig_bar.add_trace(
                    go.Bar(
                        x=[name], y=[mape_val], name=name,
                        marker_color=colors[name],
                        text=[f"{mape_val:.2f}%"], textposition="auto",
                    )
                )
            fig_bar.update_layout(
                template="plotly_dark", height=350,
                yaxis_title="MAPE (%)", showlegend=False,
            )
            st.plotly_chart(fig_bar, use_container_width=True)

            # ── RMSE bar chart ────────────────────────────────────────
            st.subheader("📊 RMSE Comparison (Lower is Better)")
            rmse_vals = {
                "LSTM": bt["lstm_metrics"]["rmse"],
                "Gemini AI": bt["ai_metrics"]["rmse"],
                "Hybrid": bt["hybrid_metrics"]["rmse"],
            }
            fig_rmse = go.Figure()
            for name, rmse_val in rmse_vals.items():
                fig_rmse.add_trace(
                    go.Bar(
                        x=[name], y=[rmse_val], name=name,
                        marker_color=colors[name],
                        text=[f"${rmse_val:.2f}"], textposition="auto",
                    )
                )
            fig_rmse.update_layout(
                template="plotly_dark", height=350,
                yaxis_title="RMSE ($)", showlegend=False,
            )
            st.plotly_chart(fig_rmse, use_container_width=True)

            # ── Backtest price chart ──────────────────────────────────
            st.subheader("📈 Backtest: Predicted vs Actual Prices")
            fig_bt = go.Figure()
            bt_days = list(range(1, n + 1))
            fig_bt.add_trace(
                go.Scatter(
                    x=bt_days, y=actual, name="Actual Price",
                    mode="lines+markers", line=dict(color="#ffffff", width=3),
                )
            )
            fig_bt.add_trace(
                go.Scatter(
                    x=bt_days, y=bt["lstm_preds"][:n], name="LSTM",
                    mode="lines+markers", line=dict(color="#ea4335", width=2, dash="dash"),
                )
            )
            fig_bt.add_trace(
                go.Scatter(
                    x=bt_days, y=bt["ai_preds"][:n], name="Gemini AI",
                    mode="lines+markers", line=dict(color="#34a853", width=2, dash="dot"),
                )
            )
            fig_bt.add_trace(
                go.Scatter(
                    x=bt_days, y=bt["hybrid_preds"][:n], name="Hybrid",
                    mode="lines+markers", line=dict(color="#1a73e8", width=2),
                )
            )
            fig_bt.update_layout(
                template="plotly_dark", height=450,
                xaxis_title="Day", yaxis_title="Price ($)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_bt, use_container_width=True)

            # ── Day-by-day backtest table ─────────────────────────────
            st.subheader("📋 Backtest Day-by-Day Detail")
            bt_table = pd.DataFrame({
                "Day": [f"Day {i+1}" for i in range(n)],
                "Actual ($)": [f"${actual[i]:.2f}" for i in range(n)],
                "LSTM ($)": [f"${bt['lstm_preds'][i]:.2f}" for i in range(n)],
                "AI ($)": [f"${bt['ai_preds'][i]:.2f}" for i in range(n)],
                "Hybrid ($)": [f"${bt['hybrid_preds'][i]:.2f}" for i in range(n)],
                "LSTM Error": [f"${abs(actual[i] - bt['lstm_preds'][i]):.2f}" for i in range(n)],
                "AI Error": [f"${abs(actual[i] - bt['ai_preds'][i]):.2f}" for i in range(n)],
                "Hybrid Error": [f"${abs(actual[i] - bt['hybrid_preds'][i]):.2f}" for i in range(n)],
            })
            st.dataframe(bt_table, use_container_width=True, hide_index=True)

            st.caption(
                "ℹ️ **Note:** The LSTM backtest is a fair hold-out test (trained only on data "
                "before the hold-out period). The AI uses current market intelligence, which "
                "is standard for real-time systems but means its backtest is not strictly "
                "comparable — it reflects how the system would work in live deployment."
            )
        else:
            st.warning(
                "Backtesting was not run. Enable **Run Backtesting Comparison** in the "
                "sidebar, or ensure sufficient historical data is available."
            )
    else:
        st.info("Run the full analysis first to see backtest results.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — AI INTELLIGENCE REPORT
# ══════════════════════════════════════════════════════════════════════════════
with tab_ai:
    if st.session_state.p3_done and st.session_state.p3_results:
        ai = st.session_state.p3_results["ai_analysis"]
        hybrid = st.session_state.p3_results["hybrid"]

        st.subheader("🤖 AI Intelligence Report")

        left, right = st.columns(2)

        with left:
            st.markdown("#### Sentiment & Events")
            st.markdown(
                f"""<div class="insight-box">
<b>Sentiment:</b> {ai.get('sentiment_label', 'N/A').upper()}
(score: {ai.get('sentiment_score', 0):.2f})<br>
<b>Event Impact:</b> {ai.get('event_impact', 'N/A')}<br>
<b>LSTM Blind Spots:</b> {ai.get('lstm_blind_spots', 'N/A')}
</div>""",
                unsafe_allow_html=True,
            )
            if ai.get("events_detected"):
                st.markdown("**Events Detected:**")
                for ev in ai["events_detected"]:
                    st.markdown(f"- {ev}")
            if ai.get("risk_factors"):
                st.markdown("**Risk Factors:**")
                for rf in ai["risk_factors"]:
                    st.markdown(f"- ⚠️ {rf}")

        with right:
            st.markdown("#### Thesis Insight")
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

        # LSTM performance reference
        st.markdown("---")
        st.subheader("📊 LSTM Model Accuracy (Test Split)")
        m = st.session_state.p3_results["lstm_eval"]
        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("RMSE", f"${m['rmse']:.4f}")
        mc2.metric("MAE", f"${m['mae']:.4f}")
        mc3.metric("MAPE", f"{m['mape']:.2f}%")

        th = st.session_state.p3_results["train_history"]
        if th:
            st.subheader("Training & Validation Loss")
            fig_loss = go.Figure()
            fig_loss.add_trace(
                go.Scatter(y=th["loss"], name="Training Loss", line=dict(color="#1a73e8"))
            )
            fig_loss.add_trace(
                go.Scatter(y=th["val_loss"], name="Validation Loss", line=dict(color="#ea4335"))
            )
            fig_loss.update_layout(
                template="plotly_dark", height=350,
                xaxis_title="Epoch", yaxis_title="Loss (MSE)",
            )
            st.plotly_chart(fig_loss, use_container_width=True)
    else:
        st.info("Run the full analysis first to see the AI report.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — METHODOLOGY
# ══════════════════════════════════════════════════════════════════════════════
with tab_method:
    st.subheader("📖 Research Methodology")

    st.markdown(
        """
### Problem Statement

LSTM neural networks for stock prediction rely exclusively on **historical price data**.
They cannot see real-world events — wars, elections, policy changes, tariffs, pandemics.
When these events occur, LSTM produces **dangerously inaccurate** forecasts.

---

### Three-Phase Approach

| Phase | Approach | What It Tests |
|-------|----------|--------------|
| **Phase 1** | LSTM Only | Baseline — can patterns alone predict prices? |
| **Phase 2** | Gemini AI Only | Can real-time intelligence alone predict prices? |
| **Phase 3** | Hybrid (LSTM + AI) | Does combining both outperform either alone? |

---

### Hybrid Architecture

```
  Historical Prices ──▶ LSTM (2-layer, 64 units) ──▶ Pattern Prediction
                                                            │
                                                            ▼
  News + Events ──▶ Gemini AI (2.0 Flash) ──▶ ┌─────────────────────┐
  Analyst Recs ──▶                             │   Hybrid Engine     │
  Market Data ──▶                              │  (dynamic weights)  │
                                               └──────────┬──────────┘
                                                          │
                                                   Final Prediction
```

---

### Dynamic Weighting Formula

$$w_{AI} = 0.30 + 0.40 \\times \\frac{confidence}{100} + \\begin{cases} 0.10 & |sentiment| > 0.5 \\\\ 0 & otherwise \\end{cases}$$

$$w_{LSTM} = 1 - w_{AI}$$

$$P_{hybrid}(t) = w_{LSTM} \\cdot P_{LSTM}(t) + w_{AI} \\cdot P_{AI}(t)$$

| Scenario | AI Weight | LSTM Weight |
|----------|-----------|-------------|
| Calm market, AI unsure | ~42% | ~58% |
| Normal market | ~50% | ~50% |
| Breaking news, AI confident | ~72% | ~28% |
| Major crisis, AI very confident | ~78% | ~22% |

---

### Backtesting Methodology

1. Hold out the last **N trading days** from the dataset
2. Train LSTM on data **before** the hold-out period
3. Run all three approaches to predict the held-out days
4. Compare predictions against **actual market prices**
5. Compute RMSE, MAE, MAPE for each approach
6. Determine the winner by lowest error

---

### LSTM Architecture

| Layer | Units | Details |
|---|---|---|
| LSTM 1 | 64 | return sequences, input (60, 1) |
| Dropout | 20% | Regularisation |
| LSTM 2 | 64 | return last step |
| Dropout | 20% | Regularisation |
| Dense | 32 | ReLU |
| Dense | 1 | Linear output |

- **Lookback:** 60 trading days · **Optimiser:** Adam · **Loss:** MSE
- **Early stopping:** patience 5, restore best weights

---

### Technology Stack

| Component | Technology |
|-----------|-----------|
| Pattern Model | PyTorch LSTM |
| AI Agent | Google Gemini 2.0 Flash |
| Data Source | Yahoo Finance (yfinance) |
| UI Framework | Streamlit |
| Charts | Plotly |
| Language | Python 3.10+ |
"""
    )
