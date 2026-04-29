"""
Phase 1 — LSTM-Only Stock Prediction
=====================================
Demonstrates purely pattern-based prediction using historical price data.
Run:  streamlit run phase1_lstm.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import timedelta

from data_fetcher import get_stock_data, get_current_price
from lstm_predictor import LSTMPredictor

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Phase 1 — LSTM Prediction",
    page_icon="🧠",
    layout="wide",
)

st.markdown(
    """
<style>
.main-header{font-size:2.2em;font-weight:800;text-align:center;
  background:linear-gradient(90deg,#ea4335,#fbbc04);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;}
.sub-header{text-align:center;color:#888;margin-bottom:1em;}
.insight-box{background:#1a1a2e;border-left:4px solid #ea4335;
  padding:15px;border-radius:0 8px 8px 0;margin:10px 0;}
</style>""",
    unsafe_allow_html=True,
)

# ── Session state ─────────────────────────────────────────────────────────────
for key, default in [("p1_done", False), ("p1_results", None)]:
    if key not in st.session_state:
        st.session_state[key] = default

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧠 Phase 1: LSTM Only")
    st.markdown("_Historical Pattern-Based Prediction_")
    st.markdown("---")

    ticker = st.text_input("Stock Ticker", value="AAPL").upper().strip()
    period = st.selectbox("Historical Period", ["1y", "2y", "3y", "5y"], index=1)
    forecast_days = st.slider("Forecast Days", 3, 30, 7)

    run_btn = st.button("🔍 Run LSTM Analysis", type="primary", use_container_width=True)

    st.markdown("---")
    st.markdown(
        """### What This Phase Does
- Trains a **2-layer LSTM** on historical close prices
- Uses a **60-day lookback window**
- Predicts future prices via **recursive multi-step forecasting**
- Evaluates on a held-out 20 % test split

### Limitation
> LSTM **only sees past prices** — it cannot react to breaking news,
> geopolitics, or sudden market-moving events."""
    )

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<p class="main-header">Phase 1 — LSTM Prediction 🧠</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">Historical Pattern Analysis Only</p>',
    unsafe_allow_html=True,
)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_pred, tab_perf = st.tabs(["🔮 LSTM Forecast", "📊 Model Performance"])

# ══════════════════════════════════════════════════════════════════════════════
# PIPELINE
# ══════════════════════════════════════════════════════════════════════════════
if run_btn:
    with st.status("Running LSTM Pipeline …", expanded=True) as status:
        try:
            status.write("📊 Fetching stock data from Yahoo Finance …")
            df = get_stock_data(ticker, period)
            price_info = get_current_price(ticker)
            current_price = price_info["current_price"]
            close = df["Close"].values

            status.write("🧠 Training LSTM neural network (this may take a moment) …")
            lstm = LSTMPredictor(lookback=60, epochs=50, batch_size=32)
            hist = lstm.train(close)

            status.write("🔮 Generating predictions …")
            preds = lstm.predict_future(close, days=forecast_days)
            metrics = lstm.evaluate(close)

            st.session_state.p1_results = {
                "df": df,
                "price_info": price_info,
                "current_price": current_price,
                "predictions": preds.tolist(),
                "metrics": metrics,
                "train_history": hist,
                "ticker": ticker,
                "forecast_days": forecast_days,
            }
            st.session_state.p1_done = True
            status.update(label="✅ LSTM analysis complete!", state="complete")
        except Exception as exc:
            status.update(label="❌ Failed", state="error")
            st.error(f"Error: {exc}")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — LSTM FORECAST
# ══════════════════════════════════════════════════════════════════════════════
with tab_pred:
    if st.session_state.p1_done and st.session_state.p1_results:
        r = st.session_state.p1_results
        cp = r["current_price"]
        preds = r["predictions"]

        # ── Metric cards ──────────────────────────────────────────────
        c1, c2, c3 = st.columns(3)
        c1.metric("Current Price", f"${cp:.2f}", r["price_info"].get("name", r["ticker"]))
        final = preds[-1]
        chg = ((final - cp) / cp) * 100
        c2.metric("LSTM Forecast (Final Day)", f"${final:.2f}", f"{chg:+.2f}%")
        c3.metric("Forecast Direction", "📈 UP" if chg > 0 else "📉 DOWN", f"{r['forecast_days']} days")

        st.markdown("---")

        # ── Chart ─────────────────────────────────────────────────────
        st.subheader("📈 LSTM Price Forecast")
        df_hist = r["df"]
        last_date = df_hist.index[-1]
        future_dates = pd.date_range(
            start=last_date + timedelta(days=1), periods=r["forecast_days"], freq="B"
        )

        fig = go.Figure()
        recent = df_hist.tail(90)
        fig.add_trace(
            go.Scatter(
                x=recent.index, y=recent["Close"],
                name="Historical", line=dict(color="#ffffff", width=2),
            )
        )
        # Connector
        fig.add_trace(
            go.Scatter(
                x=[recent.index[-1], future_dates[0]],
                y=[recent["Close"].iloc[-1], preds[0]],
                showlegend=False, line=dict(color="#ea4335", width=1, dash="dot"),
            )
        )
        # LSTM forecast
        fig.add_trace(
            go.Scatter(
                x=future_dates, y=preds, name="LSTM Prediction",
                mode="lines+markers", line=dict(color="#ea4335", width=2, dash="dash"),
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
        st.subheader("📊 Day-by-Day LSTM Forecast")
        st.dataframe(
            pd.DataFrame({
                "Day": [f"Day {i+1}" for i in range(len(preds))],
                "Date": [d.strftime("%Y-%m-%d") for d in future_dates],
                "LSTM Price ($)": [f"${p:.2f}" for p in preds],
                "Change from Current": [f"{((p - cp) / cp) * 100:+.2f}%" for p in preds],
            }),
            use_container_width=True, hide_index=True,
        )

        st.warning(
            "⚠️ **Phase 1 Limitation:** This prediction is based *only* on historical "
            "price patterns. It cannot account for breaking news, geopolitical events, or "
            "sudden market shifts. **Phase 2** adds real-time AI intelligence, and "
            "**Phase 3** combines both approaches."
        )
    else:
        st.info("👈 Configure settings and click **Run LSTM Analysis** to begin.")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════════
with tab_perf:
    if st.session_state.p1_done and st.session_state.p1_results:
        r = st.session_state.p1_results
        m = r["metrics"]

        st.subheader(f"📊 LSTM Performance — {r['ticker']}")

        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("RMSE", f"${m['rmse']:.4f}")
        mc2.metric("MAE", f"${m['mae']:.4f}")
        mc3.metric("MAPE", f"{m['mape']:.2f}%")

        # Training loss curves
        th = r["train_history"]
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

        # Actual vs Predicted
        st.subheader("Test-Set: Actual vs LSTM Predicted")
        fig_eval = go.Figure()
        fig_eval.add_trace(
            go.Scatter(y=m["actual"], name="Actual Price", line=dict(color="#ffffff", width=2))
        )
        fig_eval.add_trace(
            go.Scatter(
                y=m["predicted"], name="LSTM Predicted",
                line=dict(color="#ea4335", width=2, dash="dash"),
            )
        )
        fig_eval.update_layout(
            template="plotly_dark", height=400,
            xaxis_title="Test Sample Index", yaxis_title="Price ($)",
        )
        st.plotly_chart(fig_eval, use_container_width=True)

        st.info(
            "💡 LSTM captures historical trends well but **cannot react to external events**. "
            "This is the core limitation that Phase 2 (AI) and Phase 3 (Hybrid) address."
        )
    else:
        st.info("Run an analysis first to see performance metrics.")
