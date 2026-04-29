"""
Phase 2 — Gemini AI-Only Stock Prediction
===========================================
Demonstrates real-time intelligence prediction using Google Gemini —
no historical pattern model involved.
Run:  streamlit run phase2_ai.py
"""

import os
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from datetime import timedelta
from dotenv import load_dotenv

from data_fetcher import get_stock_data, get_current_price
from market_agent import MarketIntelligenceAgent

load_dotenv()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Phase 2 — Gemini AI Prediction",
    page_icon="🤖",
    layout="wide",
)

st.markdown(
    """
<style>
.main-header{font-size:2.2em;font-weight:800;text-align:center;
  background:linear-gradient(90deg,#34a853,#1a73e8);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;}
.sub-header{text-align:center;color:#888;margin-bottom:1em;}
.insight-box{background:#1a1a2e;border-left:4px solid #34a853;
  padding:15px;border-radius:0 8px 8px 0;margin:10px 0;}
.buy{color:#34a853;font-weight:bold;font-size:1.2em;}
.sell{color:#ea4335;font-weight:bold;font-size:1.2em;}
.hold{color:#fbbc04;font-weight:bold;font-size:1.2em;}
</style>""",
    unsafe_allow_html=True,
)

# ── Session state ─────────────────────────────────────────────────────────────
for key, default in [("p2_done", False), ("p2_results", None)]:
    if key not in st.session_state:
        st.session_state[key] = default

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🤖 Phase 2: Gemini AI Only")
    st.markdown("_Real-Time Intelligence Prediction_")
    st.markdown("---")

    ticker = st.text_input("Stock Ticker", value="AAPL").upper().strip()
    forecast_days = st.slider("Forecast Days", 3, 30, 7)

    run_btn = st.button("🔍 Run AI Analysis", type="primary", use_container_width=True)

    st.markdown("---")
    st.markdown(
        """### What This Phase Does
- Uses **Google Gemini 2.0 Flash** to analyse the stock
- Considers **real-time news**, analyst sentiment, global events
- Predicts prices based on **market intelligence only**
- No historical pattern model is used

### Strength
> AI can react to **breaking events** — tariffs, wars, earnings surprises —
> that no historical model can see.

### Limitation
> Without historical patterns, AI may miss **gradual trends** and
> **seasonal price cycles**."""
    )

# ── Agent ─────────────────────────────────────────────────────────────────────
api_key = os.getenv("GOOGLE_API_KEY", "")
agent = MarketIntelligenceAgent(api_key) if api_key else None

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<p class="main-header">Phase 2 — Gemini AI Prediction 🤖</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">Real-Time Intelligence Analysis Only</p>',
    unsafe_allow_html=True,
)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_pred, tab_report = st.tabs(["🔮 AI Forecast", "🤖 Intelligence Report"])

# ══════════════════════════════════════════════════════════════════════════════
# PIPELINE
# ══════════════════════════════════════════════════════════════════════════════
if run_btn:
    if not api_key:
        st.error("⚠️ GOOGLE_API_KEY not found — add it to the `.env` file.")
        st.stop()

    with st.status("Running Gemini AI Pipeline …", expanded=True) as status:
        try:
            status.write("📊 Fetching current market data …")
            price_info = get_current_price(ticker)
            current_price = price_info["current_price"]
            # Historical data for chart context only (AI does NOT use this)
            df = get_stock_data(ticker, "2y")

            status.write("🤖 Running Gemini AI analysis & prediction …")
            ai_result = agent.predict_stock_standalone(ticker, current_price, forecast_days)

            st.session_state.p2_results = {
                "df": df,
                "price_info": price_info,
                "current_price": current_price,
                "ai_result": ai_result,
                "ticker": ticker,
                "forecast_days": forecast_days,
            }
            st.session_state.p2_done = True
            status.update(label="✅ AI analysis complete!", state="complete")
        except Exception as exc:
            status.update(label="❌ Failed", state="error")
            st.error(f"Error: {exc}")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — AI FORECAST
# ══════════════════════════════════════════════════════════════════════════════
with tab_pred:
    if st.session_state.p2_done and st.session_state.p2_results:
        r = st.session_state.p2_results
        cp = r["current_price"]
        ai = r["ai_result"]
        ai_prices = ai.get("predicted_prices", [cp] * r["forecast_days"])

        # ── Metric cards ──────────────────────────────────────────────
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Current Price", f"${cp:.2f}", r["price_info"].get("name", r["ticker"]))

        ai_final = ai_prices[-1] if ai_prices else cp
        ai_chg = ((ai_final - cp) / cp) * 100
        c2.metric("AI Forecast (Final Day)", f"${ai_final:.2f}", f"{ai_chg:+.2f}%")

        sentiment = ai.get("sentiment_label", "neutral").upper()
        score = ai.get("sentiment_score", 0)
        c3.metric("Sentiment", sentiment, f"Score: {score:.2f}")

        rec = ai.get("recommendation", "HOLD")
        c4.metric("Recommendation", rec, f"Confidence: {ai.get('confidence', 50)}%")

        st.markdown("---")

        # ── Chart ─────────────────────────────────────────────────────
        st.subheader("📈 AI Price Forecast")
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
                name="Historical (context only)", line=dict(color="#ffffff", width=2),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[recent.index[-1], future_dates[0]],
                y=[recent["Close"].iloc[-1], ai_prices[0]],
                showlegend=False, line=dict(color="#34a853", width=1, dash="dot"),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=future_dates, y=ai_prices, name="Gemini AI Prediction",
                mode="lines+markers", line=dict(color="#34a853", width=2, dash="dot"),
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

        st.caption("ℹ️ Historical prices are shown for context. The AI does **not** use price history — "
                    "it predicts purely from news, events, analyst sentiment, and market intelligence.")

        # ── Day-by-day table ──────────────────────────────────────────
        st.subheader("📊 Day-by-Day AI Forecast")
        st.dataframe(
            pd.DataFrame({
                "Day": [f"Day {i+1}" for i in range(len(ai_prices))],
                "Date": [d.strftime("%Y-%m-%d") for d in future_dates],
                "AI Price ($)": [f"${p:.2f}" for p in ai_prices],
                "Change from Current": [f"{((p - cp) / cp) * 100:+.2f}%" for p in ai_prices],
            }),
            use_container_width=True, hide_index=True,
        )

        st.warning(
            "⚠️ **Phase 2 Limitation:** AI predictions are based on current intelligence only — "
            "without historical pattern analysis, it may miss gradual trends and seasonal cycles. "
            "**Phase 3** combines both LSTM patterns and AI intelligence for the best result."
        )
    else:
        st.info("👈 Configure settings and click **Run AI Analysis** to begin.")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — AI INTELLIGENCE REPORT
# ══════════════════════════════════════════════════════════════════════════════
with tab_report:
    if st.session_state.p2_done and st.session_state.p2_results:
        ai = st.session_state.p2_results["ai_result"]

        st.subheader("🤖 Full AI Intelligence Report")

        left, right = st.columns(2)

        with left:
            st.markdown("#### Sentiment & Market Conditions")
            st.markdown(
                f"""<div class="insight-box">
<b>Sentiment:</b> {ai.get('sentiment_label', 'N/A').upper()}
(score: {ai.get('sentiment_score', 0):.2f})<br>
<b>Direction:</b> {ai.get('adjustment_direction', 'N/A').upper()}
({ai.get('adjustment_percentage', 0):+.2f}%)<br>
<b>Market Analysis:</b> {ai.get('market_analysis', 'N/A')}
</div>""",
                unsafe_allow_html=True,
            )

            if ai.get("events_detected"):
                st.markdown("#### 🌍 Events Detected")
                for ev in ai["events_detected"]:
                    st.markdown(f"- {ev}")

            if ai.get("risk_factors"):
                st.markdown("#### ⚠️ Risk Factors")
                for rf in ai["risk_factors"]:
                    st.markdown(f"- ⚠️ {rf}")

        with right:
            st.markdown("#### AI Reasoning")
            st.markdown(
                f"""<div class="insight-box">
<b>Event Impact:</b><br>{ai.get('event_impact', 'N/A')}<br><br>
<b>Key Drivers:</b><br>{ai.get('key_drivers', 'N/A')}
</div>""",
                unsafe_allow_html=True,
            )

            st.markdown("#### Detailed Reasoning")
            st.markdown(ai.get("reasoning", "—"))

        st.markdown("---")
        st.markdown("#### Confidence & Recommendation")
        mc1, mc2 = st.columns(2)
        mc1.metric("AI Confidence", f"{ai.get('confidence', 50)}%")
        rec = ai.get("recommendation", "HOLD")
        rec_class = rec.lower() if rec in ("BUY", "SELL", "HOLD") else "hold"
        mc2.markdown(f'<p class="{rec_class}">Recommendation: {rec}</p>', unsafe_allow_html=True)
    else:
        st.info("Run an analysis first to see the AI intelligence report.")
