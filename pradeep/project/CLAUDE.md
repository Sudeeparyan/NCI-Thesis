# MarketInsight — AI Codebase Guide

## What This Project Is

**MarketInsight** is a hybrid AI stock prediction system built as an MSCBD dissertation. It combines two fundamentally different forecasting approaches:

1. **XGBoost** — Learns temporal price patterns from historical OHLCV data
2. **Gemini AI Agent** — Understands real-world context (news, events, sentiment, macroeconomics)

**Core thesis:** Traditional ML models (LSTM, XGBoost) are blind to real-world events. When geopolitical crises, earnings surprises, or policy changes occur, these models keep forecasting from stale patterns. Adding an LLM that autonomously gathers real-time intelligence and dynamically weights its influence against pattern models produces better forecasts — especially when it matters most.

**Run the app:** `streamlit run app.py`

---

## File Map

```
project/
├── app.py                    ← Main Streamlit entry point (LLM-first pipeline)
├── data_fetcher.py           ← All Yahoo Finance API calls (single data source)
├── market_agent.py           ← Gemini AI agent with autonomous tool use
├── lstm_predictor.py         ← XGBoost predictor (renamed from LSTM — see below)
├── technical_indicators.py   ← Pure technical analysis, no ML
├── hybrid_engine.py          ← Dynamic confidence-aware weighting engine
├── phase1_lstm.py            ← Standalone demo: XGBoost only
├── phase2_ai.py              ← Standalone demo: Gemini AI only
├── phase3_hybrid.py          ← Standalone demo: Hybrid + comparison
├── requirements.txt          ← Python dependencies
├── .env                      ← GOOGLE_API_KEY (not committed)
├── DOCUMENTATION.md          ← Full technical reference (~900 lines)
├── submission.md             ← Original project motivation/overview
└── notebooks/
    ├── Phase1_LSTM.ipynb
    ├── Phase2_AI.ipynb
    └── Complete_MarketInsight_E2E.ipynb
```

---

## Architecture: LLM-First Pipeline

`app.py` drives the full pipeline in this order:

```
User Input (ticker, forecast_days)
    │
    ▼
data_fetcher.get_stock_data()        ← 1 year of OHLCV history
data_fetcher.get_current_price()     ← 17 live fundamentals
    │
    ▼
market_agent.LLMFirstAgent.analyze_and_predict()
    │   Gemini autonomously calls tools:
    │     • get_current_price(ticker)
    │     • get_price_history(ticker, period)
    │     • get_stock_news(ticker)
    │     • get_analyst_data(ticker)
    │     • compute_technical_indicators(ticker, period)
    │   Returns structured JSON (14 fields — see below)
    │
    ▼
HybridPredictionEngine.combine()     ← weights XGBoost + AI predictions
    │   ai_weight = 0.30 + (confidence/100)*0.40
    │   if |sentiment| > 0.5: ai_weight = min(ai_weight + 0.10, 0.80)
    │   hybrid[t] = xgb_weight*xgb[t] + ai_weight*ai[t]
    │
    ▼
Streamlit UI — 4 tabs:
    Tab 1: Prediction Dashboard (chart + 4 metric cards + intelligence report)
    Tab 2: AI Chat (multi-turn conversational interface)
    Tab 3: AI Intelligence Report (tool call log + full reasoning)
    Tab 4: Methodology (research explanation)
```

---

## Module Reference

### `app.py` — Entry Point
- Sets up Streamlit page config, sidebar, session state
- Calls `data_fetcher`, `market_agent`, `hybrid_engine`
- No longer imports `lstm_predictor` directly (LLM-first mode)
- Session state keys: `chat_history`, `analysis_results`, `analysis_done`, `current_ticker`

### `data_fetcher.py` — External Data (All Yahoo Finance)
Every other module that needs market data calls this file.

| Function | Returns |
|---|---|
| `get_stock_data(ticker, period)` | DataFrame with OHLCV columns |
| `get_current_price(ticker)` | Dict with 17 metrics (price, P/E, market cap, beta, sector…) |
| `get_stock_news(ticker)` | List of ~10 recent news dicts |
| `get_analyst_recommendations(ticker)` | Buy/hold/sell counts |
| `get_stock_info(ticker)` | Full yfinance company info dict |
| `get_price_history(ticker, period)` | Serializable OHLCV dict (for tool use) |

No caching — always fresh real-time data. Handles yfinance v0.2.36+ nested news format.

### `market_agent.py` — Gemini AI Agent
**Class:** `LLMFirstAgent` (alias: `MarketIntelligenceAgent` for backward compat)

The core intelligence layer. Gemini autonomously decides which tools to call and in what order.

**Key methods:**
- `analyze_and_predict(ticker, forecast_days, current_price)` — Full agentic analysis. Runs tool loop, returns structured JSON.
- `chat(message, history)` — Multi-turn conversation with full market context.
- `_run_tool_loop(contents, system_prompt)` — Implements the agentic loop (Gemini → tool call → result → repeat).
- `_execute_tool(tool_name, tool_input)` — Dispatches tool calls to `data_fetcher` and `technical_indicators`.

**5 tools declared to Gemini:**
1. `get_current_price` — Live price + fundamentals
2. `get_price_history` — OHLCV history
3. `get_stock_news` — Recent headlines
4. `get_analyst_data` — Wall Street analyst recommendations
5. `compute_technical_indicators` — Full technical signal suite

**JSON response structure (14 fields):**
```python
{
  "predicted_prices": [float, ...],   # N-day price forecast
  "confidence": int,                  # 0–100
  "recommendation": str,              # "BUY" | "HOLD" | "SELL"
  "sentiment_score": float,           # -1.0 to 1.0
  "sentiment_label": str,             # "Bearish" | "Neutral" | "Bullish" etc.
  "events_detected": [str, ...],      # Real-world events found
  "event_impact": str,                # How events affect the stock
  "technical_summary": str,
  "fundamental_summary": str,
  "bull_case": str,
  "bear_case": str,
  "reasoning": str,                   # Full synthesis
  "key_drivers": [str, ...],
  "tool_calls_made": [str, ...]       # Audit trail of tools Gemini called
}
```

**Model config:** `gemini-2.0-flash`, temperature 0.1 for analysis, 0.7 for chat.

### `lstm_predictor.py` — XGBoost Pattern Model
**Class:** `XGBoostPredictor` (alias: `LSTMPredictor` for backward compat)

Despite the filename, this uses XGBoost. LSTM was replaced because:
- Python 3.14 (target env) lacks TensorFlow support
- XGBoost matches or beats LSTM on financial tabular data
- 2-second training vs 30-60 seconds for LSTM

**21 engineered features (all dimensionless):**
- Lagged % returns: 1d, 2d, 3d, 5d, 10d, 20d
- Price/MA ratios: MA5, MA20, MA50, and cross-ratios
- RSI (normalized 0–1)
- MACD relative to price
- Bollinger Band position + width
- Rolling volatility: 10d, 20d
- Volume ratio
- Rate of change

**Key methods:**
- `train(data)` — 80/20 split, 400 estimators, max_depth=5, lr=0.05, early stopping at 25 rounds
- `predict_future(data, days)` — Recursive N-day forecast
- `evaluate(data)` — RMSE, MAE, MAPE + feature importance dict

### `technical_indicators.py` — Technical Analysis
No ML, no training — pure calculation. Runs in milliseconds.

**`compute_indicators(close, high, low, volume)`** returns a flat dict with 20+ metrics:
- MA5, MA20, MA50 + trend signal (bullish/bearish/mixed)
- RSI-14 + signal (overbought/oversold/neutral)
- MACD + signal line + histogram + crossover signal
- Bollinger Bands (upper/middle/lower) + position + squeeze flag
- ATR-14 + % of price
- Momentum (5d, 20d)
- Volume trend
- Support/resistance levels (60-day)
- Trend strength (strong_up / weak_up / sideways / weak_down / strong_down)
- **Composite score** (-1.0 to 1.0) — weighted aggregate of all signals

**`compute_indicators_for_ticker(ticker, period)`** — fetches data then calls above.

Called by `market_agent._execute_tool("compute_technical_indicators", ...)`.

### `hybrid_engine.py` — Dynamic Weighting
**Class:** `HybridPredictionEngine` (static `combine()` method)

**Weighting formula:**
```python
ai_weight = 0.30 + (confidence / 100.0) * 0.40   # range: 0.30–0.70
if abs(sentiment_score) > 0.5:
    ai_weight = min(ai_weight + 0.10, 0.80)        # boost for strong signal

xgb_weight = 1.0 - ai_weight
hybrid[t] = xgb_weight * xgb_prices[t] + ai_weight * ai_prices[t]
```

**Example weights:**
| Scenario | AI conf | Sentiment | AI weight | XGB weight |
|---|---|---|---|---|
| Calm market, unsure AI | 50% | neutral | 50% | 50% |
| Calm market, confident AI | 80% | neutral | 62% | 38% |
| Breaking news, confident AI | 80% | strong | 72% | 28% |

Returns dict with 23 keys: `xgb_prices`, `ai_prices`, `hybrid_prices`, final-day values, % changes, weights, recommendation, confidence, sentiment, and AI pass-through fields.

### Phase Demo Scripts
| File | Purpose |
|---|---|
| `phase1_lstm.py` | XGBoost-only demo: trains, forecasts, plots feature importance |
| `phase2_ai.py` | Gemini-only demo: tool calls, sentiment, event detection |
| `phase3_hybrid.py` | Full comparison: runs all 3, back-tests against actual prices |

---

## Import Graph

```
app.py
├── data_fetcher
├── market_agent → data_fetcher, technical_indicators, google.genai
└── hybrid_engine

lstm_predictor (standalone)
└── xgboost, numpy, pandas

technical_indicators (standalone)
└── numpy, pandas

phase1_lstm.py → lstm_predictor, data_fetcher
phase2_ai.py   → market_agent, data_fetcher
phase3_hybrid.py → lstm_predictor, market_agent, hybrid_engine, data_fetcher
```

---

## Environment and Config

**`.env` file (required):**
```
GOOGLE_API_KEY=<your_gemini_api_key>
```

**Dependencies (`requirements.txt`):**
```
streamlit>=1.30.0
google-genai>=1.0.0
yfinance>=0.2.36
pandas>=2.0.0
numpy>=1.24.0
plotly>=5.18.0
python-dotenv>=1.0.0
xgboost>=2.0.0
```

**Model parameters:**
- XGBoost: 400 estimators, max_depth=5, lr=0.05, early stopping=25 rounds
- Gemini: `gemini-2.0-flash`, temp=0.1 (analysis), temp=0.7 (chat)
- Hybrid weights: AI base 0.30, range 0.30–0.80; XGBoost never below 20%

---

## Key Design Decisions

**Why XGBoost instead of LSTM?**
Python 3.14 on the target machine doesn't support TensorFlow. PyTorch 2.10 works but XGBoost proved competitive on financial tabular data with 15× faster training. The class is still named `LSTMPredictor` for backward compatibility.

**Why Streamlit instead of React + FastAPI?**
Original architecture used React frontend + FastAPI backend. Requirement changed to "pure Python, no JavaScript" — Streamlit delivers the full web UI in Python.

**Why Yahoo Finance instead of a static dataset?**
The dissertation argues that real-time intelligence is the core value proposition. A static CSV can't demonstrate live event detection. `yfinance` provides all required data with no API key.

**Why LLM-first (not LSTM-first with AI as a correction layer)?**
The research compares three architectures to show that letting the LLM be the primary predictor (with tools for data access) outperforms bolting AI onto a pattern model. Each model stays "pure" — XGBoost does patterns, Gemini does intelligence — and the hybrid engine is where the weighting innovation lives.

---

## Known Limitations

1. Recursive multi-day prediction error compounds — each step's error feeds into the next
2. XGBoost trains only on close price (not full OHLCV features)
3. No model persistence — retrains from scratch on every analysis
4. No formal backtesting on historical events
5. Yahoo Finance has unofficial rate limits; heavy usage may get throttled
6. `lstm_predictor.py` filename is misleading — it contains XGBoost, not LSTM
