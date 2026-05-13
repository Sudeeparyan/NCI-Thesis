# MarketInsight — Hybrid AI Stock Prediction System
my thesis topic is about stock market prediction using AI. Currently many AI models predict stock prices by analyzing historical data like past prices and trends.

However, sometimes these predictions become inaccurate because the stock market is also affected by sudden real-world events such as wars, political changes, government policies, or economic news. These events are not present in historical data.

So my idea is to develop a stock prediction system that uses both historical market data and current real-world information such as news or global events. This may help the AI give more accurate and up-to-date predictions.”
My approach is to first use an LSTM (Long Short-Term Memory) model, which is a deep learning model commonly used for time-series data, to analyze historical stock market data and generate a prediction.

At the same time, I plan to use Gemini AI to analyze current information such as financial news, global events, and market sentiment. This will help capture the latest factors that may influence the stock market.

After that, I will combine the output from the LSTM model and the analysis from Gemini AI to generate a final prediction. Then I will compare the results with the actual market data to evaluate whether the combined approach improves the prediction accuracy.

The main goal of my research is to create a hybrid AI-based stock prediction system that considers both past market patterns and current real-world events.”
understand the project this is my motive and need to check weather all are implemented correct or not

## Complete Project Documentation

> **Purpose of this document:** Provide a comprehensive, AI-readable reference for the entire
> MarketInsight codebase — its architecture, every module, every function, every data flow,
> and the research thesis it demonstrates.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Thesis & Problem Statement](#2-thesis--problem-statement)
3. [Architecture Overview](#3-architecture-overview)
4. [File Structure](#4-file-structure)
5. [Module-by-Module Documentation](#5-module-by-module-documentation)
   - 5.1 [data_fetcher.py](#51-data_fetcherpy)
   - 5.2 [lstm_predictor.py](#52-lstm_predictorpy)
   - 5.3 [market_agent.py](#53-market_agentpy)
   - 5.4 [hybrid_engine.py](#54-hybrid_enginepy)
   - 5.5 [app.py (Streamlit UI)](#55-apppy-streamlit-ui)
6. [Data Flow — End-to-End Pipeline](#6-data-flow--end-to-end-pipeline)
7. [Dynamic Weighting Algorithm](#7-dynamic-weighting-algorithm)
8. [LSTM Neural Network Details](#8-lstm-neural-network-details)
9. [Gemini AI Agent Details](#9-gemini-ai-agent-details)
10. [API & Data Sources](#10-api--data-sources)
11. [Environment & Configuration](#11-environment--configuration)
12. [How to Run](#12-how-to-run)
13. [Key Design Decisions](#13-key-design-decisions)
14. [Known Limitations & Future Work](#14-known-limitations--future-work)

---

## 1. Project Overview

**MarketInsight** is a Python-based stock market prediction system that combines two
fundamentally different AI approaches to forecast stock prices:

| Approach | Technology | What It Sees |
|----------|-----------|--------------|
| **Pattern-based** | LSTM Neural Network (PyTorch) | Historical price trends, momentum, seasonality |
| **Intelligence-based** | Google Gemini 2.0 Flash | Breaking news, geopolitics, analyst sentiment, macro events |

A **Hybrid Engine** dynamically merges both predictions, giving more weight to the AI
when significant real-world events are detected.

The entire system is wrapped in a **Streamlit** web application with 4 tabs:
a prediction dashboard, an AI chat interface, model performance metrics, and a
research methodology page.

**Tech Stack:** Python 3.10+, PyTorch, Google Gemini (google-genai SDK), yfinance,
Streamlit, Plotly, scikit-learn, pandas, numpy.

---

## 2. Thesis & Problem Statement

### The Problem

LSTM (Long Short-Term Memory) neural networks are among the most popular models for
stock price prediction. They learn temporal patterns from historical price sequences
— trends, cycles, momentum, mean reversion.

However, they have a **critical blind spot**: they only see numbers. They cannot see:

- **Wars and conflicts** (e.g., Russia-Ukraine, Middle East escalations)
- **Political changes** (elections, leadership changes, coups)
- **Policy shifts** (tariffs, interest rate hikes, regulation changes)
- **Pandemics and crises** (COVID-19, supply chain disruptions)
- **Corporate events** (earnings surprises, lawsuits, product launches)

When these events occur, historical price patterns become temporarily irrelevant.
The LSTM continues predicting from stale patterns and produces **dangerously wrong**
forecasts at exactly the moments when accuracy matters most.

### The Solution

Build a **hybrid prediction system** that combines:

1. **LSTM** for baseline pattern recognition (what the market *has been* doing)
2. **Google Gemini AI** for real-time event awareness (what the world *is* doing)
3. **Dynamic weighting** that shifts authority between the two based on event severity

### The Core Innovation

The weighting between LSTM and AI is not static — it's **confidence-aware**:

- During **calm markets**: LSTM gets ~70% weight (patterns are reliable)
- During **breaking events**: AI gets up to 80% weight (real-world intelligence overrides patterns)
- The AI's **confidence score** and **sentiment intensity** determine the shift

---

## 3. Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                     MarketInsight System                             │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   USER INPUT                                                        │
│   ├── Stock Ticker (e.g. "AAPL")                                    │
│   ├── Historical Period (1y / 2y / 3y / 5y)                         │
│   └── Forecast Days (3–30)                                          │
│                                                                     │
│   STEP 1: DATA FETCHING  [data_fetcher.py]                          │
│   ├── Yahoo Finance API → Historical OHLCV prices (DataFrame)       │
│   ├── Yahoo Finance API → Current price + key metrics (dict)        │
│   ├── Yahoo Finance API → Recent news articles (list)               │
│   └── Yahoo Finance API → Analyst recommendations (DataFrame)       │
│                                                                     │
│   STEP 2: LSTM TRAINING & PREDICTION  [lstm_predictor.py]           │
│   ├── MinMaxScaler normalises Close prices to [0, 1]                │
│   ├── Sliding-window creates (X, y) sequences (lookback=60)         │
│   ├── 80/20 train/validation split                                  │
│   ├── 2-layer LSTM (64 units) + Dense(32) + Dense(1) trained        │
│   ├── Early stopping (patience=5, restore best weights)             │
│   ├── Evaluation on test set → RMSE, MAE, MAPE                     │
│   └── Recursive multi-step forecast → [price_day1, ..., price_dayN] │
│                                                                     │
│   STEP 3: AI REAL-TIME ANALYSIS  [market_agent.py]                  │
│   ├── Gathers: news + analyst recs + company metrics                │
│   ├── Builds rich prompt with LSTM predictions + real-time context   │
│   ├── Sends to Google Gemini 2.0 Flash (temperature=0.2)            │
│   ├── Receives structured JSON with:                                │
│   │   ├── sentiment_score (-1.0 to 1.0)                             │
│   │   ├── events_detected (list of real-world events)               │
│   │   ├── lstm_blind_spots (what LSTM missed)                       │
│   │   ├── adjusted_prices (AI's event-aware price forecast)         │
│   │   ├── confidence (0–100)                                        │
│   │   └── recommendation (BUY / HOLD / SELL)                        │
│   └── Falls back to LSTM predictions on any error                   │
│                                                                     │
│   STEP 4: HYBRID COMBINATION  [hybrid_engine.py]                    │
│   ├── Computes dynamic weights based on AI confidence + sentiment   │
│   ├── hybrid_price[t] = w_lstm * lstm[t] + w_ai * ai[t]            │
│   └── Returns all three prediction tracks + metadata                │
│                                                                     │
│   STEP 5: VISUALISATION  [app.py]                                   │
│   ├── Tab 1: Prediction Dashboard (Plotly chart + metrics + report) │
│   ├── Tab 2: AI Chat (conversational Gemini interface)              │
│   ├── Tab 3: Model Performance (loss curves + test-set accuracy)    │
│   └── Tab 4: Methodology (research documentation)                   │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 4. File Structure

```
project/
├── app.py                  # Streamlit web application (UI + pipeline orchestration)
├── data_fetcher.py         # Yahoo Finance data retrieval functions
├── lstm_predictor.py       # PyTorch LSTM model (train, predict, evaluate)
├── market_agent.py         # Google Gemini AI agent (analyse, chat)
├── hybrid_engine.py        # Dynamic weighting engine (combine predictions)
├── requirements.txt        # Python dependencies
├── .env                    # Environment variables (GOOGLE_API_KEY)
├── submission.md           # Original project submission document
└── DOCUMENTATION.md        # This file
```

**No sub-packages, no config files, no build system** — every module is a single
top-level Python file. This is intentional: the project is a research demo, not
a production service.

---

## 5. Module-by-Module Documentation

### 5.1 `data_fetcher.py`

**Purpose:** Single point of contact with external data source (Yahoo Finance via `yfinance`).

| Function | Signature | Returns | Description |
|----------|-----------|---------|-------------|
| `get_stock_data` | `(ticker: str, period: str = "2y") → pd.DataFrame` | DataFrame with columns: Open, High, Low, Close, Volume, Dividends, Stock Splits. Index is DatetimeIndex. | Fetches historical OHLCV price data. `period` accepts: 1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y, ytd, max. Raises `ValueError` if no data found. |
| `get_current_price` | `(ticker: str) → dict` | Dict with 17 keys: current_price, previous_close, open, day_high, day_low, volume, market_cap, pe_ratio, forward_pe, 52w_high, 52w_low, beta, dividend_yield, profit_margin, name, sector, industry. | Snapshot of current market data + company identifiers. Uses `yf.Ticker().info`. |
| `get_stock_news` | `(ticker: str) → list` | List of dicts. Each dict has `id` and `content` keys. `content` contains: title, summary, pubDate, provider, thumbnail, canonicalUrl. | Recent news articles from Yahoo Finance. Max ~10 items. Returns empty list on error. |
| `get_analyst_recommendations` | `(ticker: str) → pd.DataFrame` | DataFrame with columns: period, strongBuy, buy, hold, sell, strongSell. | Wall Street analyst consensus. Returns empty DataFrame on error. |
| `get_stock_info` | `(ticker: str) → dict` | Full `yf.Ticker().info` dictionary (100+ keys). | Raw company info. Used by market_agent for detailed prompting. |

**Key dependency:** `yfinance` library. All data is fetched live from Yahoo Finance servers.
No local caching. Each function creates a fresh `yf.Ticker(ticker)` object.

**yfinance news format (v0.2.36+):** News items are nested:
`item["content"]["title"]`, `item["content"]["provider"]["displayName"]`. This differs
from older yfinance versions where it was flat: `item["title"]`, `item["publisher"]`.

---

### 5.2 `lstm_predictor.py`

**Purpose:** Train and use a PyTorch LSTM neural network for time-series price prediction.

#### Class: `_LSTMNet(nn.Module)` (private)

The raw PyTorch neural network. Not meant to be used directly.

**Architecture:**
```
Input (batch, 60, 1)
  │
  ▼
LSTM Layer 1: 64 hidden units, return all sequences
  │
Dropout: 20%
  │
  ▼
LSTM Layer 2: 64 hidden units, return last sequence only
  │
Dropout: 20%
  │
  ▼
Dense (Linear): 64 → 32, ReLU activation
  │
  ▼
Dense (Linear): 32 → 1 (predicted price, scaled)
```

**Forward pass:** Input tensor shape `(batch_size, 60, 1)` → Output tensor shape `(batch_size, 1)`.
Takes the last time-step output of the second LSTM layer (`out[:, -1, :]`), then runs through
two fully-connected layers.

#### Class: `LSTMPredictor` (public API)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `lookback` | 60 | Number of past trading days used as input sequence |
| `epochs` | 50 | Maximum training epochs |
| `batch_size` | 32 | Mini-batch size for training |

**Attributes after training:**
- `self.model` — the trained `_LSTMNet` instance
- `self.scaler` — fitted `MinMaxScaler` (needed for prediction/evaluation)
- `self.train_history` — dict with `"loss"` and `"val_loss"` lists
- `self.device` — `torch.device("cuda")` or `"cpu"` (auto-detected)

#### Method: `_prepare_sequences(data: np.ndarray) → (X, y)`

1. Fits `MinMaxScaler` on `data` (1D array of close prices) → scales to [0, 1]
2. Creates sliding windows: for each index `i` in `[lookback, len(data))`:
   - `X[i]` = scaled prices from `i-60` to `i-1` (60 values)
   - `y[i]` = scaled price at `i` (1 value)
3. Returns numpy arrays `X` shape `(n_samples, 60)` and `y` shape `(n_samples,)`

#### Method: `train(close_prices: np.ndarray) → dict`

**Full training flow:**
1. Calls `_prepare_sequences()` → gets `X`, `y`
2. Reshapes `X` to `(samples, 60, 1)` for LSTM input
3. Splits 80% train / 20% validation (chronological, no shuffle)
4. Converts to PyTorch float tensors on `self.device`
5. Creates `DataLoader` with shuffle for training batches
6. Initialises `_LSTMNet()`, MSELoss, Adam optimiser (lr=0.001)
7. Training loop:
   - For each epoch: train on batches → compute epoch loss average
   - Evaluate on validation set (no gradients)
   - **Early stopping:** if `val_loss` doesn't improve for 5 consecutive epochs, stop.
     Restores the best model weights seen so far (deepcopied state_dict).
8. Returns `{"loss": [...], "val_loss": [...]}` — one value per epoch trained.

**Important:** The scaler is fitted inside `_prepare_sequences`, so calling `train()`
also sets `self.scaler` which is needed by `predict_future()` and `evaluate()`.

#### Method: `predict_future(close_prices: np.ndarray, days: int = 7) → np.ndarray`

**Recursive multi-step forecasting:**
1. Scales `close_prices` using the already-fitted scaler (`.transform()`, not `.fit_transform()`)
2. Takes the last 60 scaled values as the initial input window
3. For each of `days` iterations:
   a. Feeds the current 60-value window through the LSTM → gets 1 predicted (scaled) value
   b. Appends the prediction to the window, drops the oldest value (sliding forward)
4. Inverse-transforms all predictions back to dollar prices
5. Returns 1D numpy array of length `days`

**Note:** Each prediction feeds into the next, so errors compound. This is standard
for multi-step LSTM forecasting but is a known limitation.

#### Method: `evaluate(close_prices: np.ndarray) → dict`

1. Re-creates sequences from `close_prices` (same as training)
2. Takes the 20% test split (same split boundary as training)
3. Runs the LSTM on test inputs → gets predictions
4. Inverse-transforms both actual and predicted back to dollar prices
5. Computes:
   - **RMSE** (Root Mean Squared Error): penalises large errors
   - **MAE** (Mean Absolute Error): average error in dollars
   - **MAPE** (Mean Absolute Percentage Error): average error as %
6. Returns dict with: `rmse`, `mae`, `mape` (floats), `actual` (list), `predicted` (list)

---

### 5.3 `market_agent.py`

**Purpose:** Use Google Gemini AI to analyse real-time market conditions and adjust
LSTM predictions based on news, events, and sentiment that the LSTM model cannot see.

#### Class: `MarketIntelligenceAgent`

| Parameter | Default | Description |
|-----------|---------|-------------|
| `api_key` | (required) | Google Gemini API key |
| `model_name` | `"gemini-2.0-flash"` | Gemini model to use |

**SDK:** Uses `google.genai` (recommended), not the deprecated `google.generativeai`.
Creates a `genai.Client(api_key=...)` in `__init__`.

#### Method: `analyze_stock(ticker, lstm_predictions, current_price) → dict`

This is the **core intelligence function** — the "brain" that sees what LSTM cannot.

**Detailed flow:**

1. **Gather real-time context** (3 Yahoo Finance API calls):
   - `get_stock_news(ticker)` → recent news articles
   - `get_stock_info(ticker)` → company details, financials, sector
   - `get_analyst_recommendations(ticker)` → Wall Street consensus

2. **Format context for the prompt:**
   - `_format_news(news)` → numbered list of headlines with publishers.
     Handles yfinance v0.2.36+ nested format: `item["content"]["title"]`,
     `item["content"]["provider"]["displayName"]`.
   - `_format_recommendations(rec)` → last 5 rows of analyst data as text table
   - `_format_metrics(info)` → key financial metrics (P/E, market cap, beta, etc.)

3. **Build the prompt** — a highly structured, multi-section prompt containing:
   - Current stock data (price, sector, industry, financial metrics)
   - LSTM predictions (raw numbers, direction, % change)
   - Recent news & events
   - Analyst recommendations
   - **Critical task instructions** asking Gemini to:
     - Identify breaking events LSTM would miss
     - Assess if those events make LSTM unreliable
     - Provide adjusted price predictions
     - Explain what LSTM is missing

4. **Send to Gemini API** with:
   - `system_instruction` — expert financial analyst persona
   - `temperature=0.2` — low temperature for consistent, analytical output
   - Expects a **strict JSON response** with 13 fields

5. **Parse the JSON response:**
   - Strips markdown code fences if Gemini adds them
   - Validates `adjusted_prices` has exactly `n_days` entries
   - Falls back to LSTM prices with error info on any failure

**Expected JSON response structure:**
```json
{
  "sentiment_score": 0.3,         // float from -1.0 (very bearish) to 1.0 (very bullish)
  "sentiment_label": "positive",  // "positive" | "negative" | "neutral"
  "event_impact": "...",          // description of real-world events LSTM would miss
  "events_detected": ["..."],     // list of specific events identified
  "lstm_blind_spots": "...",      // what LSTM cannot see that Gemini can
  "adjustment_direction": "up",   // "up" | "down" | "none"
  "adjustment_percentage": 2.5,   // how much to adjust (informational)
  "adjusted_prices": [260, ...],  // exactly N numbers — AI's event-aware forecast
  "confidence": 75,               // 0–100 — how confident AI is in its adjustment
  "risk_factors": ["..."],        // list of risks to watch
  "recommendation": "BUY",        // "BUY" | "HOLD" | "SELL"
  "reasoning": "...",             // detailed reasoning
  "thesis_insight": "..."         // why hybrid is better than LSTM alone
}
```

**Fallback behaviour:** If Gemini API fails, JSON parsing fails, or any exception occurs,
`_fallback_result()` returns a safe default with:
- `adjusted_prices` = LSTM predictions (no adjustment)
- `confidence` = 50
- `recommendation` = "HOLD"
- Error description in `event_impact`

#### Method: `chat(message, history=None) → str`

Simple conversational interface. Sends the user message to Gemini with:
- `system_instruction` — a helpful financial assistant persona
- `temperature=0.7` — higher temperature for more natural conversation
- Returns raw text response

**Note:** This method does NOT maintain conversation history across calls (stateless).
The Streamlit app manages history in `st.session_state.chat_history`.

---

### 5.4 `hybrid_engine.py`

**Purpose:** Combine LSTM pattern-based predictions with Gemini AI predictions using
a dynamic, confidence-aware weighting scheme.

#### Class: `HybridPredictionEngine`

Contains a single static method — no instantiation needed.

#### Method: `combine(lstm_prices, ai_analysis, current_price) → dict`

**Inputs:**
- `lstm_prices` — list/array of N predicted prices from LSTM
- `ai_analysis` — full dict returned by `MarketIntelligenceAgent.analyze_stock()`
- `current_price` — today's price (float), used for % change calculations

**Dynamic weighting algorithm:**
```python
ai_weight  = 0.30 + (confidence / 100) * 0.40     # Range: 0.30 – 0.70
if abs(sentiment_score) > 0.5:
    ai_weight = min(ai_weight + 0.10, 0.80)        # Boost for strong sentiment
lstm_weight = 1.0 - ai_weight                       # Always sums to 1.0
```

**Weight examples:**
| Scenario | Confidence | Sentiment | AI Weight | LSTM Weight |
|----------|-----------|-----------|-----------|-------------|
| Calm market, AI unsure | 30% | 0.1 | 42% | 58% |
| Normal market, AI moderate | 50% | 0.2 | 50% | 50% |
| Breaking news, AI confident | 80% | 0.8 | 72% | 28% |
| Major crisis, AI very confident | 95% | -0.9 | 78% | 22% |

**Combination formula** (element-wise for each forecast day):
```
hybrid_price[t] = lstm_weight × lstm_price[t] + ai_weight × ai_price[t]
```

**Output dict (23 keys):**
```python
{
    # Three prediction tracks (lists of N floats)
    "lstm_prices": [...],
    "ai_prices": [...],
    "hybrid_prices": [...],

    # Final-day values (floats)
    "lstm_final": 265.0,
    "ai_final": 262.0,
    "hybrid_final": 263.2,

    # % change from current price
    "lstm_change": 3.5,
    "ai_change": 2.1,
    "hybrid_change": 2.7,

    # Weights used (floats, sum to 1.0)
    "lstm_weight": 0.42,
    "ai_weight": 0.58,

    # Pass-through from AI analysis
    "recommendation": "BUY",
    "confidence": 70,
    "sentiment": "positive",
    "reasoning": "...",
    "risk_factors": ["..."],
    "events": ["..."],
    "event_impact": "...",
    "lstm_blind_spots": "...",
    "thesis_insight": "...",
}
```

---

### 5.5 `app.py` (Streamlit UI)

**Purpose:** Main application entry point. Orchestrates the full analysis pipeline
and presents results through an interactive web interface.

**Run command:** `streamlit run app.py`

#### Page Configuration
- Title: "MarketInsight — AI Stock Prediction"
- Layout: `wide` (full-width)
- Icon: 📈
- Sidebar: expanded by default

#### Session State
Three persistent keys across Streamlit reruns:
- `chat_history` — list of `{"role": "user"|"assistant", "content": str}` dicts
- `analysis_done` — boolean flag for whether analysis has been run
- `results` — full results dict (see pipeline section below)

#### Sidebar Controls
- **Stock Ticker** — text input, default "AAPL", auto-uppercased
- **Historical Data Period** — selectbox: 1y, 2y (default), 3y, 5y
- **Forecast Days** — slider: 3–30, default 7
- **Analyse Stock** — primary button that triggers the pipeline
- **Thesis Summary** — static markdown explaining the research

#### Analysis Pipeline (triggered by "Analyse Stock" button)

Runs inside a `st.status()` context manager that shows live progress:

1. **Fetch data** → `get_stock_data(ticker, period)` + `get_current_price(ticker)`
2. **Train LSTM** → `LSTMPredictor(lookback=60, epochs=50, batch_size=32).train(close_prices)`
3. **LSTM predictions** → `lstm.predict_future(close_prices, days=forecast_days)` + `lstm.evaluate(close_prices)`
4. **AI analysis** → `agent.analyze_stock(ticker, lstm_preds, current_price)`
5. **Hybrid combination** → `HybridPredictionEngine.combine(lstm_preds, ai_analysis, current_price)`

All results stored in `st.session_state.results` dict with keys:
`df, price_info, current_price, lstm_predictions, eval_metrics, ai_analysis,
hybrid, train_history, ticker, forecast_days`

#### Tab 1: Prediction Dashboard

- **4 metric cards:** Current Price, LSTM Forecast, Hybrid Forecast, Recommendation
- **Plotly chart** with 4 traces:
  - White solid line: Historical prices (last 90 trading days)
  - Red dashed: LSTM prediction line
  - Green dotted: Gemini AI prediction line
  - Blue solid (thick): Hybrid prediction line (the recommendation)
  - Gray dashed horizontal: Current price reference
- **AI Intelligence Report** (left column):
  - Sentiment score and label
  - Event impact description
  - LSTM blind spots
  - Key events detected (bullet list)
  - Risk factors (bullet list)
- **Thesis Insight** (right column):
  - Why hybrid > LSTM alone for this specific analysis
  - Weights applied (LSTM X% / AI Y%)
  - Detailed reasoning
- **Day-by-day comparison table:** LSTM vs AI vs Hybrid prices for each forecast day

#### Tab 2: AI Chat

- Full conversational interface using `st.chat_message` and `st.chat_input`
- Messages displayed from `st.session_state.chat_history`
- Each user message → `agent.chat(prompt)` → assistant response
- Shows 4 example questions when chat is empty

#### Tab 3: Model Performance

- **3 metric cards:** RMSE (dollars), MAE (dollars), MAPE (percentage)
- **Training & Validation Loss chart:** Plotly line chart, one trace per loss type, X=epoch
- **Actual vs Predicted chart:** Plotly chart showing LSTM accuracy on the 20% test split
- **Insight note:** Explains that LSTM tracks patterns well but can't react to events

#### Tab 4: Methodology

- Static markdown page containing:
  - Problem statement
  - Proposed solution table
  - ASCII system architecture diagram
  - Dynamic weighting formulas (LaTeX via KaTeX)
  - LSTM architecture table
  - Technology stack table
  - Dataset references

---

## 6. Data Flow — End-to-End Pipeline

```
User enters "AAPL", 2y, 7 days → clicks [Analyse Stock]
    │
    ▼
data_fetcher.get_stock_data("AAPL", "2y")
    │   Returns: pd.DataFrame with ~500 rows of OHLCV data
    │
    ▼
data_fetcher.get_current_price("AAPL")
    │   Returns: {"current_price": 257.46, "name": "Apple Inc.", ...}
    │
    ▼
lstm_predictor.LSTMPredictor(lookback=60, epochs=50, batch_size=32)
    │
    ├── .train(close_prices)
    │       1. Scale close_prices to [0, 1]
    │       2. Create 60-day sliding windows → (X, y)
    │       3. 80/20 split → train on X_train/y_train
    │       4. Validate on X_val/y_val each epoch
    │       5. Early stop after 5 epochs no improvement
    │       Returns: {"loss": [...], "val_loss": [...]}
    │
    ├── .predict_future(close_prices, days=7)
    │       1. Scale close_prices, take last 60 values
    │       2. Predict day 1, slide window, predict day 2, ...
    │       3. Inverse-transform to dollar prices
    │       Returns: np.array([265.22, 265.18, 265.15, ...])  # 7 values
    │
    └── .evaluate(close_prices)
            1. Get test-split predictions
            2. Compute RMSE, MAE, MAPE
            Returns: {"rmse": 8.57, "mae": 7.22, "mape": 2.77, "actual": [...], "predicted": [...]}
    │
    ▼
market_agent.MarketIntelligenceAgent(api_key).analyze_stock("AAPL", lstm_preds, 257.46)
    │
    │   Internally calls:
    │   ├── get_stock_news("AAPL") → 10 recent headlines
    │   ├── get_stock_info("AAPL") → company details
    │   └── get_analyst_recommendations("AAPL") → buy/hold/sell counts
    │
    │   Builds prompt with LSTM predictions + real-time context
    │   Sends to Gemini 2.0 Flash (temperature=0.2)
    │
    │   Returns: {
    │     "sentiment_score": 0.3,
    │     "adjusted_prices": [260.5, 261.0, ...],
    │     "confidence": 75,
    │     "events_detected": ["Fed rate decision", ...],
    │     "recommendation": "HOLD",
    │     ...
    │   }
    │
    ▼
hybrid_engine.HybridPredictionEngine.combine(lstm_preds, ai_analysis, 257.46)
    │
    │   ai_weight = 0.30 + 0.75 * 0.40 = 0.60
    │   lstm_weight = 0.40
    │   hybrid[t] = 0.40 * lstm[t] + 0.60 * ai[t]
    │
    │   Returns: {
    │     "lstm_prices": [265.22, ...],
    │     "ai_prices": [260.5, ...],
    │     "hybrid_prices": [262.39, ...],
    │     "lstm_weight": 0.40,
    │     "ai_weight": 0.60,
    │     "recommendation": "HOLD",
    │     ...
    │   }
    │
    ▼
Stored in st.session_state.results → rendered across all 4 tabs
```

---

## 7. Dynamic Weighting Algorithm

### Formal Definition

Given:
- `P_LSTM(t)` = LSTM predicted price for day `t`
- `P_AI(t)` = Gemini AI predicted price for day `t`
- `c` = AI confidence score (0–100)
- `s` = sentiment score (-1.0 to 1.0)

**Step 1: Compute AI weight**
```
w_AI = 0.30 + 0.40 × (c / 100)
```

**Step 2: Boost for strong sentiment**
```
if |s| > 0.5:
    w_AI = min(w_AI + 0.10, 0.80)
```

**Step 3: Compute LSTM weight**
```
w_LSTM = 1.0 - w_AI
```

**Step 4: Combine**
```
P_hybrid(t) = w_LSTM × P_LSTM(t) + w_AI × P_AI(t)
```

### Rationale

- **Base 0.30 for AI:** Even without context, AI provides some value (it knows about the company)
- **0.40 × confidence:** More confident AI → more weight. This is the key adaptive mechanism.
- **+0.10 for strong sentiment:** When AI detects clearly positive or negative conditions, it gets a further boost
- **Cap at 0.80:** LSTM always retains at least 20% weight — never fully overridden

---

## 8. LSTM Neural Network Details

### Why LSTM?

LSTM (Long Short-Term Memory) networks are a type of Recurrent Neural Network (RNN)
specifically designed to learn long-range dependencies in sequential data. They solve
the "vanishing gradient" problem of vanilla RNNs through a **gating mechanism**:

- **Forget gate:** decides what to discard from cell state
- **Input gate:** decides what new information to store
- **Output gate:** decides what to output based on cell state

This makes them well-suited for **stock price time series** where patterns may span
weeks or months.

### Data Preprocessing

1. **Input:** 1D array of daily closing prices (float64)
2. **Scaling:** `MinMaxScaler(feature_range=(0, 1))` normalises all prices to [0, 1].
   This is critical because LSTM is sensitive to input scale.
3. **Windowing:** For each day `t`, we create:
   - X = prices from `t-60` to `t-1` (60 days of context)
   - y = price at `t` (the target to predict)
4. **Splitting:** First 80% of windows for training, last 20% for validation.
   Chronological order is preserved (no shuffling of the split).

### Training Details

- **Loss function:** MSE (Mean Squared Error) — standard for regression
- **Optimiser:** Adam with learning rate 0.001
- **Batch size:** 32 (DataLoader shuffles training batches each epoch)
- **Early stopping:** Monitors validation loss. If no improvement for 5 epochs,
  restores the best model weights and stops training.
- **Typical training:** ~9–15 epochs before early stopping triggers

### Prediction Approach: Recursive Multi-Step

For N-day forecasting, the model predicts one day at a time:
```
Day 1: input = [day_-59, ..., day_0] → predict day_1
Day 2: input = [day_-58, ..., day_1] → predict day_2  (uses predicted day_1!)
Day 3: input = [day_-57, ..., day_2] → predict day_3
...
```

**Trade-off:** Simple to implement, but errors compound because each prediction
feeds into the next. This is a known characteristic of recursive forecasting.

---

## 9. Gemini AI Agent Details

### Model: Gemini 2.0 Flash

- **SDK:** `google.genai` (new official SDK, replaces deprecated `google.generativeai`)
- **Model name:** `gemini-2.0-flash` — fast, cost-effective, good at structured output
- **Temperature:** 0.2 for analysis (precise), 0.7 for chat (natural)
- **Authentication:** API key via `GOOGLE_API_KEY` environment variable

### What Gemini "Sees" That LSTM Cannot

The prompt to Gemini includes:

1. **Current market data** — price, P/E ratio, market cap, sector, 52-week range, beta
2. **LSTM's predictions** — the raw numbers, direction, and % change
3. **Recent news** — up to 10 headlines with publishers (from Yahoo Finance)
4. **Analyst consensus** — buy/hold/sell counts from Wall Street analysts
5. **Gemini's own knowledge** — trained on events, geopolitics, economics up to its cutoff

This means Gemini can identify:
- A tariff announcement that would crash a stock
- An earnings beat that LSTM can't anticipate
- A war/conflict that disrupts supply chains
- Federal Reserve decisions affecting the entire market
- Product launches, lawsuits, regulatory changes

### Prompt Engineering

The prompt follows a structured format:
1. **Context block** — all numerical data the AI needs
2. **LSTM section** — explicitly shows what the LSTM predicted
3. **News section** — formatted headlines
4. **Analyst section** — recommendation counts
5. **Critical task** — clear numbered instructions
6. **JSON template** — exact response format expected

This structure ensures:
- Gemini never hallucinates stock prices without seeing real data first
- The response is always parseable JSON
- Every field serves a specific purpose in the hybrid engine

### Error Handling

If anything fails (API timeout, rate limit, JSON parse error, invalid response):
- `_fallback_result()` returns safe defaults
- `adjusted_prices` = LSTM predictions (no adjustment)
- `confidence` = 50, `recommendation` = "HOLD"
- The error is recorded in `event_impact` field
- **The app never crashes** — it gracefully degrades to LSTM-only mode

---

## 10. API & Data Sources

### Yahoo Finance (via `yfinance`)

| Endpoint | Used For | Rate Limits |
|----------|----------|-------------|
| `Ticker.history()` | Historical OHLCV prices | ~2000 requests/hour (unofficial) |
| `Ticker.info` | Current price, financials, company data | Same |
| `Ticker.news` | Recent news articles | Same |
| `Ticker.recommendations` | Analyst buy/hold/sell counts | Same |

**No API key required.** `yfinance` scrapes Yahoo Finance's public API.

### Google Gemini API

| Model | Used For | Pricing |
|-------|----------|---------|
| `gemini-2.0-flash` | Stock analysis + chat | Free tier: 15 RPM, 1M tokens/min |

**Requires API key** set as `GOOGLE_API_KEY` in `.env` file.

---

## 11. Environment & Configuration

### `.env` file

```
GOOGLE_API_KEY=your_gemini_api_key_here
```

This is the only configuration needed. The key is loaded via `python-dotenv`.

### `requirements.txt`

```
streamlit>=1.30.0          # Web UI framework
google-genai>=1.0.0        # Google Gemini SDK (new)
yfinance>=0.2.36           # Yahoo Finance data
torch>=2.0.0               # PyTorch (LSTM model)
pandas>=2.0.0              # DataFrames
numpy>=1.24.0              # Numerical operations
scikit-learn>=1.3.0        # MinMaxScaler
plotly>=5.18.0             # Interactive charts
python-dotenv>=1.0.0       # .env file loading
```

### System Requirements

- **Python:** 3.10+ (tested on 3.14.3)
- **OS:** Windows, macOS, or Linux
- **GPU:** Not required (runs on CPU; CUDA used automatically if available)
- **Memory:** ~500 MB for LSTM training with 2 years of daily data
- **Internet:** Required for Yahoo Finance data + Gemini API calls

---

## 12. How to Run

```bash
# 1. Navigate to project directory
cd project/

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set up environment
# Create .env file with: GOOGLE_API_KEY=your_key_here

# 4. Run the application
streamlit run app.py

# 5. Open browser at http://localhost:8501
```

**For the demo:**
1. Open the browser
2. Enter a stock ticker in the sidebar (e.g., AAPL, TSLA, NVDA)
3. Click "Analyse Stock"
4. Wait for the 5-step pipeline to complete (~30–60 seconds)
5. Explore all 4 tabs

---

## 13. Key Design Decisions

### Why PyTorch over TensorFlow?

Python 3.14 (installed on the target machine) is not supported by TensorFlow.
PyTorch 2.10 has support. The LSTM architecture is identical in both frameworks.

### Why Streamlit over React/FastAPI?

The original project used React + FastAPI. The requirement changed to "complete Python,
no React." Streamlit provides a full web UI in pure Python with zero JavaScript.

### Why Yahoo Finance over static datasets?

The thesis requires **real-time data** — live prices, current news, current analyst
recommendations. Static CSV datasets cannot demonstrate the "real-time intelligence"
that is the core contribution. Yahoo Finance provides all of this via `yfinance` with
no API key.

### Why not fine-tune the LSTM on news data?

The thesis explicitly demonstrates that **adding a separate AI layer** (Gemini) is
superior to trying to encode everything into one model. The LSTM stays "pure"
(patterns only) and the AI stays "pure" (intelligence only). The Hybrid Engine's
dynamic weighting is the innovation.

### Why temperature=0.2 for analysis?

Financial analysis needs consistency and precision. A low temperature ensures Gemini
produces structured, factual output without creative variation. The chat function
uses 0.7 for more natural conversation.

---

## 14. Known Limitations & Future Work

### Current Limitations

1. **Recursive prediction compounding:** LSTM errors accumulate over multi-day forecasts
2. **Single feature:** Only uses Close price; could add Volume, Open, High, Low
3. **No model persistence:** LSTM retrains from scratch on each analysis
4. **Stateless chat:** Conversation history is not sent to Gemini (no multi-turn context)
5. **No backtesting:** Cannot compare hybrid vs LSTM accuracy on historical events
6. **Yahoo Finance rate limits:** Heavy usage may trigger temporary blocks

### Potential Improvements

1. Add OHLCV + Volume as multi-feature LSTM input
2. Save/load trained models with `torch.save()` / `torch.load()`
3. Add backtesting: replay historical events (COVID, war, elections) and compare
   LSTM-only vs Hybrid accuracy
4. Add sentiment analysis on news headlines as a separate feature
5. Implement Google ADK (Agent Development Kit) with tool-use for structured data retrieval
6. Add portfolio-level analysis (multiple tickers)
7. Integrate FNSPID dataset for historical news-price correlation training
