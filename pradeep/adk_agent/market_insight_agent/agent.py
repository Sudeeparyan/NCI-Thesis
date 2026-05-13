"""
MarketInsight ADK Agent — Google Agent Development Kit implementation.
NCI MSCBD Dissertation — Pradeep Siriseti (3159754)

This agent exposes stock analysis tools (price lookup, technical indicators,
news, analyst data, and XGBoost predictions) via the ADK framework so that
`adk web` can serve the interactive debug UI at http://localhost:8000.
"""

import json
import numpy as np
import pandas as pd
import yfinance as yf
import xgboost as xgb
from sklearn.preprocessing import MinMaxScaler
from sklearn.neural_network import MLPRegressor
from google.adk.agents import Agent

# ═══════════════════════════════════════════════════════════════════
# DATA HELPERS
# ═══════════════════════════════════════════════════════════════════

def _get_stock_data(ticker: str, period: str = "2y") -> pd.DataFrame:
    stock = yf.Ticker(ticker)
    df = stock.history(period=period)
    if df.empty:
        raise ValueError(f"No data for {ticker}")
    return df


# ═══════════════════════════════════════════════════════════════════
# TOOL FUNCTIONS  (plain Python functions — ADK auto-wraps them)
# ═══════════════════════════════════════════════════════════════════

def get_current_price(ticker: str) -> dict:
    """Get the current stock price and key financial metrics for a ticker.

    Args:
        ticker: Stock ticker symbol, e.g. AAPL, MSFT, TSLA.

    Returns:
        Dictionary with current price, P/E ratio, market cap, beta,
        52-week high/low, sector, and other fundamentals.
    """
    stock = yf.Ticker(ticker)
    info = stock.info
    return {
        "current_price": info.get("currentPrice", info.get("regularMarketPrice", 0)),
        "previous_close": info.get("previousClose", 0),
        "open": info.get("open", info.get("regularMarketOpen", 0)),
        "day_high": info.get("dayHigh", info.get("regularMarketDayHigh", 0)),
        "day_low": info.get("dayLow", info.get("regularMarketDayLow", 0)),
        "volume": info.get("volume", info.get("regularMarketVolume", 0)),
        "market_cap": info.get("marketCap", 0),
        "pe_ratio": info.get("trailingPE", "N/A"),
        "forward_pe": info.get("forwardPE", "N/A"),
        "52w_high": info.get("fiftyTwoWeekHigh", 0),
        "52w_low": info.get("fiftyTwoWeekLow", 0),
        "beta": info.get("beta", "N/A"),
        "dividend_yield": info.get("dividendYield", "N/A"),
        "profit_margin": info.get("profitMargins", "N/A"),
        "name": info.get("longName", ticker),
        "sector": info.get("sector", "N/A"),
        "industry": info.get("industry", "N/A"),
    }


def get_price_history(ticker: str, period: str = "3mo") -> dict:
    """Get historical OHLCV price data for a stock ticker.

    Args:
        ticker: Stock ticker symbol, e.g. AAPL.
        period: Time range — one of 1mo, 3mo, 6mo, 1y, 2y.

    Returns:
        Dictionary with dates, open/high/low/close arrays, volume,
        latest close price, and period percentage change.
    """
    df = _get_stock_data(ticker, period)
    return {
        "ticker": ticker,
        "period": period,
        "dates": [d.strftime("%Y-%m-%d") for d in df.index],
        "close": df["Close"].round(2).tolist(),
        "volume": df["Volume"].astype(int).tolist(),
        "latest_close": round(float(df["Close"].iloc[-1]), 2),
        "change_pct": round(
            (float(df["Close"].iloc[-1]) / float(df["Close"].iloc[0]) - 1) * 100, 2
        ),
    }


def get_stock_news(ticker: str) -> dict:
    """Get the latest news headlines for a stock ticker.

    Args:
        ticker: Stock ticker symbol, e.g. AAPL.

    Returns:
        Dictionary with a list of recent news items including title,
        publisher, and summary.
    """
    stock = yf.Ticker(ticker)
    try:
        news = stock.news or []
    except Exception:
        news = []
    items = []
    for item in news[:8]:
        content = item.get("content", item)
        provider = content.get("provider", {})
        publisher = (
            provider.get("displayName", "Unknown")
            if isinstance(provider, dict) else "Unknown"
        )
        items.append({
            "title": content.get("title", "N/A"),
            "publisher": publisher,
            "summary": str(content.get("summary", ""))[:300],
        })
    return {"ticker": ticker, "news_count": len(items), "articles": items}


def get_analyst_recommendations(ticker: str) -> dict:
    """Get Wall Street analyst buy/hold/sell recommendations.

    Args:
        ticker: Stock ticker symbol, e.g. AAPL.

    Returns:
        Dictionary with recent analyst recommendation records.
    """
    stock = yf.Ticker(ticker)
    try:
        rec = stock.recommendations
        if rec is not None and not rec.empty:
            records = rec.tail(6).reset_index().to_dict(orient="records")
            # Convert any non-serialisable types
            for r in records:
                for k, v in r.items():
                    if hasattr(v, "isoformat"):
                        r[k] = str(v)
            return {"ticker": ticker, "recommendations": records}
    except Exception:
        pass
    return {"ticker": ticker, "recommendations": []}


def compute_technical_indicators(ticker: str, period: str = "1y") -> dict:
    """Compute technical indicators: MA, RSI, MACD, Bollinger Bands, ATR.

    Args:
        ticker: Stock ticker symbol, e.g. AAPL.
        period: Lookback period — one of 6mo, 1y, 2y.

    Returns:
        Dictionary with moving averages, RSI, MACD, Bollinger Band values,
        ATR, momentum, volume trend, support/resistance, and a composite score.
    """
    df = _get_stock_data(ticker, period)
    c = df["Close"].values.astype(float)
    h = df["High"].values.astype(float)
    lo = df["Low"].values.astype(float)
    v = df["Volume"].values.astype(float)
    n = len(c)
    current = float(c[-1])
    result = {"current_price": round(current, 2), "data_points": n}

    def _sma(arr, window):
        w = min(window, len(arr))
        return float(arr[-w:].mean())

    ma5, ma20, ma50 = _sma(c, 5), _sma(c, 20), _sma(c, 50)
    result.update({"ma5": round(ma5, 2), "ma20": round(ma20, 2), "ma50": round(ma50, 2)})

    if current > ma20 and ma20 > ma50:
        ma_signal = "bullish"
    elif current < ma20 and ma20 < ma50:
        ma_signal = "bearish"
    else:
        ma_signal = "mixed"
    result["ma_signal"] = ma_signal

    # RSI
    rsi_period = min(14, n - 1)
    deltas = np.diff(c[-(rsi_period + 1):])
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    avg_gain = float(gains.mean()) if len(gains) > 0 else 0.0
    avg_loss = float(losses.mean()) if len(losses) > 0 else 1e-10
    rs = avg_gain / max(avg_loss, 1e-10)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    result["rsi"] = round(rsi, 2)
    result["rsi_signal"] = "overbought" if rsi >= 70 else ("oversold" if rsi <= 30 else "neutral")

    # MACD
    def _ema(arr, span):
        return pd.Series(arr).ewm(span=span, adjust=False).mean().to_numpy()

    ema12 = _ema(c, 12)
    ema26 = _ema(c, 26)
    macd_line = ema12 - ema26
    signal_line = _ema(macd_line, 9)
    macd_hist = macd_line - signal_line
    result.update({
        "macd": round(float(macd_line[-1]), 4),
        "macd_signal_line": round(float(signal_line[-1]), 4),
        "macd_histogram": round(float(macd_hist[-1]), 4),
    })

    # Bollinger Bands
    bb_window = min(20, n)
    bb_slice = c[-bb_window:]
    bb_mid = float(bb_slice.mean())
    bb_std = float(bb_slice.std(ddof=0))
    bb_upper = bb_mid + 2.0 * bb_std
    bb_lower = bb_mid - 2.0 * bb_std
    bb_range = bb_upper - bb_lower
    bb_pos = (current - bb_lower) / bb_range if bb_range > 0 else 0.5
    result.update({
        "bb_upper": round(bb_upper, 2),
        "bb_lower": round(bb_lower, 2),
        "bb_position": round(float(bb_pos), 3),
    })

    # Momentum
    mom5 = float((c[-1] / c[-6] - 1) * 100) if n >= 6 else 0.0
    mom20 = float((c[-1] / c[-21] - 1) * 100) if n >= 21 else 0.0
    result.update({"momentum_5d": round(mom5, 2), "momentum_20d": round(mom20, 2)})

    # Composite score
    score = 0.0
    if ma_signal == "bullish":
        score += 0.30
    elif ma_signal == "bearish":
        score -= 0.30
    if rsi >= 70:
        score -= 0.15
    elif rsi <= 30:
        score += 0.15
    if mom20 > 5:
        score += 0.20
    elif mom20 < -5:
        score -= 0.20
    result["composite_score"] = round(max(-1.0, min(1.0, score)), 3)
    return result


def run_xgboost_prediction(ticker: str, forecast_days: int = 7) -> dict:
    """Run XGBoost model to predict future stock prices.

    Args:
        ticker: Stock ticker symbol, e.g. AAPL.
        forecast_days: Number of trading days to forecast (1-30).

    Returns:
        Dictionary with predicted prices, model accuracy metrics (RMSE, MAE, MAPE),
        and top feature importances.
    """
    forecast_days = max(1, min(30, int(forecast_days)))
    df = _get_stock_data(ticker, "2y")
    close = df["Close"].values.astype(float)
    volume = df["Volume"].values.astype(float)

    # Build features
    c = pd.Series(close)
    vol = pd.Series(volume)
    feats = pd.DataFrame(index=c.index)
    for lag in [1, 2, 3, 5, 10, 20]:
        feats[f"ret_{lag}d"] = c.pct_change(lag).fillna(0).clip(-0.5, 0.5)
    ma5 = c.rolling(5, min_periods=1).mean()
    ma20 = c.rolling(20, min_periods=1).mean()
    ma50 = c.rolling(50, min_periods=1).mean()
    feats["price_ma5"] = (c / ma5).replace([np.inf, -np.inf], 1.0)
    feats["price_ma20"] = (c / ma20).replace([np.inf, -np.inf], 1.0)
    feats["price_ma50"] = (c / ma50).replace([np.inf, -np.inf], 1.0)

    delta = c.diff()
    gain = delta.where(delta > 0, 0.0).rolling(14, min_periods=1).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(14, min_periods=1).mean()
    rs = gain / loss.replace(0, 1e-10)
    feats["rsi"] = (100.0 - 100.0 / (1.0 + rs)) / 100.0

    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    safe_c = c.replace(0, 1e-10)
    feats["macd_ratio"] = (macd_line / safe_c).clip(-0.2, 0.2)

    pct_ret = c.pct_change().fillna(0)
    feats["vol_10d"] = pct_ret.rolling(10, min_periods=1).std().fillna(0)
    vol_ma20 = vol.rolling(20, min_periods=1).mean().replace(0, 1.0)
    feats["vol_ratio"] = (vol / vol_ma20).clip(0, 10)
    feats = feats.fillna(0).replace([np.inf, -np.inf], 0)

    X = feats.values[:-1]
    y = close[1:]
    split = int(len(X) * 0.8)

    model = xgb.XGBRegressor(
        n_estimators=400, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        early_stopping_rounds=25, eval_metric="rmse",
        random_state=42, verbosity=0,
    )
    model.fit(X[:split], y[:split],
              eval_set=[(X[split:], y[split:])], verbose=False)

    # Evaluate
    y_pred = model.predict(X[split:])
    y_test = y[split:]
    rmse = float(np.sqrt(np.mean((y_test - y_pred) ** 2)))
    mae = float(np.mean(np.abs(y_test - y_pred)))
    mape = float(np.mean(np.abs((y_test - y_pred) / np.maximum(y_test, 1e-10))) * 100)

    # Forecast
    close_list = close.tolist()
    volume_list = volume.tolist()
    predictions = []
    for _ in range(forecast_days):
        c2 = pd.Series(np.array(close_list, dtype=float))
        v2 = pd.Series(np.array(volume_list, dtype=float))
        f2 = pd.DataFrame(index=c2.index)
        for lag in [1, 2, 3, 5, 10, 20]:
            f2[f"ret_{lag}d"] = c2.pct_change(lag).fillna(0).clip(-0.5, 0.5)
        m5 = c2.rolling(5, min_periods=1).mean()
        m20 = c2.rolling(20, min_periods=1).mean()
        m50 = c2.rolling(50, min_periods=1).mean()
        f2["price_ma5"] = (c2 / m5).replace([np.inf, -np.inf], 1.0)
        f2["price_ma20"] = (c2 / m20).replace([np.inf, -np.inf], 1.0)
        f2["price_ma50"] = (c2 / m50).replace([np.inf, -np.inf], 1.0)
        d2 = c2.diff()
        g2 = d2.where(d2 > 0, 0.0).rolling(14, min_periods=1).mean()
        l2 = (-d2.where(d2 < 0, 0.0)).rolling(14, min_periods=1).mean()
        rs2 = g2 / l2.replace(0, 1e-10)
        f2["rsi"] = (100.0 - 100.0 / (1.0 + rs2)) / 100.0
        e12 = c2.ewm(span=12, adjust=False).mean()
        e26 = c2.ewm(span=26, adjust=False).mean()
        sc2 = c2.replace(0, 1e-10)
        f2["macd_ratio"] = ((e12 - e26) / sc2).clip(-0.2, 0.2)
        pr2 = c2.pct_change().fillna(0)
        f2["vol_10d"] = pr2.rolling(10, min_periods=1).std().fillna(0)
        vm20 = v2.rolling(20, min_periods=1).mean().replace(0, 1.0)
        f2["vol_ratio"] = (v2 / vm20).clip(0, 10)
        f2 = f2.fillna(0).replace([np.inf, -np.inf], 0)
        pred = float(model.predict(f2.values[-1].reshape(1, -1))[0])
        pred = max(pred, 0.01)
        predictions.append(round(pred, 2))
        close_list.append(pred)
        volume_list.append(volume_list[-1])

    # Top features
    fi = dict(sorted(
        zip(feats.columns.tolist(), model.feature_importances_.tolist()),
        key=lambda x: x[1], reverse=True,
    )[:5])

    return {
        "ticker": ticker,
        "forecast_days": forecast_days,
        "predicted_prices": predictions,
        "current_price": round(float(close[-1]), 2),
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "mape": round(mape, 2),
        "top_features": {k: round(v, 4) for k, v in fi.items()},
    }


# ═══════════════════════════════════════════════════════════════════
# ADK ROOT AGENT
# ═══════════════════════════════════════════════════════════════════

root_agent = Agent(
    model="gemini-2.0-flash",
    name="market_insight_agent",
    description="MarketInsight AI — an expert stock analysis agent with real-time market tools.",
    instruction=(
        "You are **MarketInsight AI**, an expert financial analyst built for "
        "an NCI MSCBD dissertation project.\n\n"
        "## Your Capabilities\n"
        "You have access to five powerful market data tools:\n"
        "1. **get_current_price** — live price and fundamentals\n"
        "2. **get_price_history** — historical OHLCV data\n"
        "3. **get_stock_news** — recent news headlines\n"
        "4. **get_analyst_recommendations** — Wall Street ratings\n"
        "5. **compute_technical_indicators** — MA, RSI, MACD, Bollinger Bands\n"
        "6. **run_xgboost_prediction** — XGBoost ML model for price forecasting\n\n"
        "## Instructions\n"
        "- When the user asks about a stock, **proactively call your tools** to gather data.\n"
        "- Always provide evidence-based analysis grounded in the tool results.\n"
        "- Format your response with clear Markdown sections:\n"
        "  - 📊 Price Snapshot (use a table)\n"
        "  - 📈 Technical Analysis\n"
        "  - 📰 Recent News & Catalysts\n"
        "  - 🏦 Analyst Consensus\n"
        "  - 🤖 XGBoost Prediction (when requested)\n"
        "  - ⚖️ Verdict & Recommendation\n"
        "- Start with a one-line summary verdict using an emoji "
        "(🟢 bullish, 🔴 bearish, 🟡 neutral).\n"
        "- Use **bold** for key numbers, $ for prices, % for percentages.\n"
        "- End with ⚠️ disclaimer: this is educational, not financial advice.\n"
        "- Never fabricate numbers — only report data returned by your tools.\n"
    ),
    tools=[
        get_current_price,
        get_price_history,
        get_stock_news,
        get_analyst_recommendations,
        compute_technical_indicators,
        run_xgboost_prediction,
    ],
)
