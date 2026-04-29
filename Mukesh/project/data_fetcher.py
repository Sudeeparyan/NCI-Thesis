import yfinance as yf
import pandas as pd


def get_stock_data(ticker: str, period: str = "2y") -> pd.DataFrame:
    """Fetch historical stock data from Yahoo Finance."""
    stock = yf.Ticker(ticker)
    df = stock.history(period=period)
    if df.empty:
        raise ValueError(f"No data found for ticker: {ticker}")
    return df


def get_current_price(ticker: str) -> dict:
    """Get current stock price and key metrics."""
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


def get_stock_news(ticker: str) -> list:
    """Get recent news for a stock."""
    stock = yf.Ticker(ticker)
    try:
        news = stock.news
        return news if news else []
    except Exception:
        return []


def get_analyst_recommendations(ticker: str) -> pd.DataFrame:
    """Get analyst recommendations."""
    stock = yf.Ticker(ticker)
    try:
        rec = stock.recommendations
        return rec if rec is not None else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


def get_stock_info(ticker: str) -> dict:
    """Get complete company info dict."""
    stock = yf.Ticker(ticker)
    return stock.info
