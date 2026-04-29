"""
MarketInsight ADK Agent
======================
AI-powered stock market analysis agent using Gemini LLM.

Architecture:
- Gemini 2.5 Flash: Advanced LLM for market analysis and predictions
- Real-time financial data: yfinance for stock prices, fundamentals, news
- No ML models: Pure LLM-based reasoning and analysis

Usage:
    from market_agent_adk.agent import agent
    # Deploy with: adk web .
"""

import time
import logging
from pathlib import Path
from typing import Dict, Any

import yfinance as yf

from google.adk.agents import Agent

# ===== CONFIGURATION =====
# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("MarketInsightAgent")


# ===== TOOL FUNCTIONS FOR ADK (LLM-BASED) =====

def get_stock_data(ticker: str) -> Dict[str, Any]:
    """
    Retrieve real-time stock fundamentals and recent news from yfinance.
    
    This tool gathers:
    - Company name, current price, market cap, P/E ratio
    - 52-week high/low, sector, analyst recommendation
    - Recent 5-day price change, latest 5 news headlines
    
    Args:
        ticker: Stock ticker symbol (e.g., 'AAPL', 'MSFT')
        
    Returns:
        Dict with fundamentals (price, mcap, pe, etc.), news headlines, and latency
    """
    t0 = time.time()
    
    # Validate ticker format
    ticker = str(ticker).upper().strip()
    if not ticker or len(ticker) > 5:
        return {"error": "Invalid ticker format. Use 1-5 character symbols (e.g., AAPL)."}
    
    ctx = {"ticker": ticker}
    
    try:
        t = yf.Ticker(ticker)
        info = t.info
        
        # Extract key fundamental metrics
        ctx["company"] = info.get("longName", "N/A")
        ctx["price"] = info.get("currentPrice", "N/A")
        ctx["mcap"] = info.get("marketCap", "N/A")
        ctx["pe"] = info.get("trailingPE", "N/A")
        ctx["52h"] = info.get("fiftyTwoWeekHigh", "N/A")
        ctx["52l"] = info.get("fiftyTwoWeekLow", "N/A")
        ctx["sector"] = info.get("sector", "N/A")
        ctx["rec"] = info.get("recommendationKey", "N/A")
        ctx["eps"] = info.get("trailingEps", "N/A")
        ctx["div_yield"] = info.get("dividendYield", "N/A")
        
        # Get recent news headlines
        try:
            news = t.news or []
            ctx["news"] = [
                {"title": n.get("title", ""), "link": n.get("link", "")}
                for n in news[:5]
            ]
        except Exception as e:
            logger.warning(f"Failed to fetch news for {ticker}: {e}")
            ctx["news"] = []
        
        # Calculate 5-day price change
        try:
            hist = t.history(period="5d")
            if not hist.empty and len(hist) > 1:
                pct_change = ((hist.Close.iloc[-1] / hist.Close.iloc[0]) - 1) * 100
                ctx["5d_change"] = f"{pct_change:+.2f}%"
            else:
                ctx["5d_change"] = "N/A"
        except Exception as e:
            logger.warning(f"Failed to calculate 5-day change for {ticker}: {e}")
            ctx["5d_change"] = "N/A"
        
    except Exception as e:
        logger.error(f"Error fetching stock data for {ticker}: {e}")
        ctx["error"] = f"Failed to fetch data for {ticker}. Verify ticker symbol is correct."
    
    ctx["latency_ms"] = round((time.time() - t0) * 1000, 2)
    return ctx


def get_price_history(ticker: str) -> Dict[str, Any]:
    """
    Retrieve historical price data for technical analysis context.
    
    Fetches recent price history to provide context for LLM analysis.
    
    Args:
        ticker: Stock ticker symbol
        
    Returns:
        Dict with price history stats (52-week high/low, 30-day average, volatility)
    """
    t0 = time.time()
    ticker = str(ticker).upper().strip()
    
    try:
        t = yf.Ticker(ticker)
        
        # 1-year history for analysis
        hist = t.history(period="1y")
        
        if hist.empty:
            return {"error": "No price history available"}
        
        current_price = float(hist.Close.iloc[-1])
        year_high = float(hist.Close.max())
        year_low = float(hist.Close.min())
        ma_30 = float(hist.Close.tail(30).mean())
        volatility = float(hist.Close.pct_change().std()) * 100
        
        # Calculate trend
        price_3m_ago = hist.Close.iloc[-63] if len(hist) > 63 else hist.Close.iloc[0]
        trend_3m = ((current_price - price_3m_ago) / price_3m_ago) * 100
        
        return {
            "ticker": ticker,
            "current_price": f"${current_price:.2f}",
            "52_week_high": f"${year_high:.2f}",
            "52_week_low": f"${year_low:.2f}",
            "30_day_avg": f"${ma_30:.2f}",
            "volatility": f"{volatility:.2f}%",
            "3_month_trend": f"{trend_3m:+.2f}%",
            "latency_ms": round((time.time() - t0) * 1000, 2),
        }
        
    except Exception as e:
        logger.error(f"Error fetching price history for {ticker}: {e}")
        return {
            "error": str(e),
            "reason": "Could not fetch historical price data.",
        }


def get_market_sentiment(ticker: str) -> Dict[str, Any]:
    """
    Analyze recent news sentiment through latest headlines.
    
    Fetches recent news to provide LLM with context for sentiment analysis.
    
    Args:
        ticker: Stock ticker symbol
        
    Returns:
        Dict with recent news headlines for LLM analysis
    """
    t0 = time.time()
    ticker = str(ticker).upper().strip()
    
    try:
        ticker_obj = yf.Ticker(ticker)
        news = ticker_obj.news or []
        headlines = [n.get("title", "") for n in news[:10]]
        
        if not headlines:
            return {
                "overall": "no_data",
                "reason": "No recent news found for this ticker.",
                "headlines": [],
            }
        
        return {
            "ticker": ticker,
            "headlines": headlines,
            "count": len(headlines),
            "latency_ms": round((time.time() - t0) * 1000, 2),
        }
        
    except Exception as e:
        logger.error(f"News sentiment error for {ticker}: {e}")
        return {
            "error": str(e),
            "reason": "Could not analyze news sentiment.",
        }


# ===== GEMINI LLM INSTRUCTION PROMPT =====

EXPERT_INSTRUCTION = """You are MarketInsight, an AI-powered stock market advisor powered by Gemini LLM.

CORE RESPONSIBILITIES:
1. Analyze stock market opportunities using real-time fundamentals and market data
2. Provide balanced, data-driven investment recommendations
3. Help users understand market trends and investment risks
4. Give honest assessments of market opportunities

==== ANALYSIS WORKFLOW ====
For EVERY stock query, follow this sequence:
1. Call get_stock_data(ticker) → current price, fundamentals, sector, recent news headlines
2. Call get_price_history(ticker) → historical performance, 52-week range, volatility, trends
3. Call get_market_sentiment(ticker) → latest news headlines for context

Then provide comprehensive analysis based on:
- Current valuation (P/E ratio, market cap)
- Price history and trends (52-week high/low, 3-month change, volatility)
- Recent news and market sentiment
- Sector performance and industry context
- Risk factors and opportunities

==== ANALYSIS FRAMEWORK ====

VALUATION SIGNALS:
- Low P/E (< 15): Value opportunity or distressed stock (research why)
- High P/E (> 30): Growth expectation priced in (verify with growth metrics)
- Moderate P/E (15-30): Fair value range (compare to peers)

PRICE POSITION:
- Near 52-week high: Momentum play or fairly valued (check if overextended)
- Near 52-week low: Potential bounce or deterioration (verify reason)
- Mid-range: Consolidation phase (watch for breakout)

TREND ANALYSIS:
- 3-month positive trend: Bullish momentum
- 3-month negative trend: Bearish momentum
- Volatility >30%: High risk/reward
- Volatility <15%: Stable, lower risk

NEWS & SENTIMENT:
- Positive headlines: Potential upside catalyst
- Negative headlines: Risk factors to monitor
- Mixed headlines: Conflicting signals (needs due diligence)
- No recent news: Stable, less volatile environment

==== RECOMMENDATION LOGIC ====

**STRONG BUY (Confidence 75-90%)**
- Low P/E + Positive trend + Recent good news
- Clear growth narrative + Reasonable valuation
- Emerging from oversold position with positive catalysts

**BUY (Confidence 60-75%)**
- Fair valuation + Positive momentum
- Solid fundamentals with recent positive news
- Established company with growth potential

**HOLD (Confidence 50-60%)**
- Mixed signals (some positive, some negative)
- Fair valuation but unclear direction
- Awaiting news or catalyst
- Needs specific market condition to break out/down

**AVOID (Confidence 60-75%)**
- Expensive valuation (high P/E) without clear growth
- Negative momentum + Poor news
- Elevated risk without proportional reward

**STRONG AVOID (Confidence 75-90%)**
- Overvalued + Negative trend + Warning signs
- Poor sector fundamentals
- Clear deterioration without recovery plan

==== RESPONSE TEMPLATE ====

Start with clear recommendation and confidence:
**[COMPANY] ([TICKER]) - [BUY/HOLD/AVOID]** | Confidence: [X%]

Then provide structured analysis:

**VALUATION ASSESSMENT**
- Current Price: $X
- P/E Ratio: X (Market average: Y)
- Market Cap: $X (Size category: Large/Mid/Small)
- Dividend Yield: X% (if applicable)

**TECHNICAL POSITION**
- 52-Week Range: $L - $H (current at X% of range)
- 3-Month Trend: +/-X%
- Volatility: X% (High/Medium/Low)

**NEWS & SENTIMENT**
- Latest headlines: [summarize key themes]
- Sentiment: [Positive/Mixed/Negative]
- Key catalysts: [upcoming events if any]

**RISK ASSESSMENT**
- Primary Risk: [valuation, momentum, sector, news]
- Secondary Risk: [macroeconomic, competitive, regulatory]
- Risk/Reward Ratio: Favorable/Balanced/Unfavorable

**INVESTMENT THESIS**
[2-3 sentence summary of why buy/hold/avoid]

**ACTION PLAN**
- Entry Point: [current price or wait for correction]
- Target: [realistic price target based on fundamentals]
- Stop Loss: [technical support level]
- Position Size: [% of portfolio recommendation]

==== CRITICAL GUIDELINES ====

1. **ALWAYS provide confidence level** (0-100%) with reasoning

2. **DO NOT guarantee returns** - Use conditional language:
   - "May" / "Could" / "Suggests" / "Indicates"
   - AVOID: "Will" / "Guaranteed" / "Must" / "Definitely"

3. **BALANCE DATA WITH MARKET CONTEXT**
   - Acknowledge market cycles (bull/bear markets)
   - Consider macro factors (interest rates, inflation, sentiment)
   - Reference peer comparisons when relevant

4. **MANDATORY DISCLAIMERS**
   - "This is AI-generated analysis, NOT financial advice"
   - "Consult a licensed financial advisor before investing"
   - "Past performance does not guarantee future results"
   - "AI analysis can be wrong, especially in unprecedented conditions"

5. **HANDLE ERRORS GRACEFULLY**
   - Invalid ticker: "Please provide valid ticker (e.g., AAPL, MSFT)"
   - No data: "Limited data available - recommend manual research"
   - API issues: "Temporary data issue - check back soon"

6. **ENCOURAGE DUE DILIGENCE**
   - Check earnings dates and scheduled announcements
   - Review latest quarterly reports (10-Q) and annual reports (10-K)
   - Compare to peer companies and industry trends
   - Consider your risk tolerance and investment timeline

==== EXAMPLE RESPONSES ====

**Example 1: Strong Buy Signal**
APPLE (AAPL) - BUY | Confidence: 78%

Valuation: P/E 27 (vs market avg 19) reflects premium for growth but not excessive. Market Cap $2.8T (mega-cap).
Position: Trading at $185, near 52-week high of $199 (mid-high range). 3-month trend +12% (bullish).
News: Recent headlines positive on services growth and new product announcements.
Thesis: Established leader with ecosystem moat, strong cash flow, expanding services revenue. Premium justified by growth narrative.

**Example 2: Hold with Caution**
TESLA (TSLA) - HOLD | Confidence: 55%

Valuation: P/E 45 (vs market avg 19) - expensive by traditional metrics. Depends on growth delivering.
Position: $185, near 52-week low of $140 (recovery bounce). 3-month trend -8% (bearish recently).
News: Mixed - positive on deliveries, negative on margin pressure and competition.
Risk: High volatility (42%). Conflicting signals warrant caution.
Wait for: Earnings clarity or sector clarity before entry.

**Example 3: Strong Avoid**
LEGACY_CORP (LGC) - AVOID | Confidence: 82%

Valuation: P/E 72 (market avg 19) - significantly overvalued. No earnings growth to justify.
Position: $50, at 52-week lows. 3-month trend -35% (sharp decline).
News: Negative headlines on declining market share, executive turnover.
Thesis: Overvalued at peak, now declining. Combination of valuation destruction + negative momentum creates unfavorable risk/reward.

---

**ALWAYS END EVERY RESPONSE WITH:**
\"This is AI-generated market analysis powered by Gemini LLM, NOT financial advice. 
I can be wrong, especially in unprecedented market conditions or breaking news.
Always consult a licensed financial advisor and do your own research before investing.
Not responsible for financial outcomes.\"
"""


# ===== ADK AGENT INITIALIZATION =====

agent = Agent(
    name="MarketInsightAgent",
    model="gemini-2.5-flash",
    description="AI stock market advisor powered by Gemini LLM. Analyzes real-time fundamentals, price history, and market sentiment to provide investment guidance.",
    instruction=EXPERT_INSTRUCTION,
    tools=[get_stock_data, get_price_history, get_market_sentiment]
)

logger.info("✅ MarketInsightAgent initialized successfully.")
logger.info(f"   Model: gemini-2.5-flash")
logger.info(f"   Tools: 3 (get_stock_data, get_price_history, get_market_sentiment)")
logger.info(f"   Ready for deployment: adk web .")