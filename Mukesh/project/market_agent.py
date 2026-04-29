import json
from google import genai
from google.genai import types
from data_fetcher import get_stock_news, get_analyst_recommendations, get_stock_info


class MarketIntelligenceAgent:
    """Google Gemini-powered agent that provides real-time market intelligence.

    Unlike LSTM which only sees historical prices, this agent analyses breaking
    news, geopolitical events, analyst sentiment and macro-economic signals to
    adjust predictions.
    """

    def __init__(self, api_key: str, model_name: str = "gemini-2.0-flash"):
        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name

    # ------------------------------------------------------------------
    # System prompts
    # ------------------------------------------------------------------
    @staticmethod
    def _system_prompt():
        return (
            "You are an expert financial analyst AI with deep knowledge of global "
            "markets, economics, geopolitics and their impact on stock prices. "
            "Your special skill is identifying real-world events — wars, elections, "
            "policy changes, tariffs, pandemics, central bank decisions — that a "
            "purely historical LSTM model would completely miss. Always return "
            "strictly valid JSON when asked."
        )

    @staticmethod
    def _chat_system_prompt():
        return (
            "You are MarketInsight AI, an expert financial analyst assistant. "
            "Help users understand stock markets, analyse companies & trends, and "
            "make informed decisions. Provide balanced bull/bear analysis. "
            "Remind users this is educational, not financial advice."
        )

    # ------------------------------------------------------------------
    # Core analysis
    # ------------------------------------------------------------------
    def analyze_stock(self, ticker: str, lstm_predictions, current_price: float) -> dict:
        """Analyse a stock using Gemini, considering real-time intelligence."""

        # Gather real-time context
        news = get_stock_news(ticker)
        info = get_stock_info(ticker)
        recommendations = get_analyst_recommendations(ticker)

        news_text = self._format_news(news)
        rec_text = self._format_recommendations(recommendations)
        metrics_text = self._format_metrics(info)

        n_days = len(lstm_predictions)
        lstm_list = [round(float(p), 2) for p in lstm_predictions]
        lstm_dir = "UP" if lstm_list[-1] > current_price else "DOWN"
        lstm_chg = ((lstm_list[-1] - current_price) / current_price) * 100

        prompt = f"""Analyse {ticker} ({info.get('longName', ticker)}) and provide a prediction adjustment.

CURRENT DATA:
- Current Price: ${current_price:.2f}
- Sector: {info.get('sector', 'N/A')}
- Industry: {info.get('industry', 'N/A')}
{metrics_text}

LSTM MODEL PREDICTION (based purely on historical price patterns):
- Predicted prices for next {n_days} days: {lstm_list}
- LSTM Direction: {lstm_dir}
- LSTM Change: {lstm_chg:.2f}%

RECENT NEWS & EVENTS:
{news_text}

ANALYST RECOMMENDATIONS:
{rec_text}

CRITICAL TASK – You can see what LSTM cannot:
1. Identify breaking news, geopolitical events, policy changes or market-moving events.
2. Assess whether these events make the LSTM prediction unreliable.
3. Provide your adjusted {n_days}-day price prediction considering BOTH patterns AND events.
4. Explain specifically what the LSTM model is missing.

Respond in EXACTLY this JSON (no extra text, no markdown fences):
{{
  "sentiment_score": <float -1.0 to 1.0>,
  "sentiment_label": "<positive|negative|neutral>",
  "event_impact": "<description of real-world events LSTM would miss>",
  "events_detected": ["<event1>", "<event2>"],
  "lstm_blind_spots": "<what LSTM cannot see that you can>",
  "adjustment_direction": "<up|down|none>",
  "adjustment_percentage": <float>,
  "adjusted_prices": [<exactly {n_days} numbers>],
  "confidence": <int 0-100>,
  "risk_factors": ["<risk1>", "<risk2>"],
  "recommendation": "<BUY|HOLD|SELL>",
  "reasoning": "<detailed reasoning>",
  "thesis_insight": "<why hybrid is better than LSTM alone for this case>"
}}"""

        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=self._system_prompt(),
                    temperature=0.2,
                ),
            )
            text = response.text.strip()

            # Strip markdown fences if model adds them anyway
            if "```json" in text:
                text = text.split("```json")[1].split("```")[0]
            elif "```" in text:
                text = text.split("```")[1].split("```")[0]

            result = json.loads(text.strip())

            # Validate adjusted_prices length
            adj = result.get("adjusted_prices", [])
            if not adj or len(adj) != n_days:
                result["adjusted_prices"] = lstm_list

            return result

        except Exception as e:
            return self._fallback_result(lstm_list, str(e))

    # ------------------------------------------------------------------
    # Standalone AI prediction (no LSTM input) — used by Phase 2 & 3
    # ------------------------------------------------------------------
    def predict_stock_standalone(self, ticker: str, current_price: float, forecast_days: int) -> dict:
        """Predict stock prices using ONLY AI intelligence — no LSTM input."""
        news = get_stock_news(ticker)
        info = get_stock_info(ticker)
        recommendations = get_analyst_recommendations(ticker)

        news_text = self._format_news(news)
        rec_text = self._format_recommendations(recommendations)
        metrics_text = self._format_metrics(info)

        prompt = f"""Analyse {ticker} ({info.get('longName', ticker)}) and predict its stock price for the next {forecast_days} trading days.

You must predict ONLY from current market intelligence — no historical model is available.

CURRENT DATA:
- Current Price: ${current_price:.2f}
- Sector: {info.get('sector', 'N/A')}
- Industry: {info.get('industry', 'N/A')}
{metrics_text}

RECENT NEWS & EVENTS:
{news_text}

ANALYST RECOMMENDATIONS:
{rec_text}

YOUR TASK:
1. Assess current market conditions, news, events and sentiment.
2. Consider global economic and geopolitical factors.
3. Predict the closing price for each of the next {forecast_days} trading days.
4. Be specific with price numbers — each day should reflect your daily expectation.

Respond in EXACTLY this JSON (no extra text, no markdown fences):
{{
  "sentiment_score": <float -1.0 to 1.0>,
  "sentiment_label": "<positive|negative|neutral>",
  "event_impact": "<real-world events affecting this stock>",
  "events_detected": ["<event1>", "<event2>"],
  "market_analysis": "<current market conditions>",
  "adjustment_direction": "<up|down|none>",
  "adjustment_percentage": <float>,
  "predicted_prices": [<exactly {forecast_days} daily closing prices>],
  "confidence": <int 0-100>,
  "risk_factors": ["<risk1>", "<risk2>"],
  "recommendation": "<BUY|HOLD|SELL>",
  "reasoning": "<detailed reasoning>",
  "key_drivers": "<main factors driving your prediction>"
}}"""

        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=self._system_prompt(),
                    temperature=0.2,
                ),
            )
            text = response.text.strip()
            if "```json" in text:
                text = text.split("```json")[1].split("```")[0]
            elif "```" in text:
                text = text.split("```")[1].split("```")[0]

            result = json.loads(text.strip())
            prices = result.get("predicted_prices", [])
            if not prices or len(prices) != forecast_days:
                result["predicted_prices"] = [current_price] * forecast_days
            return result

        except Exception as e:
            return {
                "sentiment_score": 0,
                "sentiment_label": "neutral",
                "event_impact": f"Analysis incomplete — {e}",
                "events_detected": [],
                "market_analysis": "Unable to complete analysis",
                "adjustment_direction": "none",
                "adjustment_percentage": 0,
                "predicted_prices": [current_price] * forecast_days,
                "confidence": 50,
                "risk_factors": ["Incomplete analysis"],
                "recommendation": "HOLD",
                "reasoning": "AI analysis could not complete.",
                "key_drivers": "N/A",
            }

    # ------------------------------------------------------------------
    # Chat
    # ------------------------------------------------------------------
    def chat(self, message: str, history: list | None = None) -> str:
        """Conversational chat about stocks / markets."""
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=message,
            config=types.GenerateContentConfig(
                system_instruction=self._chat_system_prompt(),
                temperature=0.7,
            ),
        )
        return response.text

    # ------------------------------------------------------------------
    # Formatting helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _format_news(news: list) -> str:
        if not news:
            return "  No recent news available."
        lines = []
        for i, item in enumerate(news[:10]):
            # yfinance >=0.2.36 nests data under 'content'
            content = item.get("content", item)
            title = content.get("title", "N/A")
            provider = content.get("provider", {})
            publisher = provider.get("displayName", "Unknown") if isinstance(provider, dict) else "Unknown"
            lines.append(f"  {i + 1}. [{publisher}] {title}")
        return "\n".join(lines)

    @staticmethod
    def _format_recommendations(rec) -> str:
        if rec is None or (hasattr(rec, "empty") and rec.empty):
            return "  No analyst recommendations available."
        try:
            return rec.tail(5).to_string()
        except Exception:
            return "  No analyst recommendations available."

    @staticmethod
    def _format_metrics(info: dict) -> str:
        pairs = {
            "P/E Ratio": info.get("trailingPE", "N/A"),
            "Forward P/E": info.get("forwardPE", "N/A"),
            "Market Cap": info.get("marketCap", "N/A"),
            "52-Week High": info.get("fiftyTwoWeekHigh", "N/A"),
            "52-Week Low": info.get("fiftyTwoWeekLow", "N/A"),
            "Beta": info.get("beta", "N/A"),
            "Dividend Yield": info.get("dividendYield", "N/A"),
            "Profit Margin": info.get("profitMargins", "N/A"),
        }
        return "KEY METRICS:\n" + "\n".join(f"  - {k}: {v}" for k, v in pairs.items())

    @staticmethod
    def _fallback_result(lstm_list: list, error: str) -> dict:
        return {
            "sentiment_score": 0,
            "sentiment_label": "neutral",
            "event_impact": f"Analysis incomplete — {error}",
            "events_detected": [],
            "lstm_blind_spots": "Unable to fully analyse",
            "adjustment_direction": "none",
            "adjustment_percentage": 0,
            "adjusted_prices": lstm_list,
            "confidence": 50,
            "risk_factors": ["Incomplete analysis"],
            "recommendation": "HOLD",
            "reasoning": "Gemini analysis could not complete. Falling back to LSTM prediction.",
            "thesis_insight": "Demonstrates the need for robust error-handling in hybrid systems.",
        }
