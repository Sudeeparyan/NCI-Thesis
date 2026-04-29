import numpy as np


class HybridPredictionEngine:
    """Combines LSTM pattern-based predictions with Gemini real-time intelligence.

    The weighting scheme is *dynamic*:
      - Base AI weight: 0.30  (LSTM dominates in calm markets)
      - +0.40 * (confidence/100)  → higher AI confidence shifts weight
      - +0.10 if |sentiment| > 0.5 → strong news signal boosts AI
    This means during normal conditions LSTM leads, but during
    breaking events the AI's real-world awareness takes over — which is
    the core thesis contribution.
    """

    @staticmethod
    def combine(
        lstm_prices,
        ai_analysis: dict,
        current_price: float,
    ) -> dict:
        """Return a merged result dict with all three prediction tracks."""

        ai_prices = ai_analysis.get("adjusted_prices", lstm_prices)
        confidence = ai_analysis.get("confidence", 50) / 100.0
        sentiment = ai_analysis.get("sentiment_score", 0)

        # --- dynamic weighting ---
        ai_weight = 0.30 + confidence * 0.40          # 0.30 – 0.70
        if abs(sentiment) > 0.5:
            ai_weight = min(ai_weight + 0.10, 0.80)
        lstm_weight = 1.0 - ai_weight

        # Align array lengths
        lstm_arr = np.array(lstm_prices, dtype=float)
        ai_arr = np.array(ai_prices, dtype=float)
        n = min(len(lstm_arr), len(ai_arr))
        lstm_arr, ai_arr = lstm_arr[:n], ai_arr[:n]

        hybrid = lstm_weight * lstm_arr + ai_weight * ai_arr

        def _pct(final):
            return ((final - current_price) / current_price) * 100 if current_price else 0

        return {
            # price tracks
            "lstm_prices": lstm_arr.tolist(),
            "ai_prices": ai_arr.tolist(),
            "hybrid_prices": hybrid.tolist(),
            # final day values
            "lstm_final": float(lstm_arr[-1]),
            "ai_final": float(ai_arr[-1]),
            "hybrid_final": float(hybrid[-1]),
            # % change from current
            "lstm_change": round(_pct(lstm_arr[-1]), 2),
            "ai_change": round(_pct(ai_arr[-1]), 2),
            "hybrid_change": round(_pct(hybrid[-1]), 2),
            # weights used
            "lstm_weight": round(lstm_weight, 2),
            "ai_weight": round(ai_weight, 2),
            # pass-through from AI analysis
            "recommendation": ai_analysis.get("recommendation", "HOLD"),
            "confidence": ai_analysis.get("confidence", 50),
            "sentiment": ai_analysis.get("sentiment_label", "neutral"),
            "reasoning": ai_analysis.get("reasoning", ""),
            "risk_factors": ai_analysis.get("risk_factors", []),
            "events": ai_analysis.get("events_detected", []),
            "event_impact": ai_analysis.get("event_impact", ""),
            "lstm_blind_spots": ai_analysis.get("lstm_blind_spots", ""),
            "thesis_insight": ai_analysis.get("thesis_insight", ""),
        }
