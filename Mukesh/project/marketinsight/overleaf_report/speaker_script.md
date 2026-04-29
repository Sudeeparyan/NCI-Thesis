# MarketInsight — 7-Minute Presentation Speaker Script

> **Total Time: ~7 minutes | 8 Slides**
> Speak naturally and confidently. Have the Streamlit chatbot open for the live demo.

---

## Slide 1: Title (30 seconds)

**What to say:**

"Good morning/afternoon. My name is Sudeep, and today I'll be presenting MarketInsight — a hybrid AI system that combines LSTM neural networks with Retrieval-Augmented Generation to provide contextually aware stock market intelligence.

This project addresses a fundamental limitation in AI-based financial analysis — what I call 'regime blindness' — and proposes a novel architecture that prioritises real-world context over purely quantitative predictions.

Let me walk you through the problem, the methodology, and the results."

---

## Slide 2: Problem & Motivation (60 seconds)

**What to say:**

"So what is the problem? Traditional LSTM models for stock prediction are trained on historical price data. They work reasonably well during normal market conditions — but they fail catastrophically during regime changes.

Consider a geopolitical crisis, a pandemic, or an unexpected policy shift. The LSTM has no awareness of these events. It sees the recent upward trend and predicts continuation, when in reality the market is about to crash.

Existing tools also treat sentiment analysis and price forecasting as completely separate tasks. There's no integration.

Our research question is: Can a hybrid LSTM-RAG architecture that integrates real-time news sentiment provide more robust recommendations than time-series forecasting alone?

Our solution is a RAG-first architecture. The RAG agent — powered by Google Gemini — acts as the primary decision-maker. The LSTM prediction is just one signal among many. When the news sentiment conflicts with the quantitative signal, the agent overrides the LSTM. This is the key innovation."

---

## Slide 3: Methodology & Architecture (60 seconds)

**What to say:**

"Let me walk you through the four models in the system.

First, the two traditional ML models for sentiment classification. SVM with TF-IDF features — chosen because linear SVMs are extremely efficient on high-dimensional sparse text data. We use 10,000 TF-IDF features with unigrams through trigrams, and hyperparameter C is tuned via 5-fold stratified cross-validation.

Second, Random Forest — an ensemble method that gives us interpretability through feature importance analysis. We ran a 72-combination grid search.

For deep learning, we have a BiLSTM with two Conv1D layers feeding into a 2-layer bidirectional LSTM. The Conv1D layers capture local n-gram patterns, while the BiLSTM captures sequential context. We use AdamW optimiser, label smoothing, and early stopping.

For price forecasting, a 3-layer stacked LSTM with decreasing hidden dimensions — 128, 64, 32 — takes a 60-day lookback window of 8 technical indicators: Close, Volume, three moving averages, RSI, MACD, and volatility.

Finally, the RAG agent sits on top. It retrieves live market data via Yahoo Finance, applies the trained SVM for sentiment scoring, and uses Gemini to synthesise everything into a contextual recommendation."

---

## Slide 4: Data & EDA (50 seconds)

**What to say:**

"For data, we use two sources. The Financial PhraseBank from Malo et al. — 2,264 sentences with 100% annotator agreement — is the gold standard for financial sentiment classification. The class distribution is imbalanced: nearly 60% neutral, 28% positive, and only 12.6% negative. We handle this with balanced class weights.

For stock data, we downloaded 5 years of daily OHLCV data for five major tech stocks via yfinance. NVDA is our primary ticker — and it's a deliberately challenging choice with 51.6% annualised volatility and an 18x price increase over the period.

The EDA on the left shows the sentiment class distribution. On the right, you can see the normalised price trends — note how NVDA dramatically outperforms the other tickers, which creates a difficult prediction target for the LSTM."

---

## Slide 5: Results & Model Comparison (75 seconds)

**What to say:**

"Now the results. Starting with sentiment classification — SVM achieves the best performance at 93.16% accuracy and 0.931 F1-score. This outperforms both Random Forest at 87.64% and BiLSTM at 86.31%.

This might seem counterintuitive — why does the simplest model win? The answer is dataset size. With only 2,264 sentences, the BiLSTM doesn't have enough data to learn its millions of parameters effectively. The SVM's high-dimensional TF-IDF features with trigrams already capture the discriminative financial vocabulary very well.

SVM is also the fastest at 0.044 milliseconds per inference — making it ideal for the real-time RAG pipeline.

Looking at the confusion matrices, all models achieve over 94% recall on the neutral class, but struggle most with negative sentiment — this makes sense given the class imbalance and the semantic ambiguity between hedging language and truly negative statements.

The ROC curves confirm strong discrimination across all classes, with SVM achieving the highest AUC.

For the LSTM price forecaster — MAE is $20.41 with an 11% MAPE. The R-squared is negative at minus 7.76. This sounds bad, but context is critical: the test set captures NVDA's most volatile recent period with AI-driven valuation surges. A negative R-squared during regime changes is actually expected — and it's exactly why we need the RAG override."

---

## Slide 6: Deep Learning Analysis (40 seconds)

**What to say:**

"Here we see the deep learning analysis in detail. The learning curves on the left show proper convergence — the BiLSTM accuracy curves plateau around epoch 30, and the validation loss stabilises, confirming our early stopping mechanism worked correctly.

The LSTM prediction plot on the right shows the model tracks the general trend but consistently underpredicts during the rapid price appreciation phase — this is the mean-reverting bias from MinMax scaling.

The scatter plot shows reasonable correlation along the diagonal, and the error distribution is approximately normal with a positive bias. The latency comparison confirms SVM's dominance in inference speed."

---

## Slide 7: RAG Chatbot Demo (60 seconds)

**What to say:**

"This is the core innovation. The RAG pipeline works in five steps:

The user asks a question like 'Should I buy NVIDIA?' The system retrieves live data from Yahoo Finance — current price, P/E ratio, 52-week range, analyst recommendations, and breaking news headlines. The LSTM generates a price prediction signal. The SVM scores each news headline for sentiment. And finally, the Gemini-powered RAG agent synthesises everything.

Here's the critical part — the two case studies. In Case 1, during normal market conditions, the LSTM says bullish, news sentiment is positive, analysts agree — the agent gives a confident buy recommendation.

But in Case 2, during a regime change — say a geopolitical crisis — the LSTM still says bullish because it only sees recent price momentum. But the news headlines are negative. The RAG agent detects this conflict and overrides the LSTM, warning the user about contextual risk. This is how we solve regime blindness.

*[If time permits: Open Streamlit and demo a live query]*"

---

## Slide 8: Conclusions & Future Work (60 seconds)

**What to say:**

"To conclude — three key findings. First, SVM with TF-IDF achieves state-of-the-art 93% accuracy on financial sentiment, confirming that linear models remain highly competitive on small, curated datasets. This is an important lesson — model complexity should match dataset scale. With only 2,264 sentences, the BiLSTM's higher parameter count becomes a liability, not an asset. The TF-IDF trigrams like 'operating profit increased' are near-deterministic class indicators that the SVM captures directly.

Second, LSTM captures price trends but struggles during volatile periods — a known limitation validated by Fischer and Krauss. The negative R-squared during NVDA's AI-driven valuation surge directly motivates our hybrid approach.

Third, the RAG-first architecture addresses regime blindness through what I call 'epistemic override' — when news sentiment contradicts the LSTM's prediction, the agent prioritises real-world context over historical extrapolation.

Key limitations include: dataset scale constraining deep learning, single-ticker training, word-level tokenisation missing subword morphology, the RAG evaluation gap — we cannot benchmark AI investment advice against ground truth — temporal data leakage risk in the sentiment split, and sequential query latency.

For future work, we propose: FinBERT for 95%+ sentiment accuracy via transfer learning, multi-ticker generalisation with sector-specific embeddings, an agentic backtesting framework for quantitative RAG evaluation, SHAP explainability for EU AI Act compliance, and production deployment with Docker and MLflow.

Thank you — I'm happy to take any questions."

---

## Tips for Recording

1. **Record at 720p or 1080p** with screen share + webcam overlay
2. **Have Streamlit running** in a browser tab for the demo section
3. **Practice once** — aim for ~7 minutes, don't rush
4. **Speak to the camera**, not the slides
5. **Pause briefly** between sections for clarity
