# Project Description: MarketInsight — AI-Powered Stock Market Intelligence Chatbot

## Motivation & Overview

MarketInsight is a dynamic, distributed web-based application designed to provide real-time stock market data, AI-powered conversational market insights, and short-term stock price trend analysis. As the stock market becomes increasingly complex, analyzing financial data and market trends is a daily challenge for regular investors. The primary motivation behind this application is to eliminate the complexity of stock market research, empowering users to make confident, data-backed investment decisions without needing to manually decode dense financial reports.

The system addresses a critical limitation in existing ML-based stock analysis tools: **regime blindness**. Traditional time-series models (e.g., LSTM) trained solely on historical price data fail catastrophically during market regime changes—such as geopolitical events, wars, pandemics, or sudden policy shifts—because they have no awareness of real-world context. MarketInsight solves this by implementing a **RAG-first, LSTM-as-signal hybrid architecture** where real-time news sentiment overrides misleading quantitative predictions during volatile periods.

## Research Question

Can a hybrid LSTM-RAG architecture that integrates real-time financial news sentiment analysis provide more robust and contextually aware stock investment recommendations than traditional time-series forecasting alone?

## Core Features & AI Architecture

MarketInsight saves users time and effort by allowing them to ask questions in plain English through a chat interface, retrieving real-time stock prices, historical data, financial statements, and company information. The core AI architecture utilizes a hybrid approach to provide both insights and predictions:

### Machine Learning Models (Traditional ML — Sentiment Classification)
- **Support Vector Machine (SVM):** Trained on financial news headlines from the FNSPID dataset to classify sentiment as positive, negative, or neutral. SVM is selected for its strong performance on high-dimensional text data with clear margin separation.
- **Random Forest Classifier:** An ensemble method trained on the same news sentiment task, providing robustness through bagged decision trees and enabling feature importance analysis for interpretability.

### Deep Learning Model (Time-Series Forecasting)
- **LSTM (Long Short-Term Memory) Neural Network:** Trained on historical stock price data (Open, High, Low, Close, Volume) to capture temporal dependencies and forecast short-term numerical price trends. The LSTM's gated architecture is specifically designed for sequential data with long-range dependencies.

### Pretrained AI & RAG Architecture (Contextual Intelligence)
- **Retrieval-Augmented Generation (RAG):** A pretrained AI agent powered by Google Gemini will utilize RAG to fetch live data and perform sentiment analysis on breaking financial news and analyst recommendations via the Yahoo Finance API. This agent synthesizes LSTM predictions, live sentiment analysis, fundamental data, and news context to deliver intelligent, grounded conversational responses.

### Hybrid Decision Architecture
The RAG agent acts as the **primary decision-maker**, treating the LSTM output as one signal among many. During normal market conditions, LSTM trends and sentiment align. During regime changes (e.g., geopolitical crises), the RAG agent overrides misleading LSTM signals by detecting negative news sentiment and contextual risk factors, ensuring robust recommendations.

## Technology Stack

The interactive web application will be built using **Streamlit** for the frontend (providing a rapid-prototyping chat interface) and **Python** for the backend ML pipeline. All ML models (SVM, Random Forest, LSTM) are implemented using **scikit-learn** and **TensorFlow/Keras**. The RAG agent uses the **Google Generative AI (Gemini)** API. Live financial data is fetched via the **yfinance** library (no API key required). This stack ensures secure, fast, and scalable chat session management.

## Datasets & References

To rigorously train and evaluate the predictive machine learning models, the system will utilize the following datasets:

- **Financial PhraseBank (Malo et al., 2014):** The gold-standard benchmark for financial sentiment analysis, containing ~4,845 financial news sentences labeled as positive, neutral, or negative by expert annotators. The `sentences_allagree` subset (~2,264 sentences) uses only labels with 100% annotator agreement, ensuring maximum label quality. Auto-downloaded from HuggingFace — no manual download required. (Link: https://huggingface.co/datasets/takala/financial_phrasebank)
- **Historical Stock Price Data (via yfinance):** 5-year daily OHLCV (Open, High, Low, Close, Volume) data for major equities (NVDA, AAPL, MSFT, GOOGL, AMZN) downloaded programmatically via the free `yfinance` Python library. No API key required.
- **Yahoo Finance (Live via yfinance):** Real-time stock prices, company info, analyst recommendations, and breaking news headlines for the RAG agent's live contextual analysis.

## Evaluation Strategy

- **Sentiment Classification (SVM, RF):** Precision, Recall, F1-Score, AUC-ROC, Confusion Matrix
- **LSTM Forecasting:** MAE, RMSE, learning curves, loss curves, training dynamics
- **RAG Agent:** Qualitative evaluation via case studies (e.g., recommendation quality during market crash vs. bull market scenarios)
- **Computational Efficiency:** Inference latency, model size, training time comparisons
