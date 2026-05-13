_archive/
=========
This folder contains files that have been moved out of the main project
tree to keep the workspace tidy. Nothing here has been deleted — it's all
preserved exactly as it was.

Contents
--------

Example/
  The Google financial-advisor sample project used as a reference/template
  during development.  It is NOT part of the main MarketInsight thesis code.
  Kept here for reference only.

  Subfolders:
    Example/financial-advisor/         — Google ADK financial-advisor demo
    Example/Sudeep_final_CA/           — CA submission materials (presentation,
                                         PDF report, LaTeX source, earlier
                                         notebook version market_insight.ipynb,
                                         figures, stock CSV data)

Note on __pycache__ directories
--------------------------------
Python auto-generates __pycache__/ folders whenever .py files are imported
or compiled.  They are already excluded from git via .gitignore and can be
safely deleted at any time with:

    find . -type d -name "__pycache__" -exec rm -rf {} +

They could not be removed automatically because the files were marked
read-only by the Windows filesystem at the time of cleanup.

Active project files (NOT in _archive)
---------------------------------------
project/         — Main MarketInsight Streamlit app + all source files
  app.py                — Main LLM-first dashboard (streamlit run app.py)
  phase1_lstm.py        — Phase 1: XGBoost-only dashboard
  phase2_ai.py          — Phase 2: Gemini AI-only dashboard
  phase3_hybrid.py      — Phase 3: Hybrid comparison dashboard
  market_agent.py       — LLM-first Gemini agent with tool calling
  hybrid_engine.py      — Dynamic XGBoost + AI weighting engine
  lstm_predictor.py     — XGBoost predictor (backwards-compat LSTM alias)
  data_fetcher.py       — Yahoo Finance data helpers
  technical_indicators.py — Technical analysis (MA, RSI, MACD, BB, ATR)
  notebooks/            — Jupyter notebooks for all 3 phases + E2E run

notes/           — Implementation notes, documentation, ideas
research papers/ — Reference papers used in the thesis
