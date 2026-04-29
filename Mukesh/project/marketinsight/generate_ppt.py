#!/usr/bin/env python3
"""
Generate MarketInsight PowerPoint Presentation
"""
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pathlib import Path
import os

# ── Paths ──
BASE = Path(__file__).parent
OUT = BASE / "outputs"
PPT_OUT = BASE / "overleaf_report" / "MarketInsight_Presentation.pptx"

# ── Colour Palette ──
DARK_BG    = RGBColor(0x0F, 0x17, 0x2A)   # Deep navy
ACCENT1    = RGBColor(0x00, 0xD2, 0xFF)    # Cyan
ACCENT2    = RGBColor(0x7C, 0x3A, 0xED)    # Purple
ACCENT3    = RGBColor(0x10, 0xB9, 0x81)    # Green
WHITE      = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT_GRAY = RGBColor(0xA0, 0xAE, 0xC0)
GOLD       = RGBColor(0xFF, 0xD7, 0x00)

prs = Presentation()
prs.slide_width  = Inches(13.333)
prs.slide_height = Inches(7.5)
W = prs.slide_width
H = prs.slide_height

def add_bg(slide, color=DARK_BG):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color

def add_shape_rect(slide, left, top, width, height, color, alpha=None):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    if alpha is not None:
        from lxml import etree
        solidFill = shape.fill._fill
        srgb = solidFill.find('.//{http://schemas.openxmlformats.org/drawingml/2006/main}srgbClr')
        if srgb is not None:
            nsmap = {'a': 'http://schemas.openxmlformats.org/drawingml/2006/main'}
            alpha_elem = etree.SubElement(srgb, '{http://schemas.openxmlformats.org/drawingml/2006/main}alpha')
            alpha_elem.set('val', str(int(alpha * 1000)))
    return shape

def add_text_box(slide, left, top, width, height, text, font_size=18,
                 color=WHITE, bold=False, alignment=PP_ALIGN.LEFT, font_name="Calibri"):
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(font_size)
    p.font.color.rgb = color
    p.font.bold = bold
    p.font.name = font_name
    p.alignment = alignment
    return txBox

def add_bullet_frame(slide, left, top, width, height, items, font_size=16,
                     color=WHITE, spacing=Pt(8)):
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.text = item
        p.font.size = Pt(font_size)
        p.font.color.rgb = color
        p.font.name = "Calibri"
        p.space_after = spacing
        p.level = 0
    return txBox

def add_accent_line(slide, left, top, width, color=ACCENT1):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, Pt(4))
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    return shape

def safe_add_image(slide, img_path, left, top, width=None, height=None):
    if os.path.exists(img_path):
        slide.shapes.add_picture(str(img_path), left, top, width, height)
        return True
    return False

# ═══════════════════════════════════════════════════════════════════════════════
# SLIDE 1: TITLE
# ═══════════════════════════════════════════════════════════════════════════════
slide = prs.slides.add_slide(prs.slide_layouts[6])  # Blank
add_bg(slide)

# Accent decoration
add_shape_rect(slide, Inches(0), Inches(0), Inches(0.15), H, ACCENT1)
add_shape_rect(slide, Inches(0), Inches(3.2), W, Pt(2), ACCENT1)

add_text_box(slide, Inches(1), Inches(1.0), Inches(11), Inches(1.2),
             "📈 MarketInsight", font_size=48, color=ACCENT1, bold=True)
add_text_box(slide, Inches(1), Inches(2.0), Inches(11), Inches(1.0),
             "A Hybrid LSTM-RAG Architecture for Contextually Aware\nStock Market Intelligence",
             font_size=26, color=WHITE, bold=False)

add_text_box(slide, Inches(1), Inches(3.8), Inches(11), Inches(0.5),
             "Sudeep  |  MSc in Artificial Intelligence 2026  |  National College of Ireland",
             font_size=18, color=LIGHT_GRAY)
add_text_box(slide, Inches(1), Inches(4.5), Inches(11), Inches(0.5),
             "Machine Learning Project (H9MLAI)  •  Lecturers: Furqan Rustam, Jaswinder Singh",
             font_size=14, color=LIGHT_GRAY)

add_text_box(slide, Inches(1), Inches(5.5), Inches(11), Inches(0.5),
             "SVM  •  Random Forest  •  BiLSTM  •  LSTM  •  RAG (Gemini)  •  Streamlit",
             font_size=16, color=ACCENT2, bold=True)

# ═══════════════════════════════════════════════════════════════════════════════
# SLIDE 2: PROBLEM & MOTIVATION
# ═══════════════════════════════════════════════════════════════════════════════
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_shape_rect(slide, Inches(0), Inches(0), Inches(0.15), H, ACCENT2)

add_text_box(slide, Inches(0.8), Inches(0.4), Inches(12), Inches(0.7),
             "Problem & Motivation", font_size=36, color=ACCENT1, bold=True)
add_accent_line(slide, Inches(0.8), Inches(1.1), Inches(4), ACCENT2)

# Left column
add_text_box(slide, Inches(0.8), Inches(1.5), Inches(5.5), Inches(0.5),
             "The Problem: Regime Blindness", font_size=22, color=GOLD, bold=True)
add_bullet_frame(slide, Inches(0.8), Inches(2.2), Inches(5.5), Inches(3.5), [
    "• LSTM models trained on historical prices fail during market regime changes",
    "• Geopolitical events, pandemics, policy shifts → catastrophic predictions",
    "• No awareness of real-world context in pure time-series approaches",
    "• Existing tools treat sentiment & forecasting as isolated tasks",
], font_size=15, color=WHITE)

# Right column
add_text_box(slide, Inches(7), Inches(1.5), Inches(5.5), Inches(0.5),
             "Our Solution: RAG-First Hybrid", font_size=22, color=ACCENT3, bold=True)
add_bullet_frame(slide, Inches(7), Inches(2.2), Inches(5.5), Inches(3.5), [
    "• RAG agent as primary decision-maker",
    "• LSTM prediction treated as one signal among many",
    "• Real-time news sentiment overrides misleading quantitative signals",
    "• Conversational Streamlit interface for user queries",
], font_size=15, color=WHITE)

# Research Question
add_shape_rect(slide, Inches(0.8), Inches(5.5), Inches(11.5), Inches(1.5),
               RGBColor(0x1A, 0x25, 0x3C))
add_text_box(slide, Inches(1.2), Inches(5.55), Inches(0.8), Inches(0.4),
             "RQ:", font_size=16, color=ACCENT1, bold=True)
add_text_box(slide, Inches(1.2), Inches(5.95), Inches(10.8), Inches(1.0),
             "Can a hybrid LSTM-RAG architecture that integrates real-time financial news sentiment "
             "analysis provide more robust and contextually aware stock investment recommendations "
             "than traditional time-series forecasting alone?",
             font_size=15, color=LIGHT_GRAY)

# ═══════════════════════════════════════════════════════════════════════════════
# SLIDE 3: METHODOLOGY & ARCHITECTURE
# ═══════════════════════════════════════════════════════════════════════════════
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_shape_rect(slide, Inches(0), Inches(0), Inches(0.15), H, ACCENT3)

add_text_box(slide, Inches(0.8), Inches(0.4), Inches(12), Inches(0.7),
             "Methodology & Architecture", font_size=36, color=ACCENT1, bold=True)
add_accent_line(slide, Inches(0.8), Inches(1.1), Inches(4), ACCENT3)

# Model boxes
models = [
    ("SVM (LinearSVC)", "Traditional ML\n• TF-IDF (10K features, 1-3 grams)\n• GridSearchCV (C tuning)\n• Balanced class weights\n• Calibrated probabilities", ACCENT1),
    ("Random Forest", "Traditional ML\n• 72-combo grid search\n• 5-fold Stratified CV\n• Feature importance\n• Balanced subsample", ACCENT2),
    ("BiLSTM", "Deep Learning\n• Conv1D → BiLSTM (2-layer)\n• AdamW + LR scheduling\n• Label smoothing (0.1)\n• Early stopping (p=15)", ACCENT3),
    ("LSTM Price", "Deep Learning\n• 3-layer stacked (128→64→32)\n• 60-day lookback window\n• 8 technical indicators\n• MSE loss + Adam", GOLD),
]

for i, (title, desc, color) in enumerate(models):
    left = Inches(0.8 + i * 3.1)
    # Card background
    add_shape_rect(slide, left, Inches(1.5), Inches(2.9), Inches(3.5),
                   RGBColor(0x1A, 0x25, 0x3C))
    # Header bar
    add_shape_rect(slide, left, Inches(1.5), Inches(2.9), Pt(4), color)
    add_text_box(slide, left + Inches(0.15), Inches(1.65), Inches(2.6), Inches(0.5),
                 title, font_size=17, color=color, bold=True)
    add_text_box(slide, left + Inches(0.15), Inches(2.2), Inches(2.6), Inches(2.6),
                 desc, font_size=12, color=LIGHT_GRAY)

# RAG row
add_shape_rect(slide, Inches(0.8), Inches(5.3), Inches(11.5), Inches(1.8),
               RGBColor(0x1A, 0x25, 0x3C))
add_shape_rect(slide, Inches(0.8), Inches(5.3), Inches(11.5), Pt(4), ACCENT1)
add_text_box(slide, Inches(1.2), Inches(5.5), Inches(3), Inches(0.5),
             "RAG Agent (Gemini + yfinance)", font_size=18, color=ACCENT1, bold=True)
add_text_box(slide, Inches(1.2), Inches(6.0), Inches(10.5), Inches(0.9),
             "Primary Decision-Maker  →  Retrieves live stock data, analyst recommendations, news via Yahoo Finance API  →  "
             "Applies SVM for headline sentiment scoring  →  Uses Gemini to synthesise contextually aware recommendations  →  "
             "Overrides LSTM during detected regime changes",
             font_size=13, color=LIGHT_GRAY)

# ═══════════════════════════════════════════════════════════════════════════════
# SLIDE 4: DATA & EDA
# ═══════════════════════════════════════════════════════════════════════════════
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_shape_rect(slide, Inches(0), Inches(0), Inches(0.15), H, GOLD)

add_text_box(slide, Inches(0.8), Inches(0.4), Inches(12), Inches(0.7),
             "Data & Exploratory Analysis", font_size=36, color=ACCENT1, bold=True)
add_accent_line(slide, Inches(0.8), Inches(1.1), Inches(4), GOLD)

# Data summary boxes
add_shape_rect(slide, Inches(0.8), Inches(1.4), Inches(5.5), Inches(1.5),
               RGBColor(0x1A, 0x25, 0x3C))
add_text_box(slide, Inches(1.0), Inches(1.5), Inches(5), Inches(0.4),
             "Financial PhraseBank (Sentiment)", font_size=16, color=ACCENT1, bold=True)
add_text_box(slide, Inches(1.0), Inches(1.95), Inches(5), Inches(0.8),
             "2,264 sentences  •  3 classes (Pos/Neu/Neg)\n"
             "100% annotator agreement  •  80/20 stratified split\n"
             "Imbalanced: Neutral 59.4% | Positive 28.0% | Negative 12.6%",
             font_size=13, color=LIGHT_GRAY)

add_shape_rect(slide, Inches(7), Inches(1.4), Inches(5.5), Inches(1.5),
               RGBColor(0x1A, 0x25, 0x3C))
add_text_box(slide, Inches(7.2), Inches(1.5), Inches(5), Inches(0.4),
             "Stock Prices (yfinance)", font_size=16, color=ACCENT1, bold=True)
add_text_box(slide, Inches(7.2), Inches(1.95), Inches(5), Inches(0.8),
             "5 tickers: NVDA, AAPL, MSFT, GOOGL, AMZN\n"
             "5 years daily OHLCV  •  ~1,255 records each\n"
             "NVDA primary: 51.6% ann. volatility, $11→$207 range",
             font_size=13, color=LIGHT_GRAY)

# EDA images
safe_add_image(slide, str(OUT / "eda_sentiment_dist.png"),
               Inches(0.5), Inches(3.2), width=Inches(6), height=Inches(3.6))
safe_add_image(slide, str(OUT / "eda_price_trends.png"),
               Inches(6.7), Inches(3.2), width=Inches(6.2), height=Inches(3.6))

# ═══════════════════════════════════════════════════════════════════════════════
# SLIDE 5: RESULTS & COMPARISON
# ═══════════════════════════════════════════════════════════════════════════════
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_shape_rect(slide, Inches(0), Inches(0), Inches(0.15), H, ACCENT1)

add_text_box(slide, Inches(0.8), Inches(0.3), Inches(12), Inches(0.7),
             "Results & Model Comparison", font_size=36, color=ACCENT1, bold=True)
add_accent_line(slide, Inches(0.8), Inches(1.0), Inches(4), ACCENT1)

# Results table
table_data = [
    ["Model", "Accuracy", "F1-Score", "Precision", "Latency"],
    ["SVM 🏆", "93.16%", "0.931", "0.931", "0.044 ms"],
    ["Random Forest", "87.64%", "0.873", "0.873", "1.181 ms"],
    ["BiLSTM", "86.31%", "0.860", "0.862", "0.716 ms"],
]

tbl_shape = slide.shapes.add_table(len(table_data), 5,
    Inches(0.5), Inches(1.2), Inches(6), Inches(2.0))
tbl = tbl_shape.table

for row_idx, row_data in enumerate(table_data):
    for col_idx, val in enumerate(row_data):
        cell = tbl.cell(row_idx, col_idx)
        cell.text = val
        for paragraph in cell.text_frame.paragraphs:
            paragraph.font.size = Pt(13)
            paragraph.font.name = "Calibri"
            if row_idx == 0:
                paragraph.font.bold = True
                paragraph.font.color.rgb = WHITE
            elif row_idx == 1:
                paragraph.font.color.rgb = ACCENT3
                paragraph.font.bold = True
            else:
                paragraph.font.color.rgb = LIGHT_GRAY
        # Cell fill
        cell_fill = cell.fill
        cell_fill.solid()
        if row_idx == 0:
            cell_fill.fore_color.rgb = RGBColor(0x1E, 0x30, 0x50)
        else:
            cell_fill.fore_color.rgb = RGBColor(0x14, 0x1E, 0x33)

# LSTM box
add_shape_rect(slide, Inches(0.5), Inches(3.4), Inches(6), Inches(1.0),
               RGBColor(0x1A, 0x25, 0x3C))
add_text_box(slide, Inches(0.7), Inches(3.45), Inches(5.5), Inches(0.3),
             "LSTM Price Forecaster (NVDA)", font_size=15, color=GOLD, bold=True)
add_text_box(slide, Inches(0.7), Inches(3.8), Inches(5.5), Inches(0.5),
             "MAE: $20.41  |  RMSE: $21.73  |  R²: -7.76  |  MAPE: 11.02%\n"
             "→ Negative R² expected for volatile NVDA: motivates RAG override",
             font_size=12, color=LIGHT_GRAY)

# Images
safe_add_image(slide, str(OUT / "model_comparison.png"),
               Inches(7), Inches(1.1), width=Inches(5.8), height=Inches(3.3))
safe_add_image(slide, str(OUT / "confusion_matrices.png"),
               Inches(0.5), Inches(4.6), width=Inches(6.3), height=Inches(2.7))
safe_add_image(slide, str(OUT / "roc_curves.png"),
               Inches(7), Inches(4.6), width=Inches(5.8), height=Inches(2.7))

# ═══════════════════════════════════════════════════════════════════════════════
# SLIDE 6: DEEP LEARNING ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_shape_rect(slide, Inches(0), Inches(0), Inches(0.15), H, ACCENT2)

add_text_box(slide, Inches(0.8), Inches(0.3), Inches(12), Inches(0.7),
             "Deep Learning Analysis & LSTM Forecasting", font_size=34, color=ACCENT1, bold=True)
add_accent_line(slide, Inches(0.8), Inches(1.0), Inches(5), ACCENT2)

# Learning curves and LSTM prediction
safe_add_image(slide, str(OUT / "learning_curves.png"),
               Inches(0.3), Inches(1.2), width=Inches(6.5), height=Inches(4.0))
safe_add_image(slide, str(OUT / "lstm_prediction.png"),
               Inches(6.8), Inches(1.2), width=Inches(6.2), height=Inches(4.0))

# Error analysis row
safe_add_image(slide, str(OUT / "lstm_scatter.png"),
               Inches(0.3), Inches(5.3), width=Inches(3.5), height=Inches(2.0))
safe_add_image(slide, str(OUT / "lstm_error_dist.png"),
               Inches(4.0), Inches(5.3), width=Inches(4.5), height=Inches(2.0))
safe_add_image(slide, str(OUT / "latency.png"),
               Inches(8.8), Inches(5.3), width=Inches(4.2), height=Inches(2.0))

# ═══════════════════════════════════════════════════════════════════════════════
# SLIDE 7: RAG CHATBOT DEMO
# ═══════════════════════════════════════════════════════════════════════════════
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_shape_rect(slide, Inches(0), Inches(0), Inches(0.15), H, ACCENT3)

add_text_box(slide, Inches(0.8), Inches(0.4), Inches(12), Inches(0.7),
             "RAG Chatbot: Hybrid Decision Architecture", font_size=36, color=ACCENT1, bold=True)
add_accent_line(slide, Inches(0.8), Inches(1.1), Inches(5), ACCENT3)

# Flow diagram as text boxes
flow_steps = [
    ("1. User Query", "\"Should I buy NVIDIA?\"", ACCENT1),
    ("2. Data Retrieval", "yfinance: price, P/E,\n52-week, analyst recs, news", ACCENT2),
    ("3. LSTM Signal", "Current → Predicted\nTrend + RSI analysis", GOLD),
    ("4. SVM Sentiment", "News headlines scored\nPos/Neg/Neutral counts", ACCENT3),
    ("5. RAG Synthesis", "Gemini merges all signals\n→ Contextual recommendation", RGBColor(0xFF, 0x63, 0x47)),
]

for i, (title, desc, color) in enumerate(flow_steps):
    left = Inches(0.4 + i * 2.55)
    add_shape_rect(slide, left, Inches(1.5), Inches(2.35), Inches(2.2),
                   RGBColor(0x1A, 0x25, 0x3C))
    add_shape_rect(slide, left, Inches(1.5), Inches(2.35), Pt(4), color)
    add_text_box(slide, left + Inches(0.1), Inches(1.65), Inches(2.15), Inches(0.4),
                 title, font_size=14, color=color, bold=True)
    add_text_box(slide, left + Inches(0.1), Inches(2.15), Inches(2.15), Inches(1.3),
                 desc, font_size=11, color=LIGHT_GRAY)
    # Arrow
    if i < 4:
        add_text_box(slide, left + Inches(2.35), Inches(2.2), Inches(0.3), Inches(0.5),
                     "→", font_size=22, color=ACCENT1, bold=True)

# Case studies
add_shape_rect(slide, Inches(0.4), Inches(4.0), Inches(6), Inches(3.0),
               RGBColor(0x1A, 0x25, 0x3C))
add_text_box(slide, Inches(0.6), Inches(4.1), Inches(5.5), Inches(0.4),
             "✅ Case 1: Normal Market (Signals Aligned)", font_size=16, color=ACCENT3, bold=True)
add_text_box(slide, Inches(0.6), Inches(4.55), Inches(5.5), Inches(2.0),
             "• LSTM predicts bullish trend (+2.3%)\n"
             "• News sentiment: POSITIVE (4/5 headlines)\n"
             "• Analyst consensus: Strong Buy\n"
             "→ Agent: CONFIDENT BUY recommendation\n"
             "→ Both quantitative and qualitative signals agree",
             font_size=13, color=LIGHT_GRAY)

add_shape_rect(slide, Inches(6.8), Inches(4.0), Inches(6), Inches(3.0),
               RGBColor(0x1A, 0x25, 0x3C))
add_text_box(slide, Inches(7.0), Inches(4.1), Inches(5.5), Inches(0.4),
             "⚠️ Case 2: Regime Change (Conflict Detected)", font_size=16, color=GOLD, bold=True)
add_text_box(slide, Inches(7.0), Inches(4.55), Inches(5.5), Inches(2.0),
             "• LSTM predicts bullish (based on price momentum)\n"
             "• News sentiment: NEGATIVE (geopolitical crisis)\n"
             "• RAG detects LSTM-Sentiment conflict\n"
             "→ Agent: CAUTION — overrides LSTM signal\n"
             "→ Prioritises real-world context over historical trend",
             font_size=13, color=LIGHT_GRAY)

# ═══════════════════════════════════════════════════════════════════════════════
# SLIDE 8: CONCLUSIONS & FUTURE WORK
# ═══════════════════════════════════════════════════════════════════════════════
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_shape_rect(slide, Inches(0), Inches(0), Inches(0.15), H, ACCENT1)

add_text_box(slide, Inches(0.8), Inches(0.4), Inches(12), Inches(0.7),
             "Conclusions & Future Work", font_size=36, color=ACCENT1, bold=True)
add_accent_line(slide, Inches(0.8), Inches(1.1), Inches(4), ACCENT1)

# Key findings
add_text_box(slide, Inches(0.8), Inches(1.5), Inches(5.5), Inches(0.5),
             "Key Findings", font_size=22, color=ACCENT3, bold=True)
add_bullet_frame(slide, Inches(0.8), Inches(2.1), Inches(5.5), Inches(3.0), [
    "• SVM achieves best sentiment accuracy: 93.16%",
    "• TF-IDF + linear models outperform deep learning on small datasets",
    "• LSTM captures price trends (MAPE 11%) but negative R²",
    "• RAG override mechanism addresses regime blindness",
    "• SVM fastest inference (0.044ms) → ideal for real-time RAG",
], font_size=14, color=WHITE)

# Limitations
add_text_box(slide, Inches(7), Inches(1.5), Inches(5.5), Inches(0.5),
             "Limitations", font_size=22, color=GOLD, bold=True)
add_bullet_frame(slide, Inches(7), Inches(2.1), Inches(5.5), Inches(2.0), [
    "• Small dataset (2,264 sentences) limits BiLSTM",
    "• LSTM trained on NVDA only — cross-sector untested",
    "• Word-level tokeniser (no subword/BPE)",
    "• RAG quality depends on Gemini's reasoning",
    "• Temporal data leakage risk in sentiment split",
    "• Sequential query processing — latency constraints",
], font_size=13, color=WHITE)

# Future work
add_text_box(slide, Inches(7), Inches(4.4), Inches(5.5), Inches(0.5),
             "Future Work", font_size=22, color=ACCENT2, bold=True)
add_bullet_frame(slide, Inches(7), Inches(5.0), Inches(5.5), Inches(2.0), [
    "• FinBERT / Transformer-based sentiment",
    "• Multi-step forecasting (5/30-day) + Attention",
    "• Agentic evaluation via backtesting framework",
    "• SHAP explainability for EU AI Act compliance",
    "• Docker + MLflow production deployment",
], font_size=13, color=WHITE)

# Thank you
add_shape_rect(slide, Inches(0.8), Inches(5.5), Inches(5.5), Inches(1.5),
               RGBColor(0x1A, 0x25, 0x3C))
add_text_box(slide, Inches(1.0), Inches(5.7), Inches(5), Inches(0.5),
             "Thank You — Questions?", font_size=24, color=ACCENT1, bold=True)
add_text_box(slide, Inches(1.0), Inches(6.3), Inches(5), Inches(0.5),
             "Sudeep | MSc AI 2026 | National College of Ireland",
             font_size=14, color=LIGHT_GRAY)

# ═══════════════════════════════════════════════════════════════════════════════
# SAVE
# ═══════════════════════════════════════════════════════════════════════════════
prs.save(str(PPT_OUT))
print(f"[OK] Presentation saved: {PPT_OUT}")
print(f"     Slides: {len(prs.slides)}")
