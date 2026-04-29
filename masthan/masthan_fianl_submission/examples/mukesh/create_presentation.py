"""
Generate Professional PowerPoint Presentation
Personal AI Assistant: Intent Classification and Response Generation
Mukesh Mukkara - x24226432 - NCI
"""

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
import os

# === Configuration ===
FIGURES_DIR = os.path.join(os.path.dirname(__file__), "results", "figures")
OUTPUT_FILE = os.path.join(os.path.dirname(__file__), "Personal_AI_Assistant_Presentation.pptx")

# === Color Palette (Professional Dark Blue Theme) ===
BG_DARK      = RGBColor(0x0B, 0x0E, 0x17)   # Near-black background
BG_CARD      = RGBColor(0x12, 0x17, 0x26)   # Card background
ACCENT_BLUE  = RGBColor(0x3B, 0x82, 0xF6)   # Primary blue
ACCENT_CYAN  = RGBColor(0x06, 0xB6, 0xD4)   # Accent cyan
ACCENT_GREEN = RGBColor(0x10, 0xB9, 0x81)   # Success green
ACCENT_AMBER = RGBColor(0xF5, 0x9E, 0x0B)   # Warning amber
ACCENT_RED   = RGBColor(0xEF, 0x44, 0x44)   # Alert red
TEXT_WHITE    = RGBColor(0xFF, 0xFF, 0xFF)   # White text
TEXT_GRAY     = RGBColor(0x9C, 0xA3, 0xAF)   # Gray text
TEXT_LIGHT    = RGBColor(0xD1, 0xD5, 0xDB)   # Light gray text
GRADIENT_START = RGBColor(0x1E, 0x3A, 0x5F) # Gradient start
GRADIENT_END   = RGBColor(0x0B, 0x0E, 0x17) # Gradient end

# Slide dimensions (widescreen 16:9)
SLIDE_WIDTH = Inches(13.333)
SLIDE_HEIGHT = Inches(7.5)

def add_dark_background(slide):
    """Add a professional dark background to a slide."""
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = BG_DARK

def add_accent_bar(slide, left=0, top=0, width=None, height=Inches(0.06), color=ACCENT_BLUE):
    """Add a thin accent bar at the top of the slide."""
    if width is None:
        width = SLIDE_WIDTH
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    return shape

def add_section_number(slide, number, left=Inches(0.6), top=Inches(0.5)):
    """Add a styled section number circle."""
    size = Inches(0.65)
    shape = slide.shapes.add_shape(MSO_SHAPE.OVAL, left, top, size, size)
    shape.fill.solid()
    shape.fill.fore_color.rgb = ACCENT_BLUE
    shape.line.fill.background()
    tf = shape.text_frame
    tf.word_wrap = False
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = str(number)
    run.font.size = Pt(22)
    run.font.bold = True
    run.font.color.rgb = TEXT_WHITE

def add_title_text(slide, text, left=Inches(1.5), top=Inches(0.35), width=Inches(10), size=Pt(32)):
    """Add a slide title with consistent styling."""
    txBox = slide.shapes.add_textbox(left, top, width, Inches(0.8))
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = text
    run.font.size = size
    run.font.bold = True
    run.font.color.rgb = TEXT_WHITE
    return txBox

def add_subtitle_text(slide, text, left=Inches(1.5), top=Inches(1.0), width=Inches(10), size=Pt(16)):
    """Add subtitle text."""
    txBox = slide.shapes.add_textbox(left, top, width, Inches(0.5))
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = text
    run.font.size = size
    run.font.color.rgb = TEXT_GRAY
    return txBox

def add_bullet_points(slide, items, left=Inches(0.8), top=Inches(1.8), width=Inches(5.5), 
                       font_size=Pt(14), color=TEXT_LIGHT, spacing=Pt(8)):
    """Add bullet points to a slide."""
    txBox = slide.shapes.add_textbox(left, top, width, Inches(5))
    tf = txBox.text_frame
    tf.word_wrap = True
    
    for i, item in enumerate(items):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        
        p.space_after = spacing
        
        if isinstance(item, tuple):
            # (header, detail) format
            run = p.add_run()
            run.text = item[0]
            run.font.size = font_size
            run.font.bold = True
            run.font.color.rgb = ACCENT_CYAN
            
            if item[1]:
                run2 = p.add_run()
                run2.text = "  " + item[1]
                run2.font.size = Pt(13)
                run2.font.color.rgb = color
        else:
            run = p.add_run()
            run.text = "▸  " + item
            run.font.size = font_size
            run.font.color.rgb = color
    
    return txBox

def add_card(slide, left, top, width, height, title, content_lines, 
             title_color=ACCENT_BLUE, border_color=ACCENT_BLUE):
    """Add a styled card with title and content."""
    # Card background
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    card.fill.solid()
    card.fill.fore_color.rgb = BG_CARD
    card.line.color.rgb = border_color
    card.line.width = Pt(1.5)
    
    # Card title
    title_box = slide.shapes.add_textbox(left + Inches(0.2), top + Inches(0.15), 
                                          width - Inches(0.4), Inches(0.4))
    tf = title_box.text_frame
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = title
    run.font.size = Pt(16)
    run.font.bold = True
    run.font.color.rgb = title_color
    
    # Card content
    content_box = slide.shapes.add_textbox(left + Inches(0.2), top + Inches(0.55),
                                            width - Inches(0.4), height - Inches(0.7))
    tf = content_box.text_frame
    tf.word_wrap = True
    for i, line in enumerate(content_lines):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.space_after = Pt(4)
        run = p.add_run()
        run.text = line
        run.font.size = Pt(12)
        run.font.color.rgb = TEXT_LIGHT

def add_image_safe(slide, img_path, left, top, width=None, height=None):
    """Add image to slide if file exists."""
    if os.path.exists(img_path):
        kwargs = {"left": left, "top": top}
        if width:
            kwargs["width"] = width
        if height:
            kwargs["height"] = height
        slide.shapes.add_picture(img_path, **kwargs)
        return True
    else:
        print(f"WARNING: Image not found: {img_path}")
        return False

# =====================================================
# BUILD PRESENTATION
# =====================================================
prs = Presentation()
prs.slide_width = SLIDE_WIDTH
prs.slide_height = SLIDE_HEIGHT

# Use blank layout
blank_layout = prs.slide_layouts[6]  # Blank layout

# =====================================================
# SLIDE 1: TITLE SLIDE
# =====================================================
slide = prs.slides.add_slide(blank_layout)
add_dark_background(slide)

# Top accent bar
add_accent_bar(slide, height=Inches(0.08))

# Main title
txBox = slide.shapes.add_textbox(Inches(1), Inches(1.5), Inches(11), Inches(1.5))
tf = txBox.text_frame
tf.word_wrap = True
p = tf.paragraphs[0]
run = p.add_run()
run.text = "Personal AI Assistant"
run.font.size = Pt(48)
run.font.bold = True
run.font.color.rgb = TEXT_WHITE

p2 = tf.add_paragraph()
run2 = p2.add_run()
run2.text = "Intent Classification and Response Generation"
run2.font.size = Pt(28)
run2.font.color.rgb = ACCENT_CYAN

p3 = tf.add_paragraph()
run3 = p3.add_run()
run3.text = "for Banking Customer Support"
run3.font.size = Pt(28)
run3.font.color.rgb = ACCENT_CYAN

# Divider line
divider = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(1), Inches(4.2), Inches(3), Inches(0.04))
divider.fill.solid()
divider.fill.fore_color.rgb = ACCENT_BLUE
divider.line.fill.background()

# Student info
info_box = slide.shapes.add_textbox(Inches(1), Inches(4.5), Inches(6), Inches(2))
tf = info_box.text_frame
tf.word_wrap = True

lines = [
    ("Mukesh Mukkara", Pt(20), True, TEXT_WHITE),
    ("Student ID: x24226432", Pt(14), False, TEXT_GRAY),
    ("MSc in Artificial Intelligence (MSCAII)", Pt(14), False, TEXT_GRAY),
    ("H9MLAI: Machine Learning", Pt(14), False, TEXT_GRAY),
    ("National College of Ireland  |  April 2026", Pt(14), False, TEXT_GRAY),
]

for i, (text, size, bold, color) in enumerate(lines):
    if i == 0:
        p = tf.paragraphs[0]
    else:
        p = tf.add_paragraph()
    p.space_after = Pt(4)
    run = p.add_run()
    run.text = text
    run.font.size = size
    run.font.bold = bold
    run.font.color.rgb = color

# Right-side decorative elements
for i, (y_offset, clr) in enumerate([(Inches(1.5), ACCENT_BLUE), (Inches(3.0), ACCENT_CYAN), (Inches(4.5), ACCENT_GREEN)]):
    shape = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(10.5) + Inches(i*0.3), y_offset, Inches(1.2), Inches(1.2))
    shape.fill.solid()
    shape.fill.fore_color.rgb = clr
    shape.fill.fore_color.brightness = 0.7
    shape.line.fill.background()

# =====================================================
# SLIDE 2: PROBLEM & MOTIVATION
# =====================================================
slide = prs.slides.add_slide(blank_layout)
add_dark_background(slide)
add_accent_bar(slide)
add_section_number(slide, 1)
add_title_text(slide, "Problem & Motivation")
add_subtitle_text(slide, "Why banking intent classification matters")

# Left column - Problem
add_card(slide, Inches(0.5), Inches(1.8), Inches(5.8), Inches(2.5),
         "🎯 THE CHALLENGE",
         [
             "• AI assistants must understand what users are asking",
             "  before they can respond correctly",
             "• Banking queries have 77 fine-grained intents with",
             "  significant semantic overlap between categories",
             "• Example: 'check my balance' vs 'balance not updated'",
             "  share keywords but have completely different intents",
         ], ACCENT_AMBER, ACCENT_AMBER)

# Right column - Research Questions
add_card(slide, Inches(6.8), Inches(1.8), Inches(5.8), Inches(2.5),
         "🔬 RESEARCH QUESTIONS",
         [
             "RQ1: Which model achieves the best accuracy–latency",
             "       balance for real-time intent routing?",
             "RQ2: How does model complexity affect high-cardinality",
             "       classification performance?",
             "RQ3: What are the practical limits of TF-IDF for",
             "       fine-grained banking intent classification?",
         ], ACCENT_BLUE, ACCENT_BLUE)

# Bottom - Research Gap
add_card(slide, Inches(0.5), Inches(4.7), Inches(12.1), Inches(2.2),
         "📚 RESEARCH GAP",
         [
             "Most recent work focuses on heavyweight transformer models like BERT (93%+ accuracy) but requires significant compute resources.",
             "Limited practical comparison exists for lightweight, deployable models where inference latency and simplicity matter.",
             "This project fills that gap: systematic evaluation of Logistic Regression, Random Forest, and MLP on Banking77 benchmark.",
         ], ACCENT_GREEN, ACCENT_GREEN)

# =====================================================
# SLIDE 3: DATASET & PREPROCESSING  
# =====================================================
slide = prs.slides.add_slide(blank_layout)
add_dark_background(slide)
add_accent_bar(slide)
add_section_number(slide, 2)
add_title_text(slide, "Dataset & Preprocessing")
add_subtitle_text(slide, "Banking77 — Real customer service messages")

# Stats cards
stats = [
    ("10,003", "Training\nSamples", ACCENT_BLUE),
    ("3,080", "Test\nSamples", ACCENT_CYAN),
    ("77", "Intent\nClasses", ACCENT_GREEN),
    ("~12", "Mean Words\nper Query", ACCENT_AMBER),
]

for i, (value, label, color) in enumerate(stats):
    left = Inches(0.5 + i * 3.1)
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, Inches(1.7), Inches(2.7), Inches(1.2))
    card.fill.solid()
    card.fill.fore_color.rgb = BG_CARD
    card.line.color.rgb = color
    card.line.width = Pt(2)
    
    val_box = slide.shapes.add_textbox(left + Inches(0.1), Inches(1.8), Inches(2.5), Inches(0.5))
    tf = val_box.text_frame
    tf.word_wrap = False
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = value
    run.font.size = Pt(30)
    run.font.bold = True
    run.font.color.rgb = color
    
    lbl_box = slide.shapes.add_textbox(left + Inches(0.1), Inches(2.3), Inches(2.5), Inches(0.5))
    tf = lbl_box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = label
    run.font.size = Pt(11)
    run.font.color.rgb = TEXT_GRAY

# Images
img1 = os.path.join(FIGURES_DIR, "intent_distribution.png")
img2 = os.path.join(FIGURES_DIR, "text_length_distribution.png")
add_image_safe(slide, img1, Inches(0.3), Inches(3.2), width=Inches(6.3))
add_image_safe(slide, img2, Inches(6.8), Inches(3.2), width=Inches(6.0))

# Preprocessing pipeline text
pp_box = slide.shapes.add_textbox(Inches(0.5), Inches(6.5), Inches(12), Inches(0.8))
tf = pp_box.text_frame
tf.word_wrap = True
p = tf.paragraphs[0]
run = p.add_run()
run.text = "Pipeline: Tokenisation → Lowercasing → Stop-word Removal → TF-IDF (200 features, unigrams + bigrams) → LabelEncoder → StandardScaler (MLP only)"
run.font.size = Pt(12)
run.font.color.rgb = TEXT_GRAY

# =====================================================
# SLIDE 4: MODELS IMPLEMENTED
# =====================================================
slide = prs.slides.add_slide(blank_layout)
add_dark_background(slide)
add_accent_bar(slide)
add_section_number(slide, 3)
add_title_text(slide, "Models Implemented")
add_subtitle_text(slide, "Three approaches representing increasing complexity — CRISP-DM methodology")

# Model 1 - Logistic Regression
add_card(slide, Inches(0.3), Inches(1.8), Inches(4.0), Inches(4.8),
         "📊 Logistic Regression",
         [
             "TYPE: Linear Baseline",
             "",
             "• Softmax classification over 77 classes",
             "• P(y=k|x) = exp(wk·x + bk) / Σ exp(wj·x + bj)",
             "• Fast training (~5.84s)",
             "• Ultra-fast inference",
             "",
             "STRENGTHS:",
             "• Interpretable coefficients",
             "• Minimal compute requirements",
             "• Best accuracy-per-millisecond ratio",
         ], ACCENT_BLUE, ACCENT_BLUE)

# Model 2 - Random Forest
add_card(slide, Inches(4.6), Inches(1.8), Inches(4.0), Inches(4.8),
         "🌲 Random Forest",
         [
             "TYPE: Ensemble Method",
             "",
             "• 100 trees, max_depth=20",
             "• Bootstrap sampling + random features",
             "• Variance reduction via bagging",
             "• Training: ~6.94s",
             "",
             "STRENGTHS:",
             "• Captures non-linear interactions",
             "• Robust to overfitting",
             "• Feature importance analysis",
         ], ACCENT_GREEN, ACCENT_GREEN)

# Model 3 - MLP
add_card(slide, Inches(8.9), Inches(1.8), Inches(4.0), Inches(4.8),
         "🧠 Neural Network (MLP)",
         [
             "TYPE: Deep Learning",
             "",
             "• Architecture: 200→128→64→32→77",
             "• ReLU activation, Adam optimiser",
             "• Early stopping (patience=10)",
             "• Validation split: 0.2",
             "",
             "STRENGTHS:",
             "• Non-linear feature modelling",
             "• Compressed representations",
             "• Funnelling architecture design",
         ], ACCENT_AMBER, ACCENT_AMBER)

# Bottom note
note_box = slide.shapes.add_textbox(Inches(0.5), Inches(6.9), Inches(12), Inches(0.5))
tf = note_box.text_frame
p = tf.paragraphs[0]
run = p.add_run()
run.text = "🔑 Key Design: All models share the same 200-feature TF-IDF representation for fair comparison"
run.font.size = Pt(13)
run.font.bold = True
run.font.color.rgb = ACCENT_CYAN

# =====================================================
# SLIDE 5: RESULTS & EVALUATION
# =====================================================
slide = prs.slides.add_slide(blank_layout)
add_dark_background(slide)
add_accent_bar(slide)
add_section_number(slide, 4)
add_title_text(slide, "Results & Evaluation")
add_subtitle_text(slide, "Performance comparison across all metrics")

# Results table as cards
results = [
    ("Logistic Regression", "84.58%", "0.845", "5.84s", ACCENT_BLUE, "🏆 BEST"),
    ("Random Forest", "82.53%", "0.825", "6.94s", ACCENT_GREEN, ""),
    ("Neural Network (MLP)", "76.62%", "0.767", "212.24s", ACCENT_AMBER, ""),
]

for i, (name, acc, f1, time, color, badge) in enumerate(results):
    left = Inches(0.3 + i * 4.3)
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, Inches(1.7), Inches(3.9), Inches(2.1))
    card.fill.solid()
    card.fill.fore_color.rgb = BG_CARD
    card.line.color.rgb = color
    card.line.width = Pt(2)
    
    # Model name
    t = slide.shapes.add_textbox(left + Inches(0.15), Inches(1.8), Inches(3.6), Inches(0.4))
    tf = t.text_frame
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = name + ("  " + badge if badge else "")
    run.font.size = Pt(14)
    run.font.bold = True
    run.font.color.rgb = color
    
    # Metrics
    metrics_text = [
        f"Accuracy:      {acc}",
        f"F1-Score:       {f1}",
        f"Train Time:    {time}",
    ]
    m = slide.shapes.add_textbox(left + Inches(0.15), Inches(2.25), Inches(3.6), Inches(1.3))
    tf = m.text_frame
    tf.word_wrap = True
    for j, mt in enumerate(metrics_text):
        if j == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.space_after = Pt(6)
        run = p.add_run()
        run.text = mt
        run.font.size = Pt(13)
        run.font.color.rgb = TEXT_LIGHT
        run.font.name = "Consolas"

# Model comparison figure
img_path = os.path.join(FIGURES_DIR, "model_performance_comparison.png")
add_image_safe(slide, img_path, Inches(0.5), Inches(4.0), width=Inches(12.3), height=Inches(3.3))

# =====================================================
# SLIDE 6: LEARNING CURVE & CONFUSION MATRICES
# =====================================================
slide = prs.slides.add_slide(blank_layout)
add_dark_background(slide)
add_accent_bar(slide)
add_section_number(slide, 5)
add_title_text(slide, "Error Analysis & Learning Dynamics")
add_subtitle_text(slide, "Understanding model behaviour and failure patterns")

# Learning curve
img_lc = os.path.join(FIGURES_DIR, "mlp_learning_curve.png")
add_image_safe(slide, img_lc, Inches(0.3), Inches(1.7), width=Inches(5.5), height=Inches(2.8))

# Learning curve caption
lc_cap = slide.shapes.add_textbox(Inches(0.3), Inches(4.6), Inches(5.5), Inches(0.6))
tf = lc_cap.text_frame
tf.word_wrap = True
p = tf.paragraphs[0]
run = p.add_run()
run.text = "MLP converges rapidly within 5 iterations (loss: 2.3 → 0.1). Early stopping prevents overfitting effectively."
run.font.size = Pt(11)
run.font.color.rgb = TEXT_GRAY

# Error patterns card
add_card(slide, Inches(6.2), Inches(1.7), Inches(6.5), Inches(3.5),
         "⚠️ COMMON ERROR PATTERNS",
         [
             "Balance intents confused:",
             "  'check_balance' ↔ 'balance_not_updated_after_transfer'",
             "  (share keywords: 'balance', 'account')",
             "",
             "Card intents confused:",
             "  'card_arrival' ↔ 'card_not_active' ↔ 'card_linking'",
             "  (share keywords: 'card', 'activate')",
             "",
             "Transfer intents confused:",
             "  'top_up_failed' ↔ 'failed_transfer'",
             "  (share failure-related vocabulary)",
             "",
             "Root cause: 200 TF-IDF features cannot capture",
             "contextual differences between similar intents.",
         ], ACCENT_RED, ACCENT_RED)

# Confusion matrices
img_cm = os.path.join(FIGURES_DIR, "confusion_matrices.png")
add_image_safe(slide, img_cm, Inches(0.3), Inches(5.3), width=Inches(12.5), height=Inches(2.0))

# =====================================================
# SLIDE 7: ASSISTANT DEMO  
# =====================================================
slide = prs.slides.add_slide(blank_layout)
add_dark_background(slide)
add_accent_bar(slide)
add_section_number(slide, 6)
add_title_text(slide, "Personal AI Assistant — Live Demo")
add_subtitle_text(slide, "End-to-end prototype with confidence-based routing")

# Pipeline flow
steps = [
    ("1", "User\nInput", ACCENT_BLUE),
    ("2", "TF-IDF\nVectorise", ACCENT_CYAN),
    ("3", "Intent\nClassify", ACCENT_GREEN),
    ("4", "Confidence\nCheck", ACCENT_AMBER),
    ("5", "Response\nGenerate", ACCENT_BLUE),
]

for i, (num, label, color) in enumerate(steps):
    left = Inches(0.5 + i * 2.5)
    
    # Circle
    circle = slide.shapes.add_shape(MSO_SHAPE.OVAL, left, Inches(1.8), Inches(0.55), Inches(0.55))
    circle.fill.solid()
    circle.fill.fore_color.rgb = color
    circle.line.fill.background()
    tf = circle.text_frame
    tf.word_wrap = False
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = num
    run.font.size = Pt(16)
    run.font.bold = True
    run.font.color.rgb = TEXT_WHITE
    
    # Label
    lbl = slide.shapes.add_textbox(left - Inches(0.2), Inches(2.45), Inches(1.0), Inches(0.6))
    tf = lbl.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = label
    run.font.size = Pt(10)
    run.font.color.rgb = TEXT_GRAY
    
    # Arrow
    if i < len(steps) - 1:
        arrow = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, 
                                        left + Inches(0.7), Inches(1.93), 
                                        Inches(1.6), Inches(0.25))
        arrow.fill.solid()
        arrow.fill.fore_color.rgb = RGBColor(0x37, 0x41, 0x51)
        arrow.line.fill.background()

# Demo output image
img_demo = os.path.join(FIGURES_DIR, "assistant_demo_output.png")
add_image_safe(slide, img_demo, Inches(0.5), Inches(3.3), width=Inches(7.0), height=Inches(3.8))

# Confidence threshold card
add_card(slide, Inches(8.0), Inches(3.3), Inches(4.8), Inches(3.8),
         "🔒 CONFIDENCE ROUTING",
         [
             "Threshold: 0.6 (60%)",
             "",
             "✅ Above threshold:",
             "   → Return classified intent + response",
             "",
             "⚠️ Below threshold:",
             "   → Ask user for clarification",
             "   → Prevent wrong answers",
             "",
             "Model: Logistic Regression",
             "Dataset: Banking77 (10,003 samples)",
             "Best Accuracy: 84.58%",
             "Best F1-Score: 0.845",
         ], ACCENT_GREEN, ACCENT_GREEN)

# =====================================================
# SLIDE 8: CONCLUSIONS & FUTURE WORK
# =====================================================
slide = prs.slides.add_slide(blank_layout)
add_dark_background(slide)
add_accent_bar(slide)
add_section_number(slide, 7)
add_title_text(slide, "Conclusions & Future Work")
add_subtitle_text(slide, "Key findings, limitations, and roadmap forward")

# Conclusions
add_card(slide, Inches(0.3), Inches(1.7), Inches(6.0), Inches(2.5),
         "✅ KEY CONCLUSIONS",
         [
             "1. Logistic Regression = BEST model (84.58%, F1=0.845)",
             "   → Fastest training (5.84s), highest accuracy",
             "2. Random Forest = competitive (82.53%, F1=0.825)",
             "   → No latency advantage over LR",
             "3. MLP = lowest accuracy (76.62%, F1=0.767)",
             "   → 200 TF-IDF features insufficient for deep learning",
             "4. Complete end-to-end pipeline delivered:",
             "   data → models → assistant prototype",
         ], ACCENT_GREEN, ACCENT_GREEN)

# Limitations
add_card(slide, Inches(6.7), Inches(1.7), Inches(6.0), Inches(2.5),
         "⚠️ KEY LIMITATIONS",
         [
             "• TF-IDF capped at 200 features limits discrimination",
             "• Template responses lack personalisation",
             "• No transformer baseline (BERT = 93%+ ceiling)",
             "• Single train/test split (no cross-validation)",
             "• Cannot capture word order or synonymy",
         ], ACCENT_AMBER, ACCENT_AMBER)

# Future work
future_items = [
    ("🔹 RAG Pipeline", "Replace templates with LLM-powered contextual responses using knowledge base retrieval", ACCENT_BLUE),
    ("🔹 BERT Fine-Tuning", "Push accuracy above 93% using pre-trained contextual embeddings", ACCENT_CYAN),
    ("🔹 Expanded Features", "5,000+ TF-IDF features or Sentence-BERT embeddings", ACCENT_GREEN),
    ("🔹 Continuous Learning", "Online learning loop with user feedback for domain drift", ACCENT_AMBER),
]

for i, (title, desc, color) in enumerate(future_items):
    left = Inches(0.3 + i * 3.2)
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, Inches(4.6), Inches(2.9), Inches(2.5))
    card.fill.solid()
    card.fill.fore_color.rgb = BG_CARD
    card.line.color.rgb = color
    card.line.width = Pt(1.5)
    
    t = slide.shapes.add_textbox(left + Inches(0.15), Inches(4.7), Inches(2.6), Inches(0.4))
    tf = t.text_frame
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = title
    run.font.size = Pt(13)
    run.font.bold = True
    run.font.color.rgb = color
    
    d = slide.shapes.add_textbox(left + Inches(0.15), Inches(5.15), Inches(2.6), Inches(1.7))
    tf = d.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = desc
    run.font.size = Pt(11)
    run.font.color.rgb = TEXT_LIGHT

# =====================================================
# SLIDE 9: REFERENCES
# =====================================================
slide = prs.slides.add_slide(blank_layout)
add_dark_background(slide)
add_accent_bar(slide)
add_section_number(slide, 8)
add_title_text(slide, "References")

refs = [
    "[1]  I. Casanueva et al., \"Efficient intent detection with dual sentence encoders,\" NLP4ConvAI Workshop, 2020.",
    "[2]  R. Wirth and J. Hipe, \"CRISP-DM: Towards a standard process model for data mining,\" PAKDD, 2000.",
    "[3]  C. E. Hemphill et al., \"The ATIS spoken language systems pilot corpus,\" DARPA Workshop, 1990.",
    "[4]  G. Salton and C. Buckley, \"Term-weighting approaches in automatic text retrieval,\" IPM, 1988.",
    "[5]  L. Breiman, \"Random forests,\" Machine Learning, vol. 45, 2001.",
    "[6]  D. E. Rumelhart et al., \"Learning representations by back-propagating errors,\" Nature, 1986.",
    "[7]  J. Devlin et al., \"BERT: Pre-training of deep bidirectional transformers,\" NAACL-HLT, 2019.",
    "[8]  P. Lewis et al., \"Retrieval-augmented generation for knowledge-intensive NLP tasks,\" NeurIPS, 2020.",
    "[9]  F. Pedregosa et al., \"Scikit-learn: Machine learning in Python,\" JMLR, 2011.",
    "[10] T. Joachims, \"Text categorization with support vector machines,\" ECML, 1998.",
    "[11] Y. Kim, \"Convolutional neural networks for sentence classification,\" EMNLP, 2014.",
]

ref_box = slide.shapes.add_textbox(Inches(0.8), Inches(1.5), Inches(11.5), Inches(5.5))
tf = ref_box.text_frame
tf.word_wrap = True

for i, ref in enumerate(refs):
    if i == 0:
        p = tf.paragraphs[0]
    else:
        p = tf.add_paragraph()
    p.space_after = Pt(6)
    run = p.add_run()
    run.text = ref
    run.font.size = Pt(12)
    run.font.color.rgb = TEXT_LIGHT

# Thank you
ty_box = slide.shapes.add_textbox(Inches(3), Inches(6.2), Inches(7), Inches(0.8))
tf = ty_box.text_frame
p = tf.paragraphs[0]
p.alignment = PP_ALIGN.CENTER
run = p.add_run()
run.text = "Thank you for your attention. Questions welcome."
run.font.size = Pt(18)
run.font.bold = True
run.font.color.rgb = ACCENT_CYAN

# =====================================================
# SAVE
# =====================================================
prs.save(OUTPUT_FILE)
print(f"\n[OK] Presentation saved to: {OUTPUT_FILE}")
print(f"     Total slides: {len(prs.slides)}")
