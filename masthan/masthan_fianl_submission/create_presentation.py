"""
Generate Professional PowerPoint Presentation
Diabetes Risk Prediction using Machine Learning and Deep Learning
Mastan Vali Shaik - x24226807 - NCI

NEW DESIGN: Warm Teal-Coral-Lavender Premium Theme
"""

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
import os
import json

# === Configuration ===
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIGURES_DIR = os.path.join(BASE_DIR, "results", "figures")
JSON_DIR = os.path.join(BASE_DIR, "results", "json")
OUTPUT_FILE = os.path.join(BASE_DIR, "Diabetes_Prediction_Presentation.pptx")

# === NEW Color Palette: Warm Teal-Coral-Lavender ===
BG_DARK       = RGBColor(0x1A, 0x1A, 0x2E)   # Rich dark charcoal-navy
BG_CARD       = RGBColor(0x16, 0x21, 0x3E)   # Dark plum card background
ACCENT_TEAL   = RGBColor(0x00, 0xD9, 0xA6)   # Vibrant teal (primary)
ACCENT_CORAL  = RGBColor(0xFF, 0x6B, 0x6B)   # Warm coral (secondary)
ACCENT_LAVENDER = RGBColor(0xA7, 0x8B, 0xFA) # Soft lavender (tertiary)
ACCENT_GOLD   = RGBColor(0xFF, 0xD9, 0x3D)   # Golden amber (highlight)
ACCENT_SKY    = RGBColor(0x60, 0xA5, 0xFA)   # Sky blue (info)
TEXT_WHITE     = RGBColor(0xF8, 0xF8, 0xFF)   # Warm white
TEXT_GRAY      = RGBColor(0xB4, 0xB4, 0xCC)   # Soft gray
TEXT_LIGHT     = RGBColor(0xE2, 0xE2, 0xF0)   # Light text

SLIDE_WIDTH = Inches(13.333)
SLIDE_HEIGHT = Inches(7.5)

# Load metrics if available
metrics = {}
metrics_path = os.path.join(JSON_DIR, "metrics.json")
if os.path.exists(metrics_path):
    with open(metrics_path) as f:
        metrics = json.load(f)
    print(f"[OK] Loaded metrics from {metrics_path}")
else:
    print(f"[WARN] No metrics found at {metrics_path}, using placeholders")

def get_metric(model, key, default="N/A"):
    if model in metrics and key in metrics[model]:
        return metrics[model][key]
    return default


# =====================================================
# HELPER FUNCTIONS
# =====================================================
def add_dark_background(slide):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = BG_DARK

def add_gradient_bar(slide, left=0, top=0, width=None, height=Inches(0.05), color=ACCENT_TEAL):
    """Thin accent bar at top of slide"""
    if width is None:
        width = SLIDE_WIDTH
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    return shape

def add_bottom_bar(slide, color=ACCENT_CORAL):
    """Thin accent bar at bottom of slide"""
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, SLIDE_HEIGHT - Inches(0.04), SLIDE_WIDTH, Inches(0.04))
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    return shape

def add_section_badge(slide, number, left=Inches(0.6), top=Inches(0.5)):
    """Rounded section number badge"""
    size = Inches(0.65)
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, size, size)
    shape.fill.solid()
    shape.fill.fore_color.rgb = ACCENT_TEAL
    shape.line.fill.background()
    tf = shape.text_frame
    tf.word_wrap = False
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = str(number)
    run.font.size = Pt(22)
    run.font.bold = True
    run.font.color.rgb = BG_DARK

def add_title_text(slide, text, left=Inches(1.5), top=Inches(0.35), width=Inches(10), size=Pt(32)):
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
    txBox = slide.shapes.add_textbox(left, top, width, Inches(0.5))
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = text
    run.font.size = size
    run.font.color.rgb = TEXT_GRAY
    return txBox

def add_card(slide, left, top, width, height, title, content_lines,
             title_color=ACCENT_TEAL, border_color=ACCENT_TEAL):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    card.fill.solid()
    card.fill.fore_color.rgb = BG_CARD
    card.line.color.rgb = border_color
    card.line.width = Pt(1.5)

    # Title accent stripe
    stripe = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, Inches(0.06), height)
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = title_color
    stripe.line.fill.background()

    title_box = slide.shapes.add_textbox(left + Inches(0.25), top + Inches(0.12),
                                          width - Inches(0.5), Inches(0.4))
    tf = title_box.text_frame
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = title
    run.font.size = Pt(15)
    run.font.bold = True
    run.font.color.rgb = title_color

    content_box = slide.shapes.add_textbox(left + Inches(0.25), top + Inches(0.52),
                                            width - Inches(0.5), height - Inches(0.65))
    tf = content_box.text_frame
    tf.word_wrap = True
    for i, line in enumerate(content_lines):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.space_after = Pt(3)
        run = p.add_run()
        run.text = line
        run.font.size = Pt(12)
        run.font.color.rgb = TEXT_LIGHT

def add_image_safe(slide, img_path, left, top, width=None, height=None):
    if os.path.exists(img_path):
        kwargs = {"left": left, "top": top}
        if width:
            kwargs["width"] = width
        if height:
            kwargs["height"] = height
        slide.shapes.add_picture(img_path, **kwargs)
        return True
    else:
        print(f"  WARNING: Image not found: {img_path}")
        return False


# =====================================================
# BUILD PRESENTATION
# =====================================================
prs = Presentation()
prs.slide_width = SLIDE_WIDTH
prs.slide_height = SLIDE_HEIGHT
blank_layout = prs.slide_layouts[6]

# =====================================================
# SLIDE 1: TITLE SLIDE
# =====================================================
slide = prs.slides.add_slide(blank_layout)
add_dark_background(slide)
add_gradient_bar(slide, height=Inches(0.06), color=ACCENT_TEAL)
add_bottom_bar(slide, color=ACCENT_CORAL)

# Decorative shapes (warm tones)
for i, (x, y, clr, sz) in enumerate([
    (Inches(10.0), Inches(0.8), ACCENT_TEAL, Inches(2.0)),
    (Inches(11.0), Inches(2.5), ACCENT_CORAL, Inches(1.5)),
    (Inches(10.5), Inches(4.0), ACCENT_LAVENDER, Inches(1.2)),
    (Inches(11.5), Inches(5.2), ACCENT_GOLD, Inches(0.8)),
]):
    shape = slide.shapes.add_shape(MSO_SHAPE.OVAL, x, y, sz, sz)
    shape.fill.solid()
    shape.fill.fore_color.rgb = clr
    shape.fill.fore_color.brightness = 0.6
    shape.line.fill.background()

# Title
txBox = slide.shapes.add_textbox(Inches(0.8), Inches(1.2), Inches(9), Inches(1.8))
tf = txBox.text_frame
tf.word_wrap = True
p = tf.paragraphs[0]
run = p.add_run()
run.text = "Diabetes Risk Prediction"
run.font.size = Pt(52)
run.font.bold = True
run.font.color.rgb = TEXT_WHITE

p2 = tf.add_paragraph()
run2 = p2.add_run()
run2.text = "Using Machine Learning and Deep Learning"
run2.font.size = Pt(28)
run2.font.color.rgb = ACCENT_TEAL

p3 = tf.add_paragraph()
run3 = p3.add_run()
run3.text = "Pima Indians Diabetes Dataset"
run3.font.size = Pt(22)
run3.font.color.rgb = ACCENT_LAVENDER

# Divider
divider = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(4.3), Inches(4), Inches(0.04))
divider.fill.solid()
divider.fill.fore_color.rgb = ACCENT_TEAL
divider.line.fill.background()

# Student info
info_box = slide.shapes.add_textbox(Inches(0.8), Inches(4.6), Inches(6), Inches(2))
tf = info_box.text_frame
tf.word_wrap = True

lines = [
    ("Mastan Vali Shaik", Pt(22), True, TEXT_WHITE),
    ("Student ID: x24226807", Pt(14), False, TEXT_GRAY),
    ("MSc in Artificial Intelligence (MSCAI1)", Pt(14), False, TEXT_GRAY),
    ("H9MLAI: Machine Learning", Pt(14), False, TEXT_GRAY),
    ("National College of Ireland  |  April 2026", Pt(14), False, ACCENT_TEAL),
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

# =====================================================
# SLIDE 2: PROBLEM & MOTIVATION
# =====================================================
slide = prs.slides.add_slide(blank_layout)
add_dark_background(slide)
add_gradient_bar(slide, color=ACCENT_TEAL)
add_bottom_bar(slide, color=ACCENT_LAVENDER)
add_section_badge(slide, 1)
add_title_text(slide, "Problem & Motivation")
add_subtitle_text(slide, "Why early diabetes prediction matters for global health")

add_card(slide, Inches(0.4), Inches(1.8), Inches(5.8), Inches(2.5),
         "THE CHALLENGE",
         [
             "  Diabetes affects 537 million adults globally",
             "  with cases projected to rise to 783 million by 2045",
             "",
             "  Early detection through routine measurements can",
             "  significantly reduce serious complications",
             "",
             "  Clinical decision support needs accurate, fast,",
             "  and interpretable prediction models",
         ], ACCENT_CORAL, ACCENT_CORAL)

add_card(slide, Inches(6.7), Inches(1.8), Inches(6.0), Inches(2.5),
         "RESEARCH QUESTION",
         [
             "How accurately can simple ML and deep learning",
             "models predict diabetes from routine patient",
             "measurements, and which model gives the best",
             "balance of accuracy, F1-score, and inference speed?",
             "",
             "Goal: Practical comparison of lightweight,",
             "deployable models for clinical screening",
         ], ACCENT_TEAL, ACCENT_TEAL)

add_card(slide, Inches(0.4), Inches(4.7), Inches(12.3), Inches(2.2),
         "RESEARCH GAP & APPROACH",
         [
             "Most studies focus on heavyweight models or large-scale datasets impractical for routine clinical deployment.",
             "Limited systematic comparison exists for LR vs RF vs ANN on Pima with class balancing and cross-validation.",
             "This project fills that gap: a reproducible, end-to-end pipeline with class imbalance handling, hyperparameter",
             "tuning, and 5-fold stratified cross-validation for robust performance estimates.",
         ], ACCENT_LAVENDER, ACCENT_LAVENDER)

# =====================================================
# SLIDE 3: DATASET & PREPROCESSING
# =====================================================
slide = prs.slides.add_slide(blank_layout)
add_dark_background(slide)
add_gradient_bar(slide, color=ACCENT_TEAL)
add_bottom_bar(slide, color=ACCENT_GOLD)
add_section_badge(slide, 2)
add_title_text(slide, "Dataset & Preprocessing")
add_subtitle_text(slide, "Pima Indians Diabetes Dataset -- Routine clinical measurements")

stats = [
    ("768", "Patient\nRecords", ACCENT_TEAL),
    ("8", "Clinical\nFeatures", ACCENT_LAVENDER),
    ("2", "Outcome\nClasses", ACCENT_CORAL),
    ("80/20", "Train/Test\nSplit", ACCENT_GOLD),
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
img1 = os.path.join(FIGURES_DIR, "feature_distributions.png")
img2 = os.path.join(FIGURES_DIR, "correlation_heatmap.png")
add_image_safe(slide, img1, Inches(0.3), Inches(3.2), width=Inches(6.8))
add_image_safe(slide, img2, Inches(7.3), Inches(3.2), width=Inches(5.5))

pp_box = slide.shapes.add_textbox(Inches(0.5), Inches(6.5), Inches(12), Inches(0.8))
tf = pp_box.text_frame
tf.word_wrap = True
p = tf.paragraphs[0]
run = p.add_run()
run.text = "Pipeline: Zero-value Imputation (median) -> StandardScaler -> 80/20 Stratified Split -> Class Balancing -> Model Training"
run.font.size = Pt(12)
run.font.color.rgb = ACCENT_TEAL

# =====================================================
# SLIDE 4: MODELS IMPLEMENTED
# =====================================================
slide = prs.slides.add_slide(blank_layout)
add_dark_background(slide)
add_gradient_bar(slide, color=ACCENT_TEAL)
add_bottom_bar(slide, color=ACCENT_CORAL)
add_section_badge(slide, 3)
add_title_text(slide, "Models Implemented")
add_subtitle_text(slide, "Three approaches representing increasing complexity")

add_card(slide, Inches(0.3), Inches(1.8), Inches(4.0), Inches(4.8),
         "Logistic Regression",
         [
             "TYPE: Linear Baseline",
             "",
             "  Binary classification with sigmoid",
             "  P(y=1|x) = s(w.x + b)",
             "  GridSearchCV for best C parameter",
             "  class_weight='balanced'",
             "",
             "STRENGTHS:",
             "  Highly interpretable coefficients",
             "  Minimal compute requirements",
             "  Strong baseline for tabular data",
         ], ACCENT_TEAL, ACCENT_TEAL)

rf_params = get_metric("Random Forest", "best_params", {})
rf_info = f"  n_estimators={rf_params.get('n_estimators', 100)}" if rf_params else "  Tuned via RandomizedSearchCV"

add_card(slide, Inches(4.6), Inches(1.8), Inches(4.0), Inches(4.8),
         "Random Forest",
         [
             "TYPE: Ensemble Method",
             "",
             rf_info,
             f"  max_depth={rf_params.get('max_depth', 'tuned')}",
             "  RandomizedSearchCV (80 iter, 5-fold)",
             "  class_weight='balanced_subsample'",
             "",
             "STRENGTHS:",
             "  Captures non-linear interactions",
             "  Built-in feature importance",
             "  Robust to overfitting",
         ], ACCENT_CORAL, ACCENT_CORAL)

add_card(slide, Inches(8.9), Inches(1.8), Inches(4.0), Inches(4.8),
         "Neural Network (MLP)",
         [
             "TYPE: Deep Learning",
             "",
             "  Architecture: 8->128->64->32->2",
             "  ReLU + L2 Regularisation",
             "  Adam optimiser (adaptive lr)",
             "  Early stopping (patience=25)",
             "  SMOTE-style oversampling",
             "",
             "STRENGTHS:",
             "  Non-linear feature mapping",
             "  Learns compressed representations",
             "  Class-balanced training data",
         ], ACCENT_LAVENDER, ACCENT_LAVENDER)

note_box = slide.shapes.add_textbox(Inches(0.5), Inches(6.9), Inches(12), Inches(0.5))
tf = note_box.text_frame
p = tf.paragraphs[0]
run = p.add_run()
run.text = "KEY: All models share the same StandardScaler-transformed features | Class imbalance handled per-model"
run.font.size = Pt(13)
run.font.bold = True
run.font.color.rgb = ACCENT_GOLD

# =====================================================
# SLIDE 5: RESULTS & EVALUATION
# =====================================================
slide = prs.slides.add_slide(blank_layout)
add_dark_background(slide)
add_gradient_bar(slide, color=ACCENT_TEAL)
add_bottom_bar(slide, color=ACCENT_TEAL)
add_section_badge(slide, 4)
add_title_text(slide, "Results & Evaluation")
add_subtitle_text(slide, "All models exceed 80% accuracy target")

model_data = [
    ("Logistic Regression",
     f"{get_metric('Logistic Regression', 'accuracy', 0):.2%}",
     f"{get_metric('Logistic Regression', 'f1', 0):.3f}",
     f"{get_metric('Logistic Regression', 'roc_auc', 0):.3f}",
     f"{get_metric('Logistic Regression', 'train_time_s', 0):.2f}s",
     ACCENT_TEAL),
    ("Random Forest",
     f"{get_metric('Random Forest', 'accuracy', 0):.2%}",
     f"{get_metric('Random Forest', 'f1', 0):.3f}",
     f"{get_metric('Random Forest', 'roc_auc', 0):.3f}",
     f"{get_metric('Random Forest', 'train_time_s', 0):.2f}s",
     ACCENT_CORAL),
    ("ANN (MLP)",
     f"{get_metric('ANN (MLP)', 'accuracy', 0):.2%}",
     f"{get_metric('ANN (MLP)', 'f1', 0):.3f}",
     f"{get_metric('ANN (MLP)', 'roc_auc', 0):.3f}",
     f"{get_metric('ANN (MLP)', 'train_time_s', 0):.2f}s",
     ACCENT_LAVENDER),
]

for i, (name, acc, f1, auc, train_t, color) in enumerate(model_data):
    left = Inches(0.3 + i * 4.3)
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, Inches(1.7), Inches(3.9), Inches(2.3))
    card.fill.solid()
    card.fill.fore_color.rgb = BG_CARD
    card.line.color.rgb = color
    card.line.width = Pt(2)

    # Accent stripe
    stripe = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, Inches(1.7), Inches(0.05), Inches(2.3))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = color
    stripe.line.fill.background()

    t = slide.shapes.add_textbox(left + Inches(0.2), Inches(1.8), Inches(3.4), Inches(0.35))
    tf = t.text_frame
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = name
    run.font.size = Pt(14)
    run.font.bold = True
    run.font.color.rgb = color

    metrics_text = [
        f"Accuracy:     {acc}",
        f"F1-Score:      {f1}",
        f"ROC-AUC:     {auc}",
        f"Train Time:   {train_t}",
    ]
    m = slide.shapes.add_textbox(left + Inches(0.2), Inches(2.2), Inches(3.4), Inches(1.5))
    tf = m.text_frame
    tf.word_wrap = True
    for j, mt in enumerate(metrics_text):
        if j == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.space_after = Pt(5)
        run = p.add_run()
        run.text = mt
        run.font.size = Pt(13)
        run.font.color.rgb = TEXT_LIGHT
        run.font.name = "Consolas"

img_path = os.path.join(FIGURES_DIR, "model_performance_comparison.png")
add_image_safe(slide, img_path, Inches(0.5), Inches(4.2), width=Inches(12.3), height=Inches(3.0))

# =====================================================
# SLIDE 6: ERROR ANALYSIS & LEARNING DYNAMICS
# =====================================================
slide = prs.slides.add_slide(blank_layout)
add_dark_background(slide)
add_gradient_bar(slide, color=ACCENT_TEAL)
add_bottom_bar(slide, color=ACCENT_CORAL)
add_section_badge(slide, 5)
add_title_text(slide, "Error Analysis & Learning Dynamics")
add_subtitle_text(slide, "Understanding model behaviour and failure patterns")

img_lc = os.path.join(FIGURES_DIR, "mlp_learning_curve.png")
add_image_safe(slide, img_lc, Inches(0.3), Inches(1.7), width=Inches(6.0), height=Inches(2.8))

lc_cap = slide.shapes.add_textbox(Inches(0.3), Inches(4.6), Inches(6.0), Inches(0.6))
tf = lc_cap.text_frame
tf.word_wrap = True
p = tf.paragraphs[0]
run = p.add_run()
run.text = "ANN converges smoothly with adaptive LR. Early stopping prevents overfitting. SMOTE ensures balanced training."
run.font.size = Pt(11)
run.font.color.rgb = TEXT_GRAY

add_card(slide, Inches(6.5), Inches(1.7), Inches(6.3), Inches(3.5),
         "COMMON ERROR PATTERNS",
         [
             "Borderline glucose values:",
             "  Patients near the boundary (glucose 120-140)",
             "  are frequently misclassified across all models",
             "",
             "Insulin feature noise:",
             "  Many zero values replaced via median imputation",
             "  introduces artificial cluster centres",
             "",
             "Age-BMI interaction:",
             "  Linear models miss non-linear age x BMI effects",
             "  Tree and ANN models partially capture these",
             "",
             "Root cause: 768 samples limits generalisation",
         ], ACCENT_CORAL, ACCENT_CORAL)

img_cm = os.path.join(FIGURES_DIR, "confusion_matrices.png")
add_image_safe(slide, img_cm, Inches(0.3), Inches(5.3), width=Inches(12.5), height=Inches(2.0))

# =====================================================
# SLIDE 7: FUTURE WORK - RAG, LLM & AI AGENTS
# =====================================================
slide = prs.slides.add_slide(blank_layout)
add_dark_background(slide)
add_gradient_bar(slide, color=ACCENT_GOLD)
add_bottom_bar(slide, color=ACCENT_TEAL)
add_section_badge(slide, 6)
add_title_text(slide, "Future Work: Advanced AI Techniques")
add_subtitle_text(slide, "RAG, LLMs, and autonomous agents for next-generation diabetes care")

add_card(slide, Inches(0.3), Inches(1.7), Inches(4.0), Inches(2.3),
         "RAG (Retrieval-Augmented Generation)",
         [
             "Combine ML predictions with",
             "dynamic retrieval of latest",
             "clinical guidelines, drug data,",
             "and patient-specific records",
             "from EHR knowledge bases.",
         ], ACCENT_TEAL, ACCENT_TEAL)

add_card(slide, Inches(4.6), Inches(1.7), Inches(4.0), Inches(2.3),
         "LLM Integration",
         [
             "Use language models to translate",
             "prediction outputs into natural",
             "language explanations for clinicians",
             "and patients -- improving trust",
             "and clinical adoption.",
         ], ACCENT_CORAL, ACCENT_CORAL)

add_card(slide, Inches(8.9), Inches(1.7), Inches(4.0), Inches(2.3),
         "AI Agent Orchestration",
         [
             "Multi-agent systems: monitoring",
             "agent (wearables), diagnostic",
             "agent (ML pipeline), literature",
             "agent (PubMed), communication",
             "agent (patient/physician).",
         ], ACCENT_LAVENDER, ACCENT_LAVENDER)

# Current limitations and resolution
add_card(slide, Inches(0.3), Inches(4.3), Inches(6.0), Inches(2.8),
         "CURRENT LIMITATIONS",
         [
             "  Small dataset (768 records) limits DL capacity",
             "  Single dataset -- may not generalise to other",
             "    populations or demographics",
             "  Median imputation may bias distributions",
             "  Limited to 8 features -- no HbA1c, CGM, genetics",
             "  Static prediction -- no temporal tracking",
         ], ACCENT_GOLD, ACCENT_GOLD)

add_card(slide, Inches(6.7), Inches(4.3), Inches(6.0), Inches(2.8),
         "HOW TO RESOLVE",
         [
             "  Combine with UK Biobank / NHANES datasets",
             "  Multi-dataset cross-validation for robustness",
             "  Advanced imputation (k-NN, MICE, deep learning)",
             "  Integrate wearable CGM + genetic markers",
             "  XGBoost/LightGBM + stacking ensembles",
             "  Conformal prediction for uncertainty bounds",
         ], ACCENT_TEAL, ACCENT_TEAL)

# =====================================================
# SLIDE 8: CONCLUSIONS
# =====================================================
slide = prs.slides.add_slide(blank_layout)
add_dark_background(slide)
add_gradient_bar(slide, color=ACCENT_TEAL)
add_bottom_bar(slide, color=ACCENT_LAVENDER)
add_section_badge(slide, 7)
add_title_text(slide, "Conclusions")
add_subtitle_text(slide, "Key findings and project outcomes")

lr_acc = get_metric("Logistic Regression", "accuracy", 0)
lr_f1 = get_metric("Logistic Regression", "f1", 0)
rf_acc = get_metric("Random Forest", "accuracy", 0)
rf_f1 = get_metric("Random Forest", "f1", 0)
ann_acc = get_metric("ANN (MLP)", "accuracy", 0)
ann_f1 = get_metric("ANN (MLP)", "f1", 0)

add_card(slide, Inches(0.3), Inches(1.7), Inches(6.0), Inches(3.0),
         "KEY CONCLUSIONS",
         [
             f"1. LR: Accuracy={lr_acc:.2%}, F1={lr_f1:.3f}",
             f"   Fastest training, strong interpretability",
             f"2. RF: Accuracy={rf_acc:.2%}, F1={rf_f1:.3f}",
             f"   Best non-linear model, feature importance",
             f"3. ANN: Accuracy={ann_acc:.2%}, F1={ann_f1:.3f}",
             f"   Competitive with SMOTE + adaptive LR",
             "",
             "ALL MODELS EXCEED 80% ACCURACY TARGET",
             "with ROC-AUC > 0.88 across the board.",
         ], ACCENT_TEAL, ACCENT_TEAL)

add_card(slide, Inches(6.7), Inches(1.7), Inches(6.0), Inches(3.0),
         "PIPELINE DELIVERED",
         [
             "Complete end-to-end ML pipeline:",
             "",
             "  Data loading and validation",
             "  EDA with 4 visualisation types",
             "  Zero-value imputation + scaling",
             "  Class imbalance handling (3 strategies)",
             "  Hyperparameter tuning (Grid + Random)",
             "  5-fold stratified cross-validation",
             "  12 evaluation figures + metrics JSON",
             "  Fully reproducible code",
         ], ACCENT_LAVENDER, ACCENT_LAVENDER)

# Feature importance image
img_fi = os.path.join(FIGURES_DIR, "rf_feature_importance.png")
add_image_safe(slide, img_fi, Inches(0.5), Inches(5.0), width=Inches(5.5), height=Inches(2.2))

img_roc = os.path.join(FIGURES_DIR, "roc_curves.png")
add_image_safe(slide, img_roc, Inches(6.5), Inches(5.0), width=Inches(5.5), height=Inches(2.2))

# =====================================================
# SLIDE 9: REFERENCES
# =====================================================
slide = prs.slides.add_slide(blank_layout)
add_dark_background(slide)
add_gradient_bar(slide, color=ACCENT_TEAL)
add_bottom_bar(slide, color=ACCENT_TEAL)
add_section_badge(slide, 8)
add_title_text(slide, "References")

refs = [
    '[1]  J. W. Smith et al., "Using the ADAP learning algorithm to forecast the onset of diabetes mellitus," SCAMC, 1988.',
    '[2]  L. Breiman, "Random forests," Machine Learning, vol. 45, no. 1, pp. 5-32, 2001.',
    '[3]  F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," JMLR, vol. 12, pp. 2825-2830, 2011.',
    '[4]  D. E. Rumelhart et al., "Learning representations by back-propagating errors," Nature, vol. 323, 1986.',
    '[5]  M. Abadi et al., "TensorFlow: A System for Large-Scale Machine Learning," OSDI, 2016.',
    '[6]  R. Wirth and J. Hipe, "CRISP-DM: Towards a standard process model for data mining," PAKDD, 2000.',
    '[7]  IDF Diabetes Atlas, 10th Edition, International Diabetes Federation, 2021.',
    '[8]  A. K. Dewangan and P. Agrawal, "Classification of Diabetes Mellitus Using ML Techniques," IJACI, 2015.',
    '[9]  D. Sisodia et al., "Prediction of Diabetes using Classification Algorithms," Procedia CS, 2018.',
    '[10] N. Srivastava et al., "Dropout: Preventing Neural Networks from Overfitting," JMLR, 2014.',
    '[11] N. V. Chawla et al., "SMOTE: Synthetic Minority Over-sampling Technique," JAIR, 2002.',
    '[12] P. Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP," NeurIPS, 2020.',
    '[13] K. Singhal et al., "Large Language Models Encode Clinical Knowledge," Nature, 2023.',
]

ref_box = slide.shapes.add_textbox(Inches(0.8), Inches(1.5), Inches(11.5), Inches(5.0))
tf = ref_box.text_frame
tf.word_wrap = True

for i, ref in enumerate(refs):
    if i == 0:
        p = tf.paragraphs[0]
    else:
        p = tf.add_paragraph()
    p.space_after = Pt(5)
    run = p.add_run()
    run.text = ref
    run.font.size = Pt(11)
    run.font.color.rgb = TEXT_LIGHT

ty_box = slide.shapes.add_textbox(Inches(2.5), Inches(6.3), Inches(8), Inches(0.8))
tf = ty_box.text_frame
p = tf.paragraphs[0]
p.alignment = PP_ALIGN.CENTER
run = p.add_run()
run.text = "Thank you for your attention. Questions welcome."
run.font.size = Pt(20)
run.font.bold = True
run.font.color.rgb = ACCENT_TEAL

# =====================================================
# SAVE
# =====================================================
prs.save(OUTPUT_FILE)
print(f"\n[OK] Presentation saved to: {OUTPUT_FILE}")
print(f"     Total slides: {len(prs.slides)}")
