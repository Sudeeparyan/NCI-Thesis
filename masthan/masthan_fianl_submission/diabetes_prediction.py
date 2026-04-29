"""
Diabetes Risk Prediction using Machine Learning and Deep Learning
Mastan Vali Shaik - x24226807 - NCI
H9MLAI: Machine Learning
National College of Ireland

This script:
  1. Loads the Pima Indians Diabetes Dataset
  2. Performs exploratory data analysis (EDA)
  3. Pre-processes data (zero-value imputation, scaling, train/test split)
  4. Trains Logistic Regression, Random Forest, and ANN (MLP) models
  5. Evaluates all models (Accuracy, Precision, Recall, F1, ROC-AUC, time)
  6. Performs 5-fold stratified cross-validation for robust estimates
  7. Saves all figures, metrics, and classification reports to results/
"""

import os
import json
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split, RandomizedSearchCV, GridSearchCV,
    learning_curve, StratifiedKFold, cross_validate, cross_val_predict
)
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)

warnings.filterwarnings("ignore")

# ======================================================================
# CONFIGURATION
# ======================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "pima_indians_diabetes.csv")
FIGURES_DIR = os.path.join(BASE_DIR, "results", "figures")
JSON_DIR = os.path.join(BASE_DIR, "results", "json")
TABLES_DIR = os.path.join(BASE_DIR, "results", "tables")

RANDOM_STATE = 73
np.random.seed(RANDOM_STATE)

# Style
plt.style.use("seaborn-v0_8-darkgrid")
COLORS = {"LR": "#3B82F6", "RF": "#10B981", "ANN": "#F59E0B"}

# Create output directories
for d in [FIGURES_DIR, JSON_DIR, TABLES_DIR]:
    os.makedirs(d, exist_ok=True)

print("=" * 70)
print("  DIABETES RISK PREDICTION PIPELINE")
print("  Mastan Vali Shaik | x24226807 | NCI")
print("=" * 70)

# ======================================================================
# 1. DATA LOADING
# ======================================================================
print("\n[1/9] Loading dataset...")
df = pd.read_csv(DATA_PATH)
print(f"  Dataset shape: {df.shape}")
print(f"  Features: {list(df.columns[:-1])}")
print(f"  Target: '{df.columns[-1]}' -- {df['outcome'].value_counts().to_dict()}")

# ======================================================================
# 2. EXPLORATORY DATA ANALYSIS
# ======================================================================
print("\n[2/9] Generating EDA visualisations...")

# --- 2a. Class Distribution ---
fig, ax = plt.subplots(figsize=(8, 5))
counts = df["outcome"].value_counts()
bars = ax.bar(["No Diabetes (0)", "Diabetes (1)"], counts.values,
              color=["#3B82F6", "#EF4444"], edgecolor="white", width=0.5)
for bar, val in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 8,
            f"{val}\n({val/len(df)*100:.1f}%)", ha="center", fontsize=12, fontweight="bold")
ax.set_title("Target Class Distribution", fontsize=16, fontweight="bold")
ax.set_ylabel("Count", fontsize=13)
ax.set_ylim(0, max(counts.values) * 1.2)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "class_distribution.png"), dpi=150)
plt.close()
print("  [OK] class_distribution.png")

# --- 2b. Feature Distributions ---
feature_cols = df.columns[:-1]
fig, axes = plt.subplots(2, 4, figsize=(18, 9))
for i, col in enumerate(feature_cols):
    ax = axes[i // 4][i % 4]
    ax.hist(df[col], bins=30, color="#3B82F6", edgecolor="white", alpha=0.85)
    ax.set_title(col.replace("_", " ").title(), fontsize=12, fontweight="bold")
    ax.set_ylabel("Frequency")
    ax.axvline(df[col].mean(), color="#EF4444", linestyle="--", linewidth=1.5, label=f"Mean: {df[col].mean():.1f}")
    ax.legend(fontsize=8)
fig.suptitle("Feature Distributions -- Pima Indians Diabetes Dataset", fontsize=16, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "feature_distributions.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  [OK] feature_distributions.png")

# --- 2c. Correlation Heatmap ---
fig, ax = plt.subplots(figsize=(10, 8))
corr = df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, vmin=-1, vmax=1, square=True, linewidths=0.5,
            cbar_kws={"shrink": 0.8}, ax=ax)
ax.set_title("Feature Correlation Matrix", fontsize=16, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "correlation_heatmap.png"), dpi=150)
plt.close()
print("  [OK] correlation_heatmap.png")

# --- 2d. Box plots for features by outcome ---
fig, axes = plt.subplots(2, 4, figsize=(18, 9))
for i, col in enumerate(feature_cols):
    ax = axes[i // 4][i % 4]
    df.boxplot(column=col, by="outcome", ax=ax,
               patch_artist=True,
               boxprops=dict(facecolor="#3B82F6", alpha=0.6),
               medianprops=dict(color="#EF4444", linewidth=2))
    ax.set_title(col.replace("_", " ").title(), fontsize=12, fontweight="bold")
    ax.set_xlabel("Outcome")
    ax.set_ylabel(col)
fig.suptitle("Feature Distributions by Diabetes Outcome", fontsize=16, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "features_by_outcome.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  [OK] features_by_outcome.png")

# ======================================================================
# 3. DATA PREPROCESSING
# ======================================================================
print("\n[3/9] Preprocessing data...")

# Handle biologically impossible zero values with median imputation
zero_cols = ["glucose", "blood_pressure", "skin_thickness", "insulin", "bmi"]
for col in zero_cols:
    median_val = df.loc[df[col] != 0, col].median()
    n_zeros = (df[col] == 0).sum()
    df[col] = df[col].replace(0, median_val)
    if n_zeros > 0:
        print(f"  Imputed {n_zeros} zero values in '{col}' with median={median_val:.1f}")

# Separate features and target
X = df[feature_cols].values
y = df["outcome"].values

# Split: 80/20 stratified split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)

print(f"  Train set: {X_train.shape[0]} samples")
print(f"  Test set:  {X_test.shape[0]} samples")

# Standard scaling -- FIT on training data ONLY
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ======================================================================
# 4. MODEL TRAINING
# ======================================================================
print("\n[4/9] Training models...")
results = {}

# --- 4a. Logistic Regression (with class_weight='balanced' and C tuning) ---
print("\n  --- Logistic Regression ---")
lr_params = {
    "C": [0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0],
}
lr_grid = GridSearchCV(
    LogisticRegression(max_iter=2000, random_state=RANDOM_STATE,
                       class_weight="balanced", solver="lbfgs"),
    lr_params, cv=5, scoring="accuracy", n_jobs=-1, verbose=0
)
t0 = time.time()
lr_grid.fit(X_train_scaled, y_train)
lr_train_time = time.time() - t0
lr_model = lr_grid.best_estimator_
print(f"  Best C: {lr_grid.best_params_['C']}")
print(f"  Best CV accuracy: {lr_grid.best_score_:.4f}")

t0 = time.time()
lr_pred = lr_model.predict(X_test_scaled)
lr_prob = lr_model.predict_proba(X_test_scaled)[:, 1]
lr_infer_time = (time.time() - t0) / len(X_test_scaled) * 1000

results["Logistic Regression"] = {
    "accuracy": accuracy_score(y_test, lr_pred),
    "precision": precision_score(y_test, lr_pred),
    "recall": recall_score(y_test, lr_pred),
    "f1": f1_score(y_test, lr_pred),
    "roc_auc": roc_auc_score(y_test, lr_prob),
    "train_time": lr_train_time,
    "inference_ms": lr_infer_time,
    "y_pred": lr_pred,
    "y_prob": lr_prob,
}
print(f"  Accuracy: {results['Logistic Regression']['accuracy']:.4f}")
print(f"  F1-Score: {results['Logistic Regression']['f1']:.4f}")
print(f"  ROC-AUC:  {results['Logistic Regression']['roc_auc']:.4f}")
print(f"  Train time: {lr_train_time:.3f}s")

# --- 4b. Random Forest (extensive search + class_weight='balanced_subsample') ---
print("\n  --- Random Forest ---")
rf_base = RandomForestClassifier(random_state=RANDOM_STATE, class_weight="balanced_subsample")
rf_param_dist = {
    "n_estimators": [100, 200, 300, 500],
    "max_depth": [5, 7, 10, 15, 20, None],
    "min_samples_split": [2, 3, 5, 10],
    "min_samples_leaf": [1, 2, 3, 4],
    "max_features": ["sqrt", "log2"],
}
rf_search = RandomizedSearchCV(
    rf_base, rf_param_dist, n_iter=80, cv=5, scoring="accuracy",
    random_state=RANDOM_STATE, n_jobs=-1, verbose=0
)
t0 = time.time()
rf_search.fit(X_train_scaled, y_train)
rf_train_time = time.time() - t0
rf_model = rf_search.best_estimator_

print(f"  Best params: {rf_search.best_params_}")
print(f"  Best CV accuracy: {rf_search.best_score_:.4f}")

t0 = time.time()
rf_pred = rf_model.predict(X_test_scaled)
rf_prob = rf_model.predict_proba(X_test_scaled)[:, 1]
rf_infer_time = (time.time() - t0) / len(X_test_scaled) * 1000

results["Random Forest"] = {
    "accuracy": accuracy_score(y_test, rf_pred),
    "precision": precision_score(y_test, rf_pred),
    "recall": recall_score(y_test, rf_pred),
    "f1": f1_score(y_test, rf_pred),
    "roc_auc": roc_auc_score(y_test, rf_prob),
    "train_time": rf_train_time,
    "inference_ms": rf_infer_time,
    "y_pred": rf_pred,
    "y_prob": rf_prob,
    "best_params": rf_search.best_params_,
}
print(f"  Accuracy: {results['Random Forest']['accuracy']:.4f}")
print(f"  F1-Score: {results['Random Forest']['f1']:.4f}")
print(f"  ROC-AUC:  {results['Random Forest']['roc_auc']:.4f}")
print(f"  Train time: {rf_train_time:.3f}s")

# --- 4c. ANN / MLP ---
print("\n  --- Artificial Neural Network (MLP) ---")

# Oversample minority class with noise for better ANN training
minority_mask = y_train == 1
majority_mask = y_train == 0
n_majority = majority_mask.sum()
n_minority = minority_mask.sum()

X_minority = X_train_scaled[minority_mask]
n_copies_needed = n_majority - n_minority
if n_copies_needed > 0:
    rng = np.random.RandomState(RANDOM_STATE)
    indices = rng.choice(n_minority, size=n_copies_needed, replace=True)
    X_synthetic = X_minority[indices] + rng.normal(0, 0.05, size=(n_copies_needed, X_minority.shape[1]))
    y_synthetic = np.ones(n_copies_needed, dtype=int)

    X_train_balanced = np.vstack([X_train_scaled, X_synthetic])
    y_train_balanced = np.hstack([y_train, y_synthetic])
    print(f"  SMOTE-style oversampling: {n_minority} -> {n_majority} minority samples")
else:
    X_train_balanced = X_train_scaled
    y_train_balanced = y_train

mlp_model = MLPClassifier(
    hidden_layer_sizes=(128, 64, 32),
    activation="relu",
    solver="adam",
    learning_rate="adaptive",
    learning_rate_init=0.001,
    max_iter=500,
    early_stopping=True,
    validation_fraction=0.15,
    n_iter_no_change=25,
    batch_size=32,
    alpha=0.0005,  # L2 regularisation
    random_state=RANDOM_STATE,
    verbose=False,
)

t0 = time.time()
mlp_model.fit(X_train_balanced, y_train_balanced)
ann_train_time = time.time() - t0

t0 = time.time()
ann_pred = mlp_model.predict(X_test_scaled)
ann_prob = mlp_model.predict_proba(X_test_scaled)[:, 1]
ann_infer_time = (time.time() - t0) / len(X_test_scaled) * 1000

results["ANN (MLP)"] = {
    "accuracy": accuracy_score(y_test, ann_pred),
    "precision": precision_score(y_test, ann_pred),
    "recall": recall_score(y_test, ann_pred),
    "f1": f1_score(y_test, ann_pred),
    "roc_auc": roc_auc_score(y_test, ann_prob),
    "train_time": ann_train_time,
    "inference_ms": ann_infer_time,
    "y_pred": ann_pred,
    "y_prob": ann_prob,
    "loss_curve": mlp_model.loss_curve_,
    "val_scores": mlp_model.validation_scores_ if hasattr(mlp_model, 'validation_scores_') else None,
    "n_iter": mlp_model.n_iter_,
}
print(f"  Accuracy: {results['ANN (MLP)']['accuracy']:.4f}")
print(f"  F1-Score: {results['ANN (MLP)']['f1']:.4f}")
print(f"  ROC-AUC:  {results['ANN (MLP)']['roc_auc']:.4f}")
print(f"  Train time: {ann_train_time:.3f}s  |  Epochs: {mlp_model.n_iter_}")

# ======================================================================
# 5. CROSS-VALIDATION (5-Fold Stratified)
# ======================================================================
print("\n[5/9] Running 5-fold stratified cross-validation...")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
scoring = ["accuracy", "f1", "roc_auc"]

cv_results = {}
for name, model in [
    ("Logistic Regression", LogisticRegression(
        C=lr_grid.best_params_["C"], max_iter=2000,
        random_state=RANDOM_STATE, class_weight="balanced"
    )),
    ("Random Forest", RandomForestClassifier(
        **{k: v for k, v in rf_search.best_params_.items()},
        random_state=RANDOM_STATE, class_weight="balanced_subsample"
    )),
    ("ANN (MLP)", MLPClassifier(
        hidden_layer_sizes=(128, 64, 32), activation="relu", solver="adam",
        learning_rate="adaptive", learning_rate_init=0.001, max_iter=500,
        early_stopping=True, validation_fraction=0.15, n_iter_no_change=25,
        batch_size=32, alpha=0.0005, random_state=RANDOM_STATE, verbose=False
    )),
]:
    cv_scores = cross_validate(model, X_train_scaled, y_train,
                                cv=cv, scoring=scoring, n_jobs=-1)
    cv_results[name] = {
        "cv_accuracy_mean": cv_scores["test_accuracy"].mean(),
        "cv_accuracy_std": cv_scores["test_accuracy"].std(),
        "cv_f1_mean": cv_scores["test_f1"].mean(),
        "cv_f1_std": cv_scores["test_f1"].std(),
        "cv_roc_auc_mean": cv_scores["test_roc_auc"].mean(),
        "cv_roc_auc_std": cv_scores["test_roc_auc"].std(),
    }
    print(f"  {name:25s}  CV-Acc={cv_results[name]['cv_accuracy_mean']:.4f}+/-{cv_results[name]['cv_accuracy_std']:.4f}  "
          f"CV-F1={cv_results[name]['cv_f1_mean']:.4f}+/-{cv_results[name]['cv_f1_std']:.4f}  "
          f"CV-AUC={cv_results[name]['cv_roc_auc_mean']:.4f}+/-{cv_results[name]['cv_roc_auc_std']:.4f}")

# ======================================================================
# 6. EVALUATION FIGURES
# ======================================================================
print("\n[6/9] Generating evaluation figures...")

model_names = ["Logistic Regression", "Random Forest", "ANN (MLP)"]
color_list = [COLORS["LR"], COLORS["RF"], COLORS["ANN"]]

# --- 6a. Confusion Matrices ---
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for i, name in enumerate(model_names):
    cm = confusion_matrix(y_test, results[name]["y_pred"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[i],
                xticklabels=["No Diabetes", "Diabetes"],
                yticklabels=["No Diabetes", "Diabetes"],
                cbar=False, annot_kws={"size": 16})
    axes[i].set_title(name, fontsize=14, fontweight="bold")
    axes[i].set_xlabel("Predicted", fontsize=12)
    axes[i].set_ylabel("Actual", fontsize=12)
fig.suptitle("Confusion Matrices -- All Models", fontsize=16, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "confusion_matrices.png"), dpi=150)
plt.close()
print("  [OK] confusion_matrices.png")

# --- 6b. ROC Curves ---
fig, ax = plt.subplots(figsize=(8, 7))
for i, name in enumerate(model_names):
    fpr, tpr, _ = roc_curve(y_test, results[name]["y_prob"])
    auc_val = results[name]["roc_auc"]
    ax.plot(fpr, tpr, color=color_list[i], linewidth=2.5,
            label=f"{name} (AUC={auc_val:.3f})")
ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5, label="Random Classifier")
ax.set_xlabel("False Positive Rate", fontsize=13)
ax.set_ylabel("True Positive Rate", fontsize=13)
ax.set_title("ROC Curves -- Model Comparison", fontsize=16, fontweight="bold")
ax.legend(fontsize=11, loc="lower right")
ax.set_xlim([0, 1])
ax.set_ylim([0, 1.02])
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "roc_curves.png"), dpi=150)
plt.close()
print("  [OK] roc_curves.png")

# --- 6c. Model Performance Comparison ---
metrics_to_plot = ["accuracy", "precision", "recall", "f1", "roc_auc"]
metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]

fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(metrics_to_plot))
width = 0.25

for i, name in enumerate(model_names):
    values = [results[name][m] for m in metrics_to_plot]
    bars = ax.bar(x + i * width, values, width, label=name, color=color_list[i],
                  edgecolor="white", alpha=0.9)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008,
                f"{val:.3f}", ha="center", fontsize=8, fontweight="bold")

ax.set_xlabel("Metric", fontsize=13)
ax.set_ylabel("Score", fontsize=13)
ax.set_title("Model Performance Comparison", fontsize=16, fontweight="bold")
ax.set_xticks(x + width)
ax.set_xticklabels(metric_labels, fontsize=11)
ax.set_ylim(0, 1.12)
ax.legend(fontsize=11)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "model_performance_comparison.png"), dpi=150)
plt.close()
print("  [OK] model_performance_comparison.png")

# --- 6d. MLP Learning Curve ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

loss_curve = results["ANN (MLP)"]["loss_curve"]
ax1.plot(range(1, len(loss_curve) + 1), loss_curve, color="#3B82F6", linewidth=2, label="Training Loss")
ax1.set_xlabel("Epoch", fontsize=12)
ax1.set_ylabel("Loss", fontsize=12)
ax1.set_title("ANN Training Loss Curve", fontsize=14, fontweight="bold")
ax1.legend(fontsize=11)
ax1.grid(alpha=0.3)

val_scores = results["ANN (MLP)"]["val_scores"]
if val_scores:
    ax2.plot(range(1, len(val_scores) + 1), val_scores, color="#10B981", linewidth=2, label="Validation Score")
    ax2.set_xlabel("Epoch", fontsize=12)
    ax2.set_ylabel("Accuracy", fontsize=12)
    ax2.set_title("ANN Validation Accuracy", fontsize=14, fontweight="bold")
    ax2.legend(fontsize=11)
    ax2.grid(alpha=0.3)
else:
    train_sizes, train_scores, val_scores_lc = learning_curve(
        mlp_model, X_train_scaled, y_train, cv=5,
        train_sizes=np.linspace(0.2, 1.0, 8), scoring="accuracy", n_jobs=-1
    )
    ax2.plot(train_sizes, train_scores.mean(axis=1), color="#3B82F6", linewidth=2, label="Train Accuracy")
    ax2.plot(train_sizes, val_scores_lc.mean(axis=1), color="#10B981", linewidth=2, label="Val Accuracy")
    ax2.fill_between(train_sizes,
                      train_scores.mean(axis=1) - train_scores.std(axis=1),
                      train_scores.mean(axis=1) + train_scores.std(axis=1),
                      alpha=0.15, color="#3B82F6")
    ax2.fill_between(train_sizes,
                      val_scores_lc.mean(axis=1) - val_scores_lc.std(axis=1),
                      val_scores_lc.mean(axis=1) + val_scores_lc.std(axis=1),
                      alpha=0.15, color="#10B981")
    ax2.set_xlabel("Training Set Size", fontsize=12)
    ax2.set_ylabel("Accuracy", fontsize=12)
    ax2.set_title("ANN Learning Curve (5-Fold CV)", fontsize=14, fontweight="bold")
    ax2.legend(fontsize=11)
    ax2.grid(alpha=0.3)

fig.suptitle("ANN (MLP) Training Dynamics", fontsize=16, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "mlp_learning_curve.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  [OK] mlp_learning_curve.png")

# --- 6e. Random Forest Feature Importance ---
importances = rf_model.feature_importances_
sorted_idx = np.argsort(importances)
fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.barh(range(len(sorted_idx)), importances[sorted_idx],
               color="#10B981", edgecolor="white", alpha=0.9)
ax.set_yticks(range(len(sorted_idx)))
ax.set_yticklabels([feature_cols[i].replace("_", " ").title() for i in sorted_idx], fontsize=11)
ax.set_xlabel("Importance", fontsize=13)
ax.set_title("Random Forest -- Feature Importances", fontsize=16, fontweight="bold")
for bar, val in zip(bars, importances[sorted_idx]):
    ax.text(val + 0.003, bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}", va="center", fontsize=10, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "rf_feature_importance.png"), dpi=150)
plt.close()
print("  [OK] rf_feature_importance.png")

# --- 6f. Inference Latency Comparison ---
fig, ax = plt.subplots(figsize=(8, 5))
latencies = [results[name]["inference_ms"] for name in model_names]
bars = ax.bar(model_names, latencies, color=color_list, edgecolor="white", width=0.5)
for bar, val in zip(bars, latencies):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(latencies) * 0.02,
            f"{val:.4f} ms", ha="center", fontsize=11, fontweight="bold")
ax.set_ylabel("Inference Time (ms per sample)", fontsize=13)
ax.set_title("Inference Latency Comparison", fontsize=16, fontweight="bold")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "inference_latency_comparison.png"), dpi=150)
plt.close()
print("  [OK] inference_latency_comparison.png")

# --- 6g. Training Time Comparison ---
fig, ax = plt.subplots(figsize=(8, 5))
train_times = [results[name]["train_time"] for name in model_names]
bars = ax.bar(model_names, train_times, color=color_list, edgecolor="white", width=0.5)
for bar, val in zip(bars, train_times):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(train_times) * 0.02,
            f"{val:.2f}s", ha="center", fontsize=11, fontweight="bold")
ax.set_ylabel("Training Time (seconds)", fontsize=13)
ax.set_title("Training Time Comparison", fontsize=16, fontweight="bold")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "training_time_comparison.png"), dpi=150)
plt.close()
print("  [OK] training_time_comparison.png")

# --- 6h. Cross-Validation Comparison Chart ---
fig, ax = plt.subplots(figsize=(10, 6))
cv_metrics = ["cv_accuracy_mean", "cv_f1_mean", "cv_roc_auc_mean"]
cv_labels = ["CV Accuracy", "CV F1-Score", "CV ROC-AUC"]
x = np.arange(len(cv_metrics))
width = 0.25

for i, name in enumerate(model_names):
    values = [cv_results[name][m] for m in cv_metrics]
    errors = [cv_results[name][m.replace("mean", "std")] for m in cv_metrics]
    bars = ax.bar(x + i * width, values, width, yerr=errors, capsize=4,
                  label=name, color=color_list[i], edgecolor="white", alpha=0.9)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{val:.3f}", ha="center", fontsize=9, fontweight="bold")

ax.set_ylabel("Score", fontsize=13)
ax.set_title("5-Fold Stratified Cross-Validation Results", fontsize=16, fontweight="bold")
ax.set_xticks(x + width)
ax.set_xticklabels(cv_labels, fontsize=11)
ax.set_ylim(0, 1.15)
ax.legend(fontsize=11)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "cross_validation_comparison.png"), dpi=150)
plt.close()
print("  [OK] cross_validation_comparison.png")

# ======================================================================
# 7. SAVE METRICS
# ======================================================================
print("\n[7/9] Saving metrics...")

metrics_export = {}
for name in model_names:
    metrics_export[name] = {
        "accuracy": round(results[name]["accuracy"], 4),
        "precision": round(results[name]["precision"], 4),
        "recall": round(results[name]["recall"], 4),
        "f1": round(results[name]["f1"], 4),
        "roc_auc": round(results[name]["roc_auc"], 4),
        "train_time_s": round(results[name]["train_time"], 3),
        "inference_ms_per_sample": round(results[name]["inference_ms"], 4),
        "cv_accuracy": f"{cv_results[name]['cv_accuracy_mean']:.4f}+/-{cv_results[name]['cv_accuracy_std']:.4f}",
        "cv_f1": f"{cv_results[name]['cv_f1_mean']:.4f}+/-{cv_results[name]['cv_f1_std']:.4f}",
        "cv_roc_auc": f"{cv_results[name]['cv_roc_auc_mean']:.4f}+/-{cv_results[name]['cv_roc_auc_std']:.4f}",
    }
    if "best_params" in results[name]:
        params = {}
        for k, v in results[name]["best_params"].items():
            if isinstance(v, (np.integer,)):
                params[k] = int(v)
            elif isinstance(v, (np.floating,)):
                params[k] = float(v)
            elif v is None:
                params[k] = None
            else:
                params[k] = v
        metrics_export[name]["best_params"] = params

with open(os.path.join(JSON_DIR, "metrics.json"), "w") as f:
    json.dump(metrics_export, f, indent=2)
print("  [OK] results/json/metrics.json")

# ======================================================================
# 8. SAVE CLASSIFICATION REPORTS
# ======================================================================
print("\n[8/9] Saving classification reports...")

for name in model_names:
    report = classification_report(y_test, results[name]["y_pred"],
                                   target_names=["No Diabetes", "Diabetes"])
    safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    path = os.path.join(TABLES_DIR, f"{safe_name}_report.txt")
    with open(path, "w") as f:
        f.write(f"Classification Report: {name}\n")
        f.write("=" * 55 + "\n")
        f.write(report)
    print(f"  [OK] {safe_name}_report.txt")

# ======================================================================
# 9. SUMMARY
# ======================================================================
print("\n[9/9] Final Summary")
print("=" * 70)
print(f"{'Model':<25} {'Accuracy':>10} {'F1':>8} {'ROC-AUC':>9} {'Train(s)':>10} {'Infer(ms)':>10}")
print("-" * 70)
for name in model_names:
    r = results[name]
    print(f"{name:<25} {r['accuracy']:>10.4f} {r['f1']:>8.4f} {r['roc_auc']:>9.4f} "
          f"{r['train_time']:>10.3f} {r['inference_ms']:>10.4f}")
print("-" * 70)

best_model = max(model_names, key=lambda n: results[n]["f1"])
print(f"\n>> Best Model (by F1-Score): {best_model}")
print(f"   F1={results[best_model]['f1']:.4f}  |  Accuracy={results[best_model]['accuracy']:.4f}  |  ROC-AUC={results[best_model]['roc_auc']:.4f}")

print(f"\n>> All outputs saved to: {os.path.join(BASE_DIR, 'results')}")
print(f"   Figures:  {len(os.listdir(FIGURES_DIR))} files")
print(f"   Metrics:  {len(os.listdir(JSON_DIR))} files")
print(f"   Tables:   {len(os.listdir(TABLES_DIR))} files")
print("=" * 70)
