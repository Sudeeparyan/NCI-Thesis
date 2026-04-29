"""
Script to create diabetes_prediction.ipynb from the Python source code.
This creates a well-structured Jupyter notebook with markdown documentation cells.
"""

import json
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def make_code_cell(source_lines):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source_lines
    }

def make_md_cell(source_lines):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source_lines
    }

cells = []

# ============================================================
# Cell 1: Title Markdown
# ============================================================
cells.append(make_md_cell([
    "# Diabetes Risk Prediction using Machine Learning and Deep Learning\n",
    "\n",
    "**Mastan Vali Shaik** — x24226807 — NCI  \n",
    "H9MLAI: Machine Learning  \n",
    "National College of Ireland\n",
    "\n",
    "---\n",
    "\n",
    "This notebook:\n",
    "1. Loads the Pima Indians Diabetes Dataset\n",
    "2. Performs exploratory data analysis (EDA)\n",
    "3. Pre-processes data (zero-value imputation, scaling, train/test split)\n",
    "4. Trains Logistic Regression, Random Forest, and ANN (MLP) models\n",
    "5. Evaluates all models (Accuracy, Precision, Recall, F1, ROC-AUC, time)\n",
    "6. Performs 5-fold stratified cross-validation for robust estimates\n",
    "7. Saves all figures, metrics, and classification reports to `results/`"
]))

# ============================================================
# Cell 2: Install & Import Libraries
# ============================================================
cells.append(make_md_cell([
    "## 0. Setup & Imports\n",
    "Install required libraries and import all necessary modules."
]))

cells.append(make_code_cell([
    "# Install required libraries (uncomment if needed)\n",
    "# !pip install numpy pandas matplotlib seaborn scikit-learn\n",
    "\n",
    "import os\n",
    "import json\n",
    "import time\n",
    "import warnings\n",
    "import numpy as np\n",
    "import pandas as pd\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "\n",
    "from sklearn.model_selection import (\n",
    "    train_test_split, RandomizedSearchCV, GridSearchCV,\n",
    "    learning_curve, StratifiedKFold, cross_validate, cross_val_predict\n",
    ")\n",
    "from sklearn.preprocessing import StandardScaler\n",
    "from sklearn.linear_model import LogisticRegression\n",
    "from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier\n",
    "from sklearn.neural_network import MLPClassifier\n",
    "from sklearn.metrics import (\n",
    "    accuracy_score, precision_score, recall_score, f1_score,\n",
    "    roc_auc_score, roc_curve, confusion_matrix, classification_report\n",
    ")\n",
    "\n",
    "warnings.filterwarnings(\"ignore\")\n",
    "print(\"All libraries imported successfully!\")"
]))

# ============================================================
# Cell 3: Configuration
# ============================================================
cells.append(make_md_cell([
    "## 1. Configuration\n",
    "Set file paths, random seed, plot style, and create output directories."
]))

cells.append(make_code_cell([
    "# Configuration\n",
    "DATA_PATH = os.path.join(\"data\", \"pima_indians_diabetes.csv\")\n",
    "FIGURES_DIR = os.path.join(\"results\", \"figures\")\n",
    "JSON_DIR = os.path.join(\"results\", \"json\")\n",
    "TABLES_DIR = os.path.join(\"results\", \"tables\")\n",
    "\n",
    "RANDOM_STATE = 73\n",
    "np.random.seed(RANDOM_STATE)\n",
    "\n",
    "# Style\n",
    "plt.style.use(\"seaborn-v0_8-darkgrid\")\n",
    "COLORS = {\"LR\": \"#3B82F6\", \"RF\": \"#10B981\", \"ANN\": \"#F59E0B\"}\n",
    "\n",
    "# Create output directories\n",
    "for d in [FIGURES_DIR, JSON_DIR, TABLES_DIR]:\n",
    "    os.makedirs(d, exist_ok=True)\n",
    "\n",
    "print(\"=\" * 70)\n",
    "print(\"  DIABETES RISK PREDICTION PIPELINE\")\n",
    "print(\"  Mastan Vali Shaik | x24226807 | NCI\")\n",
    "print(\"=\" * 70)"
]))

# ============================================================
# Cell 4: Data Loading
# ============================================================
cells.append(make_md_cell([
    "## 2. Data Loading\n",
    "Load the Pima Indians Diabetes Dataset and display basic information."
]))

cells.append(make_code_cell([
    "print(\"[1/9] Loading dataset...\")\n",
    "df = pd.read_csv(DATA_PATH)\n",
    "print(f\"  Dataset shape: {df.shape}\")\n",
    "print(f\"  Features: {list(df.columns[:-1])}\")\n",
    "print(f\"  Target: '{df.columns[-1]}' -- {df['outcome'].value_counts().to_dict()}\")\n",
    "print()\n",
    "df.head(10)"
]))

cells.append(make_code_cell([
    "# Descriptive statistics\n",
    "df.describe()"
]))

# ============================================================
# Cell 5: EDA - Class Distribution
# ============================================================
cells.append(make_md_cell([
    "## 3. Exploratory Data Analysis (EDA)\n",
    "\n",
    "### 3.1 Class Distribution\n",
    "Visualise the balance between diabetic and non-diabetic outcomes."
]))

cells.append(make_code_cell([
    "fig, ax = plt.subplots(figsize=(8, 5))\n",
    "counts = df[\"outcome\"].value_counts()\n",
    "bars = ax.bar([\"No Diabetes (0)\", \"Diabetes (1)\"], counts.values,\n",
    "              color=[\"#3B82F6\", \"#EF4444\"], edgecolor=\"white\", width=0.5)\n",
    "for bar, val in zip(bars, counts.values):\n",
    "    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 8,\n",
    "            f\"{val}\\n({val/len(df)*100:.1f}%)\", ha=\"center\", fontsize=12, fontweight=\"bold\")\n",
    "ax.set_title(\"Target Class Distribution\", fontsize=16, fontweight=\"bold\")\n",
    "ax.set_ylabel(\"Count\", fontsize=13)\n",
    "ax.set_ylim(0, max(counts.values) * 1.2)\n",
    "plt.tight_layout()\n",
    "plt.savefig(os.path.join(FIGURES_DIR, \"class_distribution.png\"), dpi=150)\n",
    "plt.show()\n",
    "print(\"  [OK] class_distribution.png saved\")"
]))

# ============================================================
# Cell 6: EDA - Feature Distributions
# ============================================================
cells.append(make_md_cell([
    "### 3.2 Feature Distributions\n",
    "Histogram distributions for each of the 8 clinical features."
]))

cells.append(make_code_cell([
    "feature_cols = df.columns[:-1]\n",
    "fig, axes = plt.subplots(2, 4, figsize=(18, 9))\n",
    "for i, col in enumerate(feature_cols):\n",
    "    ax = axes[i // 4][i % 4]\n",
    "    ax.hist(df[col], bins=30, color=\"#3B82F6\", edgecolor=\"white\", alpha=0.85)\n",
    "    ax.set_title(col.replace(\"_\", \" \").title(), fontsize=12, fontweight=\"bold\")\n",
    "    ax.set_ylabel(\"Frequency\")\n",
    "    ax.axvline(df[col].mean(), color=\"#EF4444\", linestyle=\"--\", linewidth=1.5, label=f\"Mean: {df[col].mean():.1f}\")\n",
    "    ax.legend(fontsize=8)\n",
    "fig.suptitle(\"Feature Distributions -- Pima Indians Diabetes Dataset\", fontsize=16, fontweight=\"bold\", y=1.01)\n",
    "plt.tight_layout()\n",
    "plt.savefig(os.path.join(FIGURES_DIR, \"feature_distributions.png\"), dpi=150, bbox_inches=\"tight\")\n",
    "plt.show()\n",
    "print(\"  [OK] feature_distributions.png saved\")"
]))

# ============================================================
# Cell 7: EDA - Correlation Heatmap
# ============================================================
cells.append(make_md_cell([
    "### 3.3 Correlation Heatmap\n",
    "Examine pairwise correlations between all features and the target."
]))

cells.append(make_code_cell([
    "fig, ax = plt.subplots(figsize=(10, 8))\n",
    "corr = df.corr()\n",
    "mask = np.triu(np.ones_like(corr, dtype=bool))\n",
    "sns.heatmap(corr, mask=mask, annot=True, fmt=\".2f\", cmap=\"RdBu_r\",\n",
    "            center=0, vmin=-1, vmax=1, square=True, linewidths=0.5,\n",
    "            cbar_kws={\"shrink\": 0.8}, ax=ax)\n",
    "ax.set_title(\"Feature Correlation Matrix\", fontsize=16, fontweight=\"bold\")\n",
    "plt.tight_layout()\n",
    "plt.savefig(os.path.join(FIGURES_DIR, \"correlation_heatmap.png\"), dpi=150)\n",
    "plt.show()\n",
    "print(\"  [OK] correlation_heatmap.png saved\")"
]))

# ============================================================
# Cell 8: EDA - Box Plots
# ============================================================
cells.append(make_md_cell([
    "### 3.4 Feature Distributions by Outcome\n",
    "Box plots showing how each feature differs between diabetic and non-diabetic patients."
]))

cells.append(make_code_cell([
    "fig, axes = plt.subplots(2, 4, figsize=(18, 9))\n",
    "for i, col in enumerate(feature_cols):\n",
    "    ax = axes[i // 4][i % 4]\n",
    "    df.boxplot(column=col, by=\"outcome\", ax=ax,\n",
    "               patch_artist=True,\n",
    "               boxprops=dict(facecolor=\"#3B82F6\", alpha=0.6),\n",
    "               medianprops=dict(color=\"#EF4444\", linewidth=2))\n",
    "    ax.set_title(col.replace(\"_\", \" \").title(), fontsize=12, fontweight=\"bold\")\n",
    "    ax.set_xlabel(\"Outcome\")\n",
    "    ax.set_ylabel(col)\n",
    "fig.suptitle(\"Feature Distributions by Diabetes Outcome\", fontsize=16, fontweight=\"bold\")\n",
    "plt.tight_layout()\n",
    "plt.savefig(os.path.join(FIGURES_DIR, \"features_by_outcome.png\"), dpi=150, bbox_inches=\"tight\")\n",
    "plt.show()\n",
    "print(\"  [OK] features_by_outcome.png saved\")"
]))

# ============================================================
# Cell 9: Preprocessing
# ============================================================
cells.append(make_md_cell([
    "## 4. Data Preprocessing\n",
    "\n",
    "Steps:\n",
    "- **Zero-value imputation:** Replace biologically impossible zeros with median values\n",
    "- **Stratified train/test split:** 80/20 split preserving class distribution\n",
    "- **Standard scaling:** Fit on training data only to prevent data leakage"
]))

cells.append(make_code_cell([
    "print(\"[3/9] Preprocessing data...\")\n",
    "\n",
    "# Handle biologically impossible zero values with median imputation\n",
    "zero_cols = [\"glucose\", \"blood_pressure\", \"skin_thickness\", \"insulin\", \"bmi\"]\n",
    "for col in zero_cols:\n",
    "    median_val = df.loc[df[col] != 0, col].median()\n",
    "    n_zeros = (df[col] == 0).sum()\n",
    "    df[col] = df[col].replace(0, median_val)\n",
    "    if n_zeros > 0:\n",
    "        print(f\"  Imputed {n_zeros} zero values in '{col}' with median={median_val:.1f}\")\n",
    "\n",
    "# Separate features and target\n",
    "X = df[feature_cols].values\n",
    "y = df[\"outcome\"].values\n",
    "\n",
    "# Split: 80/20 stratified split\n",
    "X_train, X_test, y_train, y_test = train_test_split(\n",
    "    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y\n",
    ")\n",
    "\n",
    "print(f\"  Train set: {X_train.shape[0]} samples\")\n",
    "print(f\"  Test set:  {X_test.shape[0]} samples\")\n",
    "\n",
    "# Standard scaling -- FIT on training data ONLY\n",
    "scaler = StandardScaler()\n",
    "X_train_scaled = scaler.fit_transform(X_train)\n",
    "X_test_scaled = scaler.transform(X_test)\n",
    "print(\"  Scaling complete (fitted on training data only)\")"
]))

# ============================================================
# Cell 10: Model Training - Logistic Regression
# ============================================================
cells.append(make_md_cell([
    "## 5. Model Training\n",
    "\n",
    "### 5.1 Logistic Regression\n",
    "Linear baseline with class-weight balancing and GridSearchCV for regularisation parameter C."
]))

cells.append(make_code_cell([
    "print(\"[4/9] Training models...\")\n",
    "results = {}\n",
    "\n",
    "# --- Logistic Regression ---\n",
    "print(\"\\n  --- Logistic Regression ---\")\n",
    "lr_params = {\n",
    "    \"C\": [0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0],\n",
    "}\n",
    "lr_grid = GridSearchCV(\n",
    "    LogisticRegression(max_iter=2000, random_state=RANDOM_STATE,\n",
    "                       class_weight=\"balanced\", solver=\"lbfgs\"),\n",
    "    lr_params, cv=5, scoring=\"accuracy\", n_jobs=-1, verbose=0\n",
    ")\n",
    "t0 = time.time()\n",
    "lr_grid.fit(X_train_scaled, y_train)\n",
    "lr_train_time = time.time() - t0\n",
    "lr_model = lr_grid.best_estimator_\n",
    "print(f\"  Best C: {lr_grid.best_params_['C']}\")\n",
    "print(f\"  Best CV accuracy: {lr_grid.best_score_:.4f}\")\n",
    "\n",
    "t0 = time.time()\n",
    "lr_pred = lr_model.predict(X_test_scaled)\n",
    "lr_prob = lr_model.predict_proba(X_test_scaled)[:, 1]\n",
    "lr_infer_time = (time.time() - t0) / len(X_test_scaled) * 1000\n",
    "\n",
    "results[\"Logistic Regression\"] = {\n",
    "    \"accuracy\": accuracy_score(y_test, lr_pred),\n",
    "    \"precision\": precision_score(y_test, lr_pred),\n",
    "    \"recall\": recall_score(y_test, lr_pred),\n",
    "    \"f1\": f1_score(y_test, lr_pred),\n",
    "    \"roc_auc\": roc_auc_score(y_test, lr_prob),\n",
    "    \"train_time\": lr_train_time,\n",
    "    \"inference_ms\": lr_infer_time,\n",
    "    \"y_pred\": lr_pred,\n",
    "    \"y_prob\": lr_prob,\n",
    "}\n",
    "print(f\"  Accuracy: {results['Logistic Regression']['accuracy']:.4f}\")\n",
    "print(f\"  F1-Score: {results['Logistic Regression']['f1']:.4f}\")\n",
    "print(f\"  ROC-AUC:  {results['Logistic Regression']['roc_auc']:.4f}\")\n",
    "print(f\"  Train time: {lr_train_time:.3f}s\")"
]))

# ============================================================
# Cell 11: Model Training - Random Forest
# ============================================================
cells.append(make_md_cell([
    "### 5.2 Random Forest\n",
    "Non-linear ensemble method with RandomizedSearchCV (80 combinations) and balanced subsampling."
]))

cells.append(make_code_cell([
    "print(\"  --- Random Forest ---\")\n",
    "rf_base = RandomForestClassifier(random_state=RANDOM_STATE, class_weight=\"balanced_subsample\")\n",
    "rf_param_dist = {\n",
    "    \"n_estimators\": [100, 200, 300, 500],\n",
    "    \"max_depth\": [5, 7, 10, 15, 20, None],\n",
    "    \"min_samples_split\": [2, 3, 5, 10],\n",
    "    \"min_samples_leaf\": [1, 2, 3, 4],\n",
    "    \"max_features\": [\"sqrt\", \"log2\"],\n",
    "}\n",
    "rf_search = RandomizedSearchCV(\n",
    "    rf_base, rf_param_dist, n_iter=80, cv=5, scoring=\"accuracy\",\n",
    "    random_state=RANDOM_STATE, n_jobs=-1, verbose=0\n",
    ")\n",
    "t0 = time.time()\n",
    "rf_search.fit(X_train_scaled, y_train)\n",
    "rf_train_time = time.time() - t0\n",
    "rf_model = rf_search.best_estimator_\n",
    "\n",
    "print(f\"  Best params: {rf_search.best_params_}\")\n",
    "print(f\"  Best CV accuracy: {rf_search.best_score_:.4f}\")\n",
    "\n",
    "t0 = time.time()\n",
    "rf_pred = rf_model.predict(X_test_scaled)\n",
    "rf_prob = rf_model.predict_proba(X_test_scaled)[:, 1]\n",
    "rf_infer_time = (time.time() - t0) / len(X_test_scaled) * 1000\n",
    "\n",
    "results[\"Random Forest\"] = {\n",
    "    \"accuracy\": accuracy_score(y_test, rf_pred),\n",
    "    \"precision\": precision_score(y_test, rf_pred),\n",
    "    \"recall\": recall_score(y_test, rf_pred),\n",
    "    \"f1\": f1_score(y_test, rf_pred),\n",
    "    \"roc_auc\": roc_auc_score(y_test, rf_prob),\n",
    "    \"train_time\": rf_train_time,\n",
    "    \"inference_ms\": rf_infer_time,\n",
    "    \"y_pred\": rf_pred,\n",
    "    \"y_prob\": rf_prob,\n",
    "    \"best_params\": rf_search.best_params_,\n",
    "}\n",
    "print(f\"  Accuracy: {results['Random Forest']['accuracy']:.4f}\")\n",
    "print(f\"  F1-Score: {results['Random Forest']['f1']:.4f}\")\n",
    "print(f\"  ROC-AUC:  {results['Random Forest']['roc_auc']:.4f}\")\n",
    "print(f\"  Train time: {rf_train_time:.3f}s\")"
]))

# ============================================================
# Cell 12: Model Training - ANN
# ============================================================
cells.append(make_md_cell([
    "### 5.3 Artificial Neural Network (MLP)\n",
    "Deep learning model with SMOTE-style oversampling, adaptive learning rate, and early stopping."
]))

cells.append(make_code_cell([
    "print(\"  --- Artificial Neural Network (MLP) ---\")\n",
    "\n",
    "# Oversample minority class with noise for better ANN training\n",
    "minority_mask = y_train == 1\n",
    "majority_mask = y_train == 0\n",
    "n_majority = majority_mask.sum()\n",
    "n_minority = minority_mask.sum()\n",
    "\n",
    "X_minority = X_train_scaled[minority_mask]\n",
    "n_copies_needed = n_majority - n_minority\n",
    "if n_copies_needed > 0:\n",
    "    rng = np.random.RandomState(RANDOM_STATE)\n",
    "    indices = rng.choice(n_minority, size=n_copies_needed, replace=True)\n",
    "    X_synthetic = X_minority[indices] + rng.normal(0, 0.05, size=(n_copies_needed, X_minority.shape[1]))\n",
    "    y_synthetic = np.ones(n_copies_needed, dtype=int)\n",
    "\n",
    "    X_train_balanced = np.vstack([X_train_scaled, X_synthetic])\n",
    "    y_train_balanced = np.hstack([y_train, y_synthetic])\n",
    "    print(f\"  SMOTE-style oversampling: {n_minority} -> {n_majority} minority samples\")\n",
    "else:\n",
    "    X_train_balanced = X_train_scaled\n",
    "    y_train_balanced = y_train\n",
    "\n",
    "mlp_model = MLPClassifier(\n",
    "    hidden_layer_sizes=(128, 64, 32),\n",
    "    activation=\"relu\",\n",
    "    solver=\"adam\",\n",
    "    learning_rate=\"adaptive\",\n",
    "    learning_rate_init=0.001,\n",
    "    max_iter=500,\n",
    "    early_stopping=True,\n",
    "    validation_fraction=0.15,\n",
    "    n_iter_no_change=25,\n",
    "    batch_size=32,\n",
    "    alpha=0.0005,  # L2 regularisation\n",
    "    random_state=RANDOM_STATE,\n",
    "    verbose=False,\n",
    ")\n",
    "\n",
    "t0 = time.time()\n",
    "mlp_model.fit(X_train_balanced, y_train_balanced)\n",
    "ann_train_time = time.time() - t0\n",
    "\n",
    "t0 = time.time()\n",
    "ann_pred = mlp_model.predict(X_test_scaled)\n",
    "ann_prob = mlp_model.predict_proba(X_test_scaled)[:, 1]\n",
    "ann_infer_time = (time.time() - t0) / len(X_test_scaled) * 1000\n",
    "\n",
    "results[\"ANN (MLP)\"] = {\n",
    "    \"accuracy\": accuracy_score(y_test, ann_pred),\n",
    "    \"precision\": precision_score(y_test, ann_pred),\n",
    "    \"recall\": recall_score(y_test, ann_pred),\n",
    "    \"f1\": f1_score(y_test, ann_pred),\n",
    "    \"roc_auc\": roc_auc_score(y_test, ann_prob),\n",
    "    \"train_time\": ann_train_time,\n",
    "    \"inference_ms\": ann_infer_time,\n",
    "    \"y_pred\": ann_pred,\n",
    "    \"y_prob\": ann_prob,\n",
    "    \"loss_curve\": mlp_model.loss_curve_,\n",
    "    \"val_scores\": mlp_model.validation_scores_ if hasattr(mlp_model, 'validation_scores_') else None,\n",
    "    \"n_iter\": mlp_model.n_iter_,\n",
    "}\n",
    "print(f\"  Accuracy: {results['ANN (MLP)']['accuracy']:.4f}\")\n",
    "print(f\"  F1-Score: {results['ANN (MLP)']['f1']:.4f}\")\n",
    "print(f\"  ROC-AUC:  {results['ANN (MLP)']['roc_auc']:.4f}\")\n",
    "print(f\"  Train time: {ann_train_time:.3f}s  |  Epochs: {mlp_model.n_iter_}\")"
]))

# ============================================================
# Cell 13: Cross-Validation
# ============================================================
cells.append(make_md_cell([
    "## 6. Cross-Validation (5-Fold Stratified)\n",
    "Robust performance estimation using 5-fold stratified cross-validation on the training set."
]))

cells.append(make_code_cell([
    "print(\"[5/9] Running 5-fold stratified cross-validation...\")\n",
    "cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)\n",
    "scoring = [\"accuracy\", \"f1\", \"roc_auc\"]\n",
    "\n",
    "cv_results = {}\n",
    "for name, model in [\n",
    "    (\"Logistic Regression\", LogisticRegression(\n",
    "        C=lr_grid.best_params_[\"C\"], max_iter=2000,\n",
    "        random_state=RANDOM_STATE, class_weight=\"balanced\"\n",
    "    )),\n",
    "    (\"Random Forest\", RandomForestClassifier(\n",
    "        **{k: v for k, v in rf_search.best_params_.items()},\n",
    "        random_state=RANDOM_STATE, class_weight=\"balanced_subsample\"\n",
    "    )),\n",
    "    (\"ANN (MLP)\", MLPClassifier(\n",
    "        hidden_layer_sizes=(128, 64, 32), activation=\"relu\", solver=\"adam\",\n",
    "        learning_rate=\"adaptive\", learning_rate_init=0.001, max_iter=500,\n",
    "        early_stopping=True, validation_fraction=0.15, n_iter_no_change=25,\n",
    "        batch_size=32, alpha=0.0005, random_state=RANDOM_STATE, verbose=False\n",
    "    )),\n",
    "]:\n",
    "    cv_scores = cross_validate(model, X_train_scaled, y_train,\n",
    "                                cv=cv, scoring=scoring, n_jobs=-1)\n",
    "    cv_results[name] = {\n",
    "        \"cv_accuracy_mean\": cv_scores[\"test_accuracy\"].mean(),\n",
    "        \"cv_accuracy_std\": cv_scores[\"test_accuracy\"].std(),\n",
    "        \"cv_f1_mean\": cv_scores[\"test_f1\"].mean(),\n",
    "        \"cv_f1_std\": cv_scores[\"test_f1\"].std(),\n",
    "        \"cv_roc_auc_mean\": cv_scores[\"test_roc_auc\"].mean(),\n",
    "        \"cv_roc_auc_std\": cv_scores[\"test_roc_auc\"].std(),\n",
    "    }\n",
    "    print(f\"  {name:25s}  CV-Acc={cv_results[name]['cv_accuracy_mean']:.4f}+/-{cv_results[name]['cv_accuracy_std']:.4f}  \"\n",
    "          f\"CV-F1={cv_results[name]['cv_f1_mean']:.4f}+/-{cv_results[name]['cv_f1_std']:.4f}  \"\n",
    "          f\"CV-AUC={cv_results[name]['cv_roc_auc_mean']:.4f}+/-{cv_results[name]['cv_roc_auc_std']:.4f}\")"
]))

# ============================================================
# Cell 14: Confusion Matrices
# ============================================================
cells.append(make_md_cell([
    "## 7. Evaluation Figures\n",
    "\n",
    "### 7.1 Confusion Matrices\n",
    "Visualise the distribution of correct and incorrect predictions for each model."
]))

cells.append(make_code_cell([
    "print(\"[6/9] Generating evaluation figures...\")\n",
    "\n",
    "model_names = [\"Logistic Regression\", \"Random Forest\", \"ANN (MLP)\"]\n",
    "color_list = [COLORS[\"LR\"], COLORS[\"RF\"], COLORS[\"ANN\"]]\n",
    "\n",
    "# Confusion Matrices\n",
    "fig, axes = plt.subplots(1, 3, figsize=(18, 5))\n",
    "for i, name in enumerate(model_names):\n",
    "    cm = confusion_matrix(y_test, results[name][\"y_pred\"])\n",
    "    sns.heatmap(cm, annot=True, fmt=\"d\", cmap=\"Blues\", ax=axes[i],\n",
    "                xticklabels=[\"No Diabetes\", \"Diabetes\"],\n",
    "                yticklabels=[\"No Diabetes\", \"Diabetes\"],\n",
    "                cbar=False, annot_kws={\"size\": 16})\n",
    "    axes[i].set_title(name, fontsize=14, fontweight=\"bold\")\n",
    "    axes[i].set_xlabel(\"Predicted\", fontsize=12)\n",
    "    axes[i].set_ylabel(\"Actual\", fontsize=12)\n",
    "fig.suptitle(\"Confusion Matrices -- All Models\", fontsize=16, fontweight=\"bold\")\n",
    "plt.tight_layout()\n",
    "plt.savefig(os.path.join(FIGURES_DIR, \"confusion_matrices.png\"), dpi=150)\n",
    "plt.show()\n",
    "print(\"  [OK] confusion_matrices.png\")"
]))

# ============================================================
# Cell 15: ROC Curves
# ============================================================
cells.append(make_md_cell([
    "### 7.2 ROC Curves\n",
    "Receiver Operating Characteristic curves comparing discriminative ability of all models."
]))

cells.append(make_code_cell([
    "fig, ax = plt.subplots(figsize=(8, 7))\n",
    "for i, name in enumerate(model_names):\n",
    "    fpr, tpr, _ = roc_curve(y_test, results[name][\"y_prob\"])\n",
    "    auc_val = results[name][\"roc_auc\"]\n",
    "    ax.plot(fpr, tpr, color=color_list[i], linewidth=2.5,\n",
    "            label=f\"{name} (AUC={auc_val:.3f})\")\n",
    "ax.plot([0, 1], [0, 1], \"k--\", linewidth=1, alpha=0.5, label=\"Random Classifier\")\n",
    "ax.set_xlabel(\"False Positive Rate\", fontsize=13)\n",
    "ax.set_ylabel(\"True Positive Rate\", fontsize=13)\n",
    "ax.set_title(\"ROC Curves -- Model Comparison\", fontsize=16, fontweight=\"bold\")\n",
    "ax.legend(fontsize=11, loc=\"lower right\")\n",
    "ax.set_xlim([0, 1])\n",
    "ax.set_ylim([0, 1.02])\n",
    "plt.tight_layout()\n",
    "plt.savefig(os.path.join(FIGURES_DIR, \"roc_curves.png\"), dpi=150)\n",
    "plt.show()\n",
    "print(\"  [OK] roc_curves.png\")"
]))

# ============================================================
# Cell 16: Model Performance Comparison
# ============================================================
cells.append(make_md_cell([
    "### 7.3 Model Performance Comparison\n",
    "Grouped bar chart comparing accuracy, precision, recall, F1-score, and ROC-AUC."
]))

cells.append(make_code_cell([
    "metrics_to_plot = [\"accuracy\", \"precision\", \"recall\", \"f1\", \"roc_auc\"]\n",
    "metric_labels = [\"Accuracy\", \"Precision\", \"Recall\", \"F1-Score\", \"ROC-AUC\"]\n",
    "\n",
    "fig, ax = plt.subplots(figsize=(12, 6))\n",
    "x = np.arange(len(metrics_to_plot))\n",
    "width = 0.25\n",
    "\n",
    "for i, name in enumerate(model_names):\n",
    "    values = [results[name][m] for m in metrics_to_plot]\n",
    "    bars = ax.bar(x + i * width, values, width, label=name, color=color_list[i],\n",
    "                  edgecolor=\"white\", alpha=0.9)\n",
    "    for bar, val in zip(bars, values):\n",
    "        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008,\n",
    "                f\"{val:.3f}\", ha=\"center\", fontsize=8, fontweight=\"bold\")\n",
    "\n",
    "ax.set_xlabel(\"Metric\", fontsize=13)\n",
    "ax.set_ylabel(\"Score\", fontsize=13)\n",
    "ax.set_title(\"Model Performance Comparison\", fontsize=16, fontweight=\"bold\")\n",
    "ax.set_xticks(x + width)\n",
    "ax.set_xticklabels(metric_labels, fontsize=11)\n",
    "ax.set_ylim(0, 1.12)\n",
    "ax.legend(fontsize=11)\n",
    "ax.grid(axis=\"y\", alpha=0.3)\n",
    "plt.tight_layout()\n",
    "plt.savefig(os.path.join(FIGURES_DIR, \"model_performance_comparison.png\"), dpi=150)\n",
    "plt.show()\n",
    "print(\"  [OK] model_performance_comparison.png\")"
]))

# ============================================================
# Cell 17: MLP Learning Curve
# ============================================================
cells.append(make_md_cell([
    "### 7.4 ANN Training Dynamics\n",
    "Training loss curve and validation accuracy over epochs."
]))

cells.append(make_code_cell([
    "fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))\n",
    "\n",
    "loss_curve = results[\"ANN (MLP)\"][\"loss_curve\"]\n",
    "ax1.plot(range(1, len(loss_curve) + 1), loss_curve, color=\"#3B82F6\", linewidth=2, label=\"Training Loss\")\n",
    "ax1.set_xlabel(\"Epoch\", fontsize=12)\n",
    "ax1.set_ylabel(\"Loss\", fontsize=12)\n",
    "ax1.set_title(\"ANN Training Loss Curve\", fontsize=14, fontweight=\"bold\")\n",
    "ax1.legend(fontsize=11)\n",
    "ax1.grid(alpha=0.3)\n",
    "\n",
    "val_scores = results[\"ANN (MLP)\"][\"val_scores\"]\n",
    "if val_scores:\n",
    "    ax2.plot(range(1, len(val_scores) + 1), val_scores, color=\"#10B981\", linewidth=2, label=\"Validation Score\")\n",
    "    ax2.set_xlabel(\"Epoch\", fontsize=12)\n",
    "    ax2.set_ylabel(\"Accuracy\", fontsize=12)\n",
    "    ax2.set_title(\"ANN Validation Accuracy\", fontsize=14, fontweight=\"bold\")\n",
    "    ax2.legend(fontsize=11)\n",
    "    ax2.grid(alpha=0.3)\n",
    "else:\n",
    "    train_sizes, train_scores, val_scores_lc = learning_curve(\n",
    "        mlp_model, X_train_scaled, y_train, cv=5,\n",
    "        train_sizes=np.linspace(0.2, 1.0, 8), scoring=\"accuracy\", n_jobs=-1\n",
    "    )\n",
    "    ax2.plot(train_sizes, train_scores.mean(axis=1), color=\"#3B82F6\", linewidth=2, label=\"Train Accuracy\")\n",
    "    ax2.plot(train_sizes, val_scores_lc.mean(axis=1), color=\"#10B981\", linewidth=2, label=\"Val Accuracy\")\n",
    "    ax2.fill_between(train_sizes,\n",
    "                      train_scores.mean(axis=1) - train_scores.std(axis=1),\n",
    "                      train_scores.mean(axis=1) + train_scores.std(axis=1),\n",
    "                      alpha=0.15, color=\"#3B82F6\")\n",
    "    ax2.fill_between(train_sizes,\n",
    "                      val_scores_lc.mean(axis=1) - val_scores_lc.std(axis=1),\n",
    "                      val_scores_lc.mean(axis=1) + val_scores_lc.std(axis=1),\n",
    "                      alpha=0.15, color=\"#10B981\")\n",
    "    ax2.set_xlabel(\"Training Set Size\", fontsize=12)\n",
    "    ax2.set_ylabel(\"Accuracy\", fontsize=12)\n",
    "    ax2.set_title(\"ANN Learning Curve (5-Fold CV)\", fontsize=14, fontweight=\"bold\")\n",
    "    ax2.legend(fontsize=11)\n",
    "    ax2.grid(alpha=0.3)\n",
    "\n",
    "fig.suptitle(\"ANN (MLP) Training Dynamics\", fontsize=16, fontweight=\"bold\", y=1.02)\n",
    "plt.tight_layout()\n",
    "plt.savefig(os.path.join(FIGURES_DIR, \"mlp_learning_curve.png\"), dpi=150, bbox_inches=\"tight\")\n",
    "plt.show()\n",
    "print(\"  [OK] mlp_learning_curve.png\")"
]))

# ============================================================
# Cell 18: Feature Importance
# ============================================================
cells.append(make_md_cell([
    "### 7.5 Random Forest Feature Importance\n",
    "Which clinical features are most predictive of diabetes?"
]))

cells.append(make_code_cell([
    "importances = rf_model.feature_importances_\n",
    "sorted_idx = np.argsort(importances)\n",
    "fig, ax = plt.subplots(figsize=(10, 6))\n",
    "bars = ax.barh(range(len(sorted_idx)), importances[sorted_idx],\n",
    "               color=\"#10B981\", edgecolor=\"white\", alpha=0.9)\n",
    "ax.set_yticks(range(len(sorted_idx)))\n",
    "ax.set_yticklabels([feature_cols[i].replace(\"_\", \" \").title() for i in sorted_idx], fontsize=11)\n",
    "ax.set_xlabel(\"Importance\", fontsize=13)\n",
    "ax.set_title(\"Random Forest -- Feature Importances\", fontsize=16, fontweight=\"bold\")\n",
    "for bar, val in zip(bars, importances[sorted_idx]):\n",
    "    ax.text(val + 0.003, bar.get_y() + bar.get_height() / 2,\n",
    "            f\"{val:.3f}\", va=\"center\", fontsize=10, fontweight=\"bold\")\n",
    "plt.tight_layout()\n",
    "plt.savefig(os.path.join(FIGURES_DIR, \"rf_feature_importance.png\"), dpi=150)\n",
    "plt.show()\n",
    "print(\"  [OK] rf_feature_importance.png\")"
]))

# ============================================================
# Cell 19: Inference Latency
# ============================================================
cells.append(make_md_cell([
    "### 7.6 Computational Efficiency\n",
    "Compare inference latency and training time across models."
]))

cells.append(make_code_cell([
    "# Inference Latency\n",
    "fig, ax = plt.subplots(figsize=(8, 5))\n",
    "latencies = [results[name][\"inference_ms\"] for name in model_names]\n",
    "bars = ax.bar(model_names, latencies, color=color_list, edgecolor=\"white\", width=0.5)\n",
    "for bar, val in zip(bars, latencies):\n",
    "    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(latencies) * 0.02,\n",
    "            f\"{val:.4f} ms\", ha=\"center\", fontsize=11, fontweight=\"bold\")\n",
    "ax.set_ylabel(\"Inference Time (ms per sample)\", fontsize=13)\n",
    "ax.set_title(\"Inference Latency Comparison\", fontsize=16, fontweight=\"bold\")\n",
    "ax.grid(axis=\"y\", alpha=0.3)\n",
    "plt.tight_layout()\n",
    "plt.savefig(os.path.join(FIGURES_DIR, \"inference_latency_comparison.png\"), dpi=150)\n",
    "plt.show()\n",
    "print(\"  [OK] inference_latency_comparison.png\")"
]))

# ============================================================
# Cell 20: Training Time
# ============================================================
cells.append(make_code_cell([
    "# Training Time\n",
    "fig, ax = plt.subplots(figsize=(8, 5))\n",
    "train_times = [results[name][\"train_time\"] for name in model_names]\n",
    "bars = ax.bar(model_names, train_times, color=color_list, edgecolor=\"white\", width=0.5)\n",
    "for bar, val in zip(bars, train_times):\n",
    "    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(train_times) * 0.02,\n",
    "            f\"{val:.2f}s\", ha=\"center\", fontsize=11, fontweight=\"bold\")\n",
    "ax.set_ylabel(\"Training Time (seconds)\", fontsize=13)\n",
    "ax.set_title(\"Training Time Comparison\", fontsize=16, fontweight=\"bold\")\n",
    "ax.grid(axis=\"y\", alpha=0.3)\n",
    "plt.tight_layout()\n",
    "plt.savefig(os.path.join(FIGURES_DIR, \"training_time_comparison.png\"), dpi=150)\n",
    "plt.show()\n",
    "print(\"  [OK] training_time_comparison.png\")"
]))

# ============================================================
# Cell 21: CV Comparison Chart
# ============================================================
cells.append(make_md_cell([
    "### 7.7 Cross-Validation Comparison\n",
    "Grouped bar chart with error bars showing 5-fold CV results."
]))

cells.append(make_code_cell([
    "fig, ax = plt.subplots(figsize=(10, 6))\n",
    "cv_metrics = [\"cv_accuracy_mean\", \"cv_f1_mean\", \"cv_roc_auc_mean\"]\n",
    "cv_labels = [\"CV Accuracy\", \"CV F1-Score\", \"CV ROC-AUC\"]\n",
    "x = np.arange(len(cv_metrics))\n",
    "width = 0.25\n",
    "\n",
    "for i, name in enumerate(model_names):\n",
    "    values = [cv_results[name][m] for m in cv_metrics]\n",
    "    errors = [cv_results[name][m.replace(\"mean\", \"std\")] for m in cv_metrics]\n",
    "    bars = ax.bar(x + i * width, values, width, yerr=errors, capsize=4,\n",
    "                  label=name, color=color_list[i], edgecolor=\"white\", alpha=0.9)\n",
    "    for bar, val in zip(bars, values):\n",
    "        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,\n",
    "                f\"{val:.3f}\", ha=\"center\", fontsize=9, fontweight=\"bold\")\n",
    "\n",
    "ax.set_ylabel(\"Score\", fontsize=13)\n",
    "ax.set_title(\"5-Fold Stratified Cross-Validation Results\", fontsize=16, fontweight=\"bold\")\n",
    "ax.set_xticks(x + width)\n",
    "ax.set_xticklabels(cv_labels, fontsize=11)\n",
    "ax.set_ylim(0, 1.15)\n",
    "ax.legend(fontsize=11)\n",
    "ax.grid(axis=\"y\", alpha=0.3)\n",
    "plt.tight_layout()\n",
    "plt.savefig(os.path.join(FIGURES_DIR, \"cross_validation_comparison.png\"), dpi=150)\n",
    "plt.show()\n",
    "print(\"  [OK] cross_validation_comparison.png\")"
]))

# ============================================================
# Cell 22: Save Metrics
# ============================================================
cells.append(make_md_cell([
    "## 8. Save Metrics & Reports\n",
    "Export all metrics to JSON and save classification reports."
]))

cells.append(make_code_cell([
    "print(\"[7/9] Saving metrics...\")\n",
    "\n",
    "metrics_export = {}\n",
    "for name in model_names:\n",
    "    metrics_export[name] = {\n",
    "        \"accuracy\": round(results[name][\"accuracy\"], 4),\n",
    "        \"precision\": round(results[name][\"precision\"], 4),\n",
    "        \"recall\": round(results[name][\"recall\"], 4),\n",
    "        \"f1\": round(results[name][\"f1\"], 4),\n",
    "        \"roc_auc\": round(results[name][\"roc_auc\"], 4),\n",
    "        \"train_time_s\": round(results[name][\"train_time\"], 3),\n",
    "        \"inference_ms_per_sample\": round(results[name][\"inference_ms\"], 4),\n",
    "        \"cv_accuracy\": f\"{cv_results[name]['cv_accuracy_mean']:.4f}+/-{cv_results[name]['cv_accuracy_std']:.4f}\",\n",
    "        \"cv_f1\": f\"{cv_results[name]['cv_f1_mean']:.4f}+/-{cv_results[name]['cv_f1_std']:.4f}\",\n",
    "        \"cv_roc_auc\": f\"{cv_results[name]['cv_roc_auc_mean']:.4f}+/-{cv_results[name]['cv_roc_auc_std']:.4f}\",\n",
    "    }\n",
    "    if \"best_params\" in results[name]:\n",
    "        params = {}\n",
    "        for k, v in results[name][\"best_params\"].items():\n",
    "            if isinstance(v, (np.integer,)):\n",
    "                params[k] = int(v)\n",
    "            elif isinstance(v, (np.floating,)):\n",
    "                params[k] = float(v)\n",
    "            elif v is None:\n",
    "                params[k] = None\n",
    "            else:\n",
    "                params[k] = v\n",
    "        metrics_export[name][\"best_params\"] = params\n",
    "\n",
    "with open(os.path.join(JSON_DIR, \"metrics.json\"), \"w\") as f:\n",
    "    json.dump(metrics_export, f, indent=2)\n",
    "print(\"  [OK] results/json/metrics.json\")\n",
    "\n",
    "# Display metrics as a DataFrame\n",
    "import pandas as pd\n",
    "metrics_df = pd.DataFrame(metrics_export).T\n",
    "metrics_df"
]))

# ============================================================
# Cell 23: Classification Reports
# ============================================================
cells.append(make_code_cell([
    "print(\"[8/9] Saving classification reports...\")\n",
    "\n",
    "for name in model_names:\n",
    "    report = classification_report(y_test, results[name][\"y_pred\"],\n",
    "                                   target_names=[\"No Diabetes\", \"Diabetes\"])\n",
    "    safe_name = name.lower().replace(\" \", \"_\").replace(\"(\", \"\").replace(\")\", \"\")\n",
    "    path = os.path.join(TABLES_DIR, f\"{safe_name}_report.txt\")\n",
    "    with open(path, \"w\") as f:\n",
    "        f.write(f\"Classification Report: {name}\\n\")\n",
    "        f.write(\"=\" * 55 + \"\\n\")\n",
    "        f.write(report)\n",
    "    print(f\"  [OK] {safe_name}_report.txt\")\n",
    "    print(report)\n",
    "    print()"
]))

# ============================================================
# Cell 24: Final Summary
# ============================================================
cells.append(make_md_cell([
    "## 9. Final Summary\n",
    "Overall comparison of all three models."
]))

cells.append(make_code_cell([
    "print(\"[9/9] Final Summary\")\n",
    "print(\"=\" * 70)\n",
    "print(f\"{'Model':<25} {'Accuracy':>10} {'F1':>8} {'ROC-AUC':>9} {'Train(s)':>10} {'Infer(ms)':>10}\")\n",
    "print(\"-\" * 70)\n",
    "for name in model_names:\n",
    "    r = results[name]\n",
    "    print(f\"{name:<25} {r['accuracy']:>10.4f} {r['f1']:>8.4f} {r['roc_auc']:>9.4f} \"\n",
    "          f\"{r['train_time']:>10.3f} {r['inference_ms']:>10.4f}\")\n",
    "print(\"-\" * 70)\n",
    "\n",
    "best_model = max(model_names, key=lambda n: results[n][\"f1\"])\n",
    "print(f\"\\n>> Best Model (by F1-Score): {best_model}\")\n",
    "print(f\"   F1={results[best_model]['f1']:.4f}  |  Accuracy={results[best_model]['accuracy']:.4f}  |  ROC-AUC={results[best_model]['roc_auc']:.4f}\")\n",
    "\n",
    "print(f\"\\n>> All outputs saved to: results/\")\n",
    "print(f\"   Figures:  {len(os.listdir(FIGURES_DIR))} files\")\n",
    "print(f\"   Metrics:  {len(os.listdir(JSON_DIR))} files\")\n",
    "print(f\"   Tables:   {len(os.listdir(TABLES_DIR))} files\")\n",
    "print(\"=\" * 70)\n",
    "\n",
    "# Verify all models exceed 80% accuracy\n",
    "print(\"\\n\" + \"=\" * 70)\n",
    "print(\"  ACCURACY VERIFICATION\")\n",
    "print(\"=\" * 70)\n",
    "all_pass = True\n",
    "for name in model_names:\n",
    "    acc = results[name]['accuracy']\n",
    "    status = \"PASS ✓\" if acc >= 0.80 else \"FAIL ✗\"\n",
    "    print(f\"  {name:25s}  Accuracy={acc:.4f}  [{status}]\")\n",
    "    if acc < 0.80:\n",
    "        all_pass = False\n",
    "print(\"=\" * 70)\n",
    "if all_pass:\n",
    "    print(\"  >> ALL MODELS EXCEED 80% ACCURACY -- REQUIREMENT MET\")\n",
    "else:\n",
    "    print(\"  >> WARNING: Some models below 80% threshold\")"
]))

# ============================================================
# Build notebook JSON
# ============================================================
notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "codemirror_mode": {"name": "ipython", "version": 3},
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": "3.11.0"
        }
    },
    "cells": cells
}

output_path = os.path.join(BASE_DIR, "diabetes_prediction.ipynb")
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)

print(f"Notebook created: {output_path}")
print(f"Total cells: {len(cells)}")
