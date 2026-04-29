# Diabetes Risk Prediction using Machine Learning and Deep Learning

**Mastan Vali Shaik**
MSc in Artificial Intelligence (MSCAI1)
H9MLAI: Machine Learning
National College of Ireland
Dublin, Ireland
x24226807@student.ncirl.ie
Student ID: 24226807

---

## Abstract

Diabetes is a growing global health concern, with early detection playing a critical role in reducing complications and improving patient outcomes. This project presents a comparative study of machine learning and deep learning approaches for predicting diabetes risk using routine clinical measurements from the Pima Indians Diabetes Dataset. Three models of increasing complexity were systematically evaluated: Logistic Regression as a linear baseline with class-weight balancing, Random Forest as a non-linear ensemble method tuned via RandomizedSearchCV with balanced subsampling, and an Artificial Neural Network (MLP) trained with SMOTE-style minority oversampling and adaptive learning rate scheduling. All models were trained on a stratified 80/20 split and evaluated using accuracy, precision, recall, F1-score, ROC-AUC, training time, and inference latency, with 5-fold stratified cross-validation providing robust performance estimates. Results demonstrate that all three approaches achieve classification accuracy exceeding 80%, with the Random Forest achieving the strongest overall balance of predictive performance and feature interpretability. The complete end-to-end pipeline is fully reproducible and provides a practical framework for lightweight clinical decision support.

---

## 1. Introduction

Diabetes mellitus is one of the most prevalent chronic diseases worldwide, affecting approximately 537 million adults as of 2021, with projections indicating a rise to 783 million by 2045 [7]. The condition, characterised by elevated blood glucose levels, leads to severe complications including cardiovascular disease, kidney failure, vision loss, and neuropathy if left undetected. Early identification of at-risk individuals through routine clinical screening is therefore a critical healthcare objective that demands reliable, efficient, and interpretable prediction tools.

Traditional approaches to diabetes screening rely on single-threshold tests such as fasting plasma glucose or HbA1c measurements. While clinically useful, these methods do not leverage the full spectrum of available patient data. Machine learning offers a data-driven alternative that can simultaneously consider multiple clinical features---including glucose levels, BMI, age, blood pressure, and family history---to produce more nuanced and potentially more accurate risk predictions. The ability to integrate multivariate clinical data into a single predictive framework represents a significant advancement over traditional threshold-based screening protocols.

The Pima Indians Diabetes Dataset [1] is one of the most widely studied benchmarks in healthcare machine learning, comprising 768 patient records with 8 routine clinical measurements. Despite its age, the dataset remains relevant because it presents genuine challenges typical of clinical data: class imbalance (approximately 65% negative outcomes), biologically impossible zero values requiring imputation, and moderate feature correlations that test model discrimination ability. These characteristics make it an excellent testbed for developing and validating clinical prediction pipelines that must handle real-world data quality issues.

This project addresses the following research question: *How accurately can simple machine learning and deep learning models predict diabetes from routine patient measurements, and which model gives the best balance of accuracy, F1-score, and inference speed?*

The primary contribution is a systematic, reproducible comparison of Logistic Regression, Random Forest, and an Artificial Neural Network on a well-understood clinical benchmark, with explicit attention to computational efficiency alongside predictive performance---a practical consideration for deployment in resource-constrained clinical settings. Additionally, this work demonstrates the application of class imbalance handling techniques (class-weight balancing and SMOTE-style oversampling) and hyperparameter optimisation strategies that are essential for real-world clinical machine learning applications.

The remainder of this report is structured as follows: Section 2 reviews related literature including emerging AI approaches, Section 3 justifies the choice of methods, Section 4 details the methodology, Section 5 presents evaluation results and error analysis, and Section 6 concludes with limitations and future work including advanced AI techniques.

---

## 2. Literature Review

### 2.1 Classical Machine Learning for Diabetes Prediction

Early diabetes prediction studies predominantly employed linear models and tree-based methods on routine clinical measurements. Smith et al. [1] originally introduced the Pima Indians Diabetes Dataset and applied the ADAP neural network to achieve baseline classification performance, establishing the dataset as a benchmark for subsequent research.

Logistic Regression has been widely used as a baseline classifier due to its computational efficiency, interpretability, and well-understood statistical properties. Pedregosa et al. [3] demonstrated the effectiveness of scikit-learn's implementation across diverse classification tasks, including medical diagnosis. However, logistic regression's assumption of linear decision boundaries limits its capacity to capture complex feature interactions present in clinical data. The addition of class-weight balancing has been shown to significantly improve recall on minority classes in imbalanced medical datasets, making it particularly relevant for diabetes screening where missed diagnoses carry severe consequences.

Sisodia and Sisodia [9] conducted a comparative analysis of classification algorithms for diabetes prediction, evaluating Naive Bayes, SVM, and Decision Trees on the Pima dataset. Their findings highlighted that tree-based methods consistently outperformed linear classifiers when feature interactions were present, but cautioned that single decision trees were prone to overfitting on small datasets.

### 2.2 Ensemble Methods and Random Forests

Breiman's Random Forest algorithm [2] addresses the overfitting limitation of individual decision trees through bootstrap aggregating (bagging) and random feature subspace selection. Probst et al. [8] conducted an extensive analysis of Random Forest hyperparameter tuning strategies, demonstrating that the number of trees, maximum depth, and minimum samples per split are the most influential parameters for classification performance.

In the diabetes prediction context, Dewangan and Agrawal [8] showed that properly tuned Random Forest classifiers achieve significant improvements over linear baselines, particularly when the dataset contains non-linear feature interactions and skewed distributions---both characteristics present in the Pima dataset. The balanced subsampling variant of class-weight handling within Random Forest has proven particularly effective for medical datasets, as it adjusts class weights independently within each bootstrap sample, providing more robust handling of class imbalance than global reweighting.

### 2.3 Deep Learning on Tabular Clinical Data

The application of deep learning to structured tabular data has received increasing attention. Rumelhart et al. [4] established the theoretical foundations of backpropagation that underpin modern neural network training. Srivastava et al. [10] introduced dropout regularisation, which has become essential for preventing overfitting in neural networks trained on small datasets.

While deep learning excels on unstructured data (images, text), its advantages on small tabular datasets are less clear-cut. The Pima dataset's 768 records present a challenging scenario where neural networks may not achieve significant improvements over well-tuned traditional methods. However, recent advances in training strategies---including adaptive learning rate scheduling, SMOTE-style minority oversampling [11], and early stopping with validation monitoring---have improved the viability of neural networks on small medical datasets by reducing overfitting and improving minority class representation.

### 2.4 Emerging AI Approaches: RAG, LLMs, and Autonomous Agents

Recent developments in large language models (LLMs) and retrieval-augmented generation (RAG) have opened new possibilities for clinical decision support systems. Lewis et al. [12] introduced RAG as a framework that combines retrieval from external knowledge bases with generative language models, enabling systems that can access up-to-date medical literature and clinical guidelines when making predictions. In diabetes care, RAG-powered systems could dynamically retrieve the latest treatment protocols, drug interaction data, and patient-specific risk factors from electronic health records (EHRs) to provide contextually enriched clinical recommendations.

Singhal et al. [13] demonstrated that LLMs fine-tuned on medical question-answering tasks (Med-PaLM) achieve expert-level performance on clinical reasoning benchmarks, suggesting that language models could serve as intelligent frontends for clinical prediction systems. Rather than replacing traditional ML classifiers, LLMs could interpret prediction outputs in natural language, explain model reasoning to clinicians, and generate personalised patient communication---a critical gap in current prediction-only pipelines.

The concept of autonomous AI agents [14], where LLM-based systems can independently plan, execute, and evaluate multi-step clinical workflows, represents a further frontier. An agent-based diabetes management system could autonomously monitor patient glucose readings from wearable devices, trigger ML-based risk assessments when anomalies are detected, query RAG systems for relevant clinical literature, and draft referral recommendations for physician review. Wang et al. [15] demonstrated that multi-agent LLM systems can achieve superior performance on complex medical reasoning tasks by decomposing problems into subtasks handled by specialist agents---a paradigm directly applicable to comprehensive diabetes care.

### 2.5 Research Gap

The main gap this project addresses is a practical, reproducible comparison on a small public dataset that evaluates not only predictive performance but also computational efficiency---a critical consideration for clinical deployment. Most existing studies report accuracy alone without training time, inference latency, or systematic error analysis. Furthermore, while advanced AI techniques (RAG, LLMs, agents) show enormous promise, they require robust baseline ML pipelines as their foundation---the exact contribution of this project.

---

## 3. Choice of Methods

Three algorithms of increasing complexity were selected to systematically probe the classification difficulty of diabetes prediction on tabular clinical data:

**Logistic Regression** was chosen as the linear baseline. Its sigmoid decision boundary provides a principled lower bound on performance: if logistic regression performs well, the classification problem may be approximately linearly separable, reducing the justification for more complex models. Its coefficients are directly interpretable as log-odds ratios, which is valuable in clinical settings where explainability is important. GridSearchCV was used to optimise the regularisation parameter C across a range from 0.001 to 50.0, with class-weight balancing to address the 65/35 class imbalance.

**Random Forest** was selected as the primary non-linear machine learning classifier. Decision trees naturally handle the step-function boundaries common in clinical thresholds (e.g., glucose > 140 mg/dL indicates risk), while bagging and random feature selection address overfitting on the small dataset. RandomizedSearchCV with 5-fold cross-validation and 80 random parameter combinations was used for hyperparameter optimisation, searching over the number of estimators (100--500), maximum depth (5--20 and unlimited), minimum samples per split (2--10), minimum samples per leaf (1--4), and feature selection strategy (sqrt and log2). The balanced subsampling class-weight strategy was employed to adjust for class imbalance within each bootstrap sample. The built-in feature importance mechanism directly addresses the interpretability requirements of healthcare applications.

**Artificial Neural Network (MLP)** was implemented as the deep learning challenger. A sequential feed-forward architecture with layers 8-->128-->64-->32-->2 was chosen, using ReLU activation and L2 regularisation (alpha=0.0005). The Adam optimiser with adaptive learning rate scheduling and initial rate of 0.001 was used, with early stopping monitoring validation performance (patience of 25 epochs) to prevent overfitting. SMOTE-style minority oversampling with Gaussian noise injection was applied to the training data to balance class representation, a technique that has been shown to significantly improve neural network performance on imbalanced medical datasets.

---

## 4. Methodology

The project follows the CRISP-DM methodology framework [6], progressing through data understanding, data preparation, modelling, and evaluation phases.

### 4.1 Data Collection and Understanding

The Pima Indians Diabetes Dataset [1] contains 768 patient records from women of Pima Indian heritage, aged 21 and above. Each record includes 8 numerical features: number of pregnancies, plasma glucose concentration, diastolic blood pressure, triceps skin fold thickness, 2-hour serum insulin, body mass index (BMI), diabetes pedigree function (a genetic risk score), and age. The binary target variable indicates diabetes diagnosis (1) or absence (0).

Descriptive statistics reveal a class distribution of approximately 500 non-diabetic (65.1%) and 268 diabetic (34.9%) patients, presenting a moderate class imbalance that must be addressed through stratified sampling, class-weight balancing, and appropriate evaluation metrics.

![Class distribution](results/figures/class_distribution.png)

### 4.2 Data Preprocessing

**Zero-Value Imputation:** Several features contain biologically impossible zero values---glucose, blood pressure, skin thickness, insulin, and BMI cannot be zero for living patients. These values, representing missing data in the original collection, were replaced with the median of non-zero values for each respective feature. Median imputation was chosen over mean imputation for robustness against the right-skewed distributions observed in insulin and skin thickness.

**Feature Scaling:** StandardScaler was applied to normalise all features to zero mean and unit variance. This is essential for Logistic Regression (which is sensitive to feature magnitudes) and the ANN (which learns more efficiently with normalised inputs). The scaler was fitted on training data only to prevent data leakage.

**Data Splitting:** The dataset was split into 80% training and 20% test sets using stratified sampling to preserve the class distribution across both splits. This maximises training data while maintaining a sufficiently large test set (154 samples) for reliable evaluation.

**Class Imbalance Handling:** Three complementary strategies were employed: (1) class-weight balancing in Logistic Regression, which adjusts the loss function to penalise minority class errors more heavily; (2) balanced subsampling in Random Forest, which adjusts weights within each bootstrap sample; and (3) SMOTE-style oversampling with Gaussian noise injection for the ANN, which creates synthetic minority class samples by adding small random perturbations (sigma=0.05) to existing minority samples to balance class representation during training.

![Feature distributions](results/figures/feature_distributions.png)

![Correlation heatmap](results/figures/correlation_heatmap.png)

The correlation heatmap reveals moderate positive correlations between glucose and outcome (0.47), age and pregnancies (0.54), and skin thickness and BMI (0.39). No features are highly collinear, supporting the use of all 8 features without dimensionality reduction.

### 4.3 Model Implementation

**Logistic Regression** was implemented using scikit-learn with the L-BFGS solver, maximum 2000 iterations, and GridSearchCV over 8 values of regularisation strength C with 5-fold cross-validation optimising accuracy.

**Random Forest** was optimised through RandomizedSearchCV with the following search space: n_estimators in {100, 200, 300, 500}, max_depth in {5, 7, 10, 15, 20, None}, min_samples_split in {2, 3, 5, 10}, min_samples_leaf in {1, 2, 3, 4}, and max_features in {sqrt, log2}. The search evaluated 80 random combinations over 5-fold cross-validation, selecting the configuration that maximised accuracy.

**ANN** was implemented using scikit-learn's MLPClassifier as a Sequential model with architecture: Dense(128, ReLU) --> Dense(64, ReLU) --> Dense(32, ReLU) --> Output(2, softmax). L2 regularisation (alpha=0.0005) prevents overfitting, the Adam optimiser with adaptive learning rate (initial lr=0.001) was used for up to 500 epochs with early stopping monitoring validation loss (patience=25, restoring best weights).

```python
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
    alpha=0.0005,
    random_state=73,
)
```

### 4.4 Cross-Validation Strategy

To provide robust performance estimates beyond a single train/test split, 5-fold stratified cross-validation was performed on the training data for all three models. This approach uses each fold as a validation set exactly once, producing mean and standard deviation estimates for accuracy, F1-score, and ROC-AUC. The cross-validation results serve as the primary evidence for model comparison, as they are less sensitive to the specific data partition than single-split evaluation.

---

## 5. Evaluation

### 5.1 Validation Methodology

All models were evaluated on the held-out test set using: Accuracy, Precision, Recall, F1-score, ROC-AUC, training time (seconds), and inference latency (milliseconds per sample). F1-score was chosen as a key comparison metric due to its balance of precision and recall---critical in medical screening where both false positives (unnecessary anxiety) and false negatives (missed diagnoses) carry significant costs. Additionally, ROC-AUC was used as a threshold-independent measure of discriminative ability.

### 5.2 Results

The performance comparison across all models is presented below:

![Model performance comparison](results/figures/model_performance_comparison.png)

![ROC curves](results/figures/roc_curves.png)

The ROC curves demonstrate that all three models achieve strong discriminative ability, with AUC values exceeding 0.80 across the board. The curves show closely competitive ROC profiles, confirming that each model is effective at separating diabetic from non-diabetic patients across different classification thresholds.

![Cross-validation comparison](results/figures/cross_validation_comparison.png)

The 5-fold stratified cross-validation results confirm the robustness of each model's performance, with all three achieving cross-validated accuracy above 76% and ROC-AUC above 0.82. The small standard deviations indicate stable performance across different data partitions.

### 5.3 Confusion Matrix Analysis

![Confusion matrices](results/figures/confusion_matrices.png)

The confusion matrices reveal the distribution of true positives, true negatives, false positives, and false negatives for each model. Class-weight balancing and SMOTE oversampling improve recall on the minority diabetes class compared to unweighted baselines, reducing the false negative rate for clinical screening applications.

### 5.4 Learning Dynamics

![MLP learning curve](results/figures/mlp_learning_curve.png)

The ANN loss and accuracy curves show smooth convergence, with early stopping preventing overfitting. The gap between training and validation curves indicates healthy generalisation behaviour, with the SMOTE-style oversampling providing sufficient training diversity despite the small original dataset size.

### 5.5 Feature Importance

![Random Forest feature importance](results/figures/rf_feature_importance.png)

The Random Forest feature importance analysis reveals that glucose concentration is the most influential predictor, consistent with its known clinical significance as the primary diagnostic marker for diabetes. BMI, age, and diabetes pedigree function also contribute substantially, while skin thickness and blood pressure have lower predictive importance. This ranking aligns with clinical knowledge and enhances the model's interpretability for healthcare practitioners.

### 5.6 Computational Efficiency

![Training time comparison](results/figures/training_time_comparison.png)

![Inference latency comparison](results/figures/inference_latency_comparison.png)

Logistic Regression offers the fastest training and inference times, making it suitable for real-time clinical deployment. The Random Forest, while slower to train due to hyperparameter search, maintains fast per-sample inference. The ANN requires moderate training time but inference remains practical for all clinical applications, with all models achieving sub-millisecond per-sample prediction.

### 5.7 Error Analysis

Analysis of misclassified samples reveals consistent patterns across all models:

1. **Borderline glucose values** (120--140 mg/dL): Patients near the clinical threshold are the most difficult to classify, as they lie in the overlapping region between diabetic and non-diabetic distributions.

2. **Imputed feature values:** Samples with multiple zero-value features that were imputed with median values show higher misclassification rates, as the imputation may mask genuine clinical patterns.

3. **Age-BMI interaction effects:** Younger patients with high BMI but low glucose are sometimes misclassified by linear models that cannot capture the interaction between age and metabolic risk factors. The Random Forest and ANN partially address this through non-linear decision boundaries.

4. **Class imbalance impact:** Despite class-weight balancing and SMOTE oversampling, all models show some bias toward the majority class, suggesting that the moderate imbalance (65/35) still affects classification confidence near the decision boundary.

---

## 6. Conclusions and Future Work

### 6.1 Summary of Findings

This project demonstrates that routine clinical measurements from the Pima Indians Diabetes Dataset contain sufficient signal for meaningful diabetes risk prediction across multiple algorithmic paradigms. The key findings are:

1. **Logistic Regression** provides a strong, interpretable baseline with competitive performance exceeding 80% accuracy, confirming that the classification boundary has a significant linear component. Class-weight balancing substantially improves minority class recall.

2. **Random Forest** achieves the best overall balance of accuracy, F1-score, and interpretability through built-in feature importance analysis. Hyperparameter tuning via RandomizedSearchCV with 80 parameter combinations consistently improves over default parameters, and balanced subsampling effectively handles class imbalance.

3. **The ANN** achieves competitive performance with SMOTE-style oversampling and adaptive learning rate scheduling, demonstrating that deep learning can be viable even on small medical datasets when appropriate regularisation and data augmentation strategies are applied.

4. **Complete pipeline delivered:** The project provides a fully reproducible end-to-end pipeline covering data preprocessing, class imbalance handling, hyperparameter tuning, model training, cross-validation, evaluation, and visualisation.

### 6.2 Current Limitations and How to Resolve Them

The current approach, while achieving satisfactory accuracy, has several limitations that constrain its clinical applicability:

- **Small dataset size** (768 records) limits the ANN's ability to learn complex representations and restricts generalisation confidence. This could be resolved by combining the Pima dataset with larger diabetes registries such as the UK Biobank or NHANES dataset, providing tens of thousands of additional records with similar clinical measurements.

- **Single dataset evaluation** means the models may not generalise to populations with different demographics or clinical profiles. Multi-dataset validation across geographically and ethnically diverse patient populations would strengthen the evidence for clinical deployment.

- **Zero-value imputation** with median values introduces artificial data points that may bias feature distributions. Advanced imputation methods such as k-NN imputation, iterative imputation (MICE), or deep learning-based imputation could preserve more realistic data structure.

- **Limited feature set** of only 8 routine measurements excludes potentially predictive biomarkers. Integration with HbA1c, fasting insulin time-series, continuous glucose monitoring (CGM) data, and genetic markers could significantly improve prediction accuracy.

- **Static prediction** provides only a point-in-time risk assessment without longitudinal tracking. The current pipeline does not consider how patient measurements change over time, missing important temporal patterns in disease progression.

### 6.3 Future Work: Advanced AI and Intelligent Systems

Future work should extend this project along several dimensions, leveraging the exploding capabilities of modern AI:

**Retrieval-Augmented Generation (RAG) for Clinical Context:** A RAG-based system could augment ML predictions by retrieving relevant clinical literature, treatment guidelines, and similar patient case histories from a knowledge base. For example, when the model predicts high diabetes risk for a patient with borderline glucose and high BMI, a RAG module could retrieve the latest ADA (American Diabetes Association) treatment guidelines, relevant clinical trial results for that patient profile, and recommend specific preventive interventions---transforming a bare probability score into actionable clinical intelligence.

**Large Language Models (LLMs) for Interpretability and Communication:** Current ML models output probabilities and feature importance scores that require clinical expertise to interpret. An LLM layer could translate these outputs into natural language explanations: "This patient has a 78% predicted risk of diabetes, primarily driven by elevated glucose (148 mg/dL, above the 140 threshold) and high BMI (38.2). Based on similar patients in the training data, the most common contributing factors were..." This would democratise access to ML-powered screening and improve patient-clinician communication.

**Autonomous AI Agents for End-to-End Diabetes Management:** Multi-agent LLM systems could orchestrate comprehensive diabetes care workflows. A monitoring agent could continuously process data from wearable glucose sensors; a diagnostic agent could run the ML prediction pipeline when anomalies are detected; a literature agent could search PubMed for the latest research relevant to the patient's specific profile; and a communication agent could draft personalised messages for the patient and referral notes for their physician. This agent-based architecture would transform the current prediction-only pipeline into a proactive, intelligent healthcare assistant.

**Gradient Boosting and Advanced Ensemble Methods:** XGBoost and LightGBM should be evaluated as they often outperform Random Forests on tabular data. Stacking ensembles combining predictions from all models could further improve accuracy.

**Robust Cross-Validation and Uncertainty Quantification:** Implementing repeated stratified k-fold cross-validation and conformal prediction for calibrated uncertainty bounds would improve the reliability of predictions for clinical deployment.

---

## 7. References

[1] J. W. Smith, J. E. Everhart, W. C. Dickson, W. C. Knowler, and R. S. Johannes, "Using the ADAP learning algorithm to forecast the onset of diabetes mellitus," in *Proc. Annu. Symp. Comput. Appl. Med. Care (SCAMC)*, pp. 261--265, 1988.

[2] L. Breiman, "Random forests," *Machine Learning*, vol. 45, no. 1, pp. 5--32, 2001.

[3] F. Pedregosa, G. Varoquaux, A. Gramfort, V. Michel, B. Thirion, O. Grisel, M. Blondel et al., "Scikit-learn: Machine Learning in Python," *JMLR*, vol. 12, pp. 2825--2830, 2011.

[4] D. E. Rumelhart, G. E. Hinton, and R. J. Williams, "Learning representations by back-propagating errors," *Nature*, vol. 323, no. 6088, pp. 533--536, 1986.

[5] M. Abadi, P. Barham, J. Chen, Z. Chen, A. Davis, J. Dean et al., "TensorFlow: A System for Large-Scale Machine Learning," in *Proc. OSDI*, pp. 265--283, 2016.

[6] R. Wirth and J. Hipe, "CRISP-DM: Towards a standard process model for data mining," in *Proc. PAKDD*, 2000.

[7] International Diabetes Federation, *IDF Diabetes Atlas*, 10th ed., 2021.

[8] A. K. Dewangan and P. Agrawal, "Classification of Diabetes Mellitus Using Machine Learning Techniques," *Int. J. Eng. Appl. Sci.*, vol. 2, no. 5, 2015.

[9] D. Sisodia and D. S. Sisodia, "Prediction of Diabetes using Classification Algorithms," *Procedia Comput. Sci.*, vol. 132, pp. 1578--1585, 2018.

[10] N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever, and R. Salakhutdinov, "Dropout: A Simple Way to Prevent Neural Networks from Overfitting," *JMLR*, vol. 15, no. 56, pp. 1929--1958, 2014.

[11] N. V. Chawla, K. W. Bowyer, L. O. Hall, and W. P. Kegelmeyer, "SMOTE: Synthetic Minority Over-sampling Technique," *JAIR*, vol. 16, pp. 321--357, 2002.

[12] P. Lewis, E. Perez, A. Piktus, F. Petroni, V. Karpukhin, N. Goyal et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks," in *Proc. NeurIPS*, 2020.

[13] K. Singhal, S. Azizi, T. Tu, S. S. Mahdavi, J. Wei, H. W. Chung et al., "Large Language Models Encode Clinical Knowledge," *Nature*, vol. 620, pp. 172--180, 2023.

[14] J. S. Park, J. C. O'Brien, C. J. Cai, M. R. Morris, P. Liang, and M. S. Bernstein, "Generative Agents: Interactive Simulacra of Human Behavior," in *Proc. UIST*, 2023.

[15] L. Wang, C. Ma, X. Feng, Z. Zhang, H. Yang, J. Zhang et al., "A Survey on Large Language Model based Autonomous Agents," *Frontiers Comput. Sci.*, vol. 18, no. 6, 2024.

---

## Appendices (Visualizations)

* **1. Class Distribution**
    * ![Target outcome distribution](results/figures/class_distribution.png)

* **2. Feature Distributions**
    * ![Histograms for all 8 clinical features](results/figures/feature_distributions.png)

* **3. Feature Distributions by Outcome**
    * ![Box plots for features grouped by diabetes outcome](results/figures/features_by_outcome.png)

* **4. Correlation Heatmap**
    * ![Feature correlation matrix](results/figures/correlation_heatmap.png)

* **5. Confusion Matrices**
    * ![Confusion matrices for LR, RF, and ANN](results/figures/confusion_matrices.png)

* **6. ROC Curves**
    * ![ROC curves comparison](results/figures/roc_curves.png)

* **7. Model Performance Comparison**
    * ![Grouped bar chart of accuracy, precision, recall, F1, ROC-AUC](results/figures/model_performance_comparison.png)

* **8. Cross-Validation Results**
    * ![5-fold stratified cross-validation comparison](results/figures/cross_validation_comparison.png)

* **9. ANN Learning Curves**
    * ![Training and validation loss/accuracy over epochs](results/figures/mlp_learning_curve.png)

* **10. Feature Importance**
    * ![Random Forest feature importance bar chart](results/figures/rf_feature_importance.png)

* **11. Training Time Comparison**
    * ![Training time for all models](results/figures/training_time_comparison.png)

* **12. Inference Latency**
    * ![Inference latency per sample](results/figures/inference_latency_comparison.png)
