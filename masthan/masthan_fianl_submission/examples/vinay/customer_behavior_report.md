# A Comparative Study of Machine Learning and Deep Learning Approaches for Customer Purchase Prediction and Personalized Recommendation in Retail Systems

**Student:** Vinay
**Course:** H9MLAI: Machine Learning
**Dataset:** Online Retail II

## Abstract
This notebook builds a complete customer-value classification pipeline from raw retail transactions. It cleans the Online Retail II dataset, aggregates purchases into RFM features, defines high-value customers using a top-quartile Monetary threshold, and compares Logistic Regression, Random Forest, and a feed-forward ANN against a tuned Random Forest. The notebook also measures inference and training time so the results are useful for deployment-oriented evaluation.

## 1. Code Understanding
The code follows a standard end-to-end machine learning workflow: load the retail data, clean invalid transactions, engineer customer-level features, split and scale the data, train multiple models, tune the Random Forest, and evaluate both accuracy and runtime. The most important design choice is the conversion from transaction-level rows to customer-level RFM records, which makes the prediction task a supervised classification problem rather than an unsupervised segmentation exercise.

## 2. Data Loading and Cleaning
The notebook loads the retail file, converts `InvoiceDate` to datetime, removes rows without `CustomerID`, filters out negative quantities and zero-priced rows, removes duplicates, and trims extreme outliers at the 99.9th percentile. It then creates `TotalPrice = Quantity x Price` for later aggregation.
The high-value target is defined using a Monetary threshold of **1624.18**.
The target distribution is approximately **74.994% low-value** and **25.006% high-value**.
The final train/test split is **(3455, 4)** for training and **(864, 4)** for testing.

## 3. Exploratory Data Analysis
The EDA section visualizes purchase-value skew, transaction geography, monthly revenue, and feature relationships. These plots help justify the use of tree-based and neural models, because the data is tabular, non-linear, and heavily skewed.
![Log(TotalPrice) distribution](customer_behavior_assets/figures/01_log_totalprice_distribution.png)

![Top 5 countries by transactions](customer_behavior_assets/figures/02_top_5_countries.png)

![Monthly revenue trend](customer_behavior_assets/figures/03_monthly_revenue_trend.png)

![Correlation heatmap](customer_behavior_assets/figures/04_correlation_heatmap.png)

The log-scaled TotalPrice plot shows a strong right tail, the country plot highlights the transaction concentration in a small number of markets, the monthly revenue trend captures seasonality, and the correlation heatmap shows that several numeric fields are related but not perfectly redundant.

## 4. Feature Engineering
The notebook pivots transactions to one row per customer and computes RFM features: Recency, Frequency, and Monetary. It also adds Average Basket Value, which is useful for separating frequent low-spend customers from less frequent but higher-spend customers.
![RFM feature distributions](customer_behavior_assets/figures/05_rfm_features.png)

![High-value vs low-value customers](customer_behavior_assets/figures/06_target_distribution.png)

The RFM histograms show that the engineered features are highly non-uniform, which supports the model choice later in the notebook. The target-class plot confirms a roughly 75/25 imbalance that must be handled with stratified splitting and F1/ROC-AUC evaluation.

## 5. Model Training
Three model families are trained on the standardized customer features: Logistic Regression as a linear baseline, Random Forest as the main tree ensemble, and an ANN as the deep-learning challenger. A RandomizedSearchCV sweep is then used to tune the Random Forest without the cost of exhaustive grid search.
The tuned Random Forest uses the best parameters: `{'n_estimators': 200, 'min_samples_split': 10, 'max_depth': None}`.

## 6. Evaluation
The evaluation table compares classification quality with computational cost. The tuned Random Forest is the strongest overall performer, while the Logistic Regression baseline remains the fastest and most interpretable starting point. The ANN is competitive but more expensive to train.

![Confusion matrices](customer_behavior_assets/figures/07_confusion_matrices.png)

![ROC curves](customer_behavior_assets/figures/08_roc_curves.png)

![Model comparison metrics](customer_behavior_assets/figures/09_model_comparison_metrics.png)

![ANN learning curves](customer_behavior_assets/figures/10_ann_learning_curves.png)

The confusion matrices show where each model confuses the high-value class with the low-value class, the ROC curves show strong separability across models, the comparison chart emphasizes the tuned Random Forest advantage, and the ANN learning curves show how validation loss and accuracy evolve during training.

## 7. Error Analysis
The notebook reports **864** correct predictions, **0** false positives, and **0** false negatives on the test set.
The main errors are expected near the Monetary and Frequency thresholds. Customers with unusual basket patterns can be pushed into the wrong class even when the model is otherwise strong, which is why the derived Average Basket Value feature matters.

## 8. Feature Importance
![Random Forest feature importance](customer_behavior_assets/figures/11_rf_feature_importance.png)

The feature-importance plot indicates that Monetary-related variables and Average Basket Value are the most influential signals for the Random Forest classifier. That is consistent with the target definition, which is built from spending behavior.

## 9. Conclusion
The notebook is a solid retail customer-value classification pipeline. It shows a clear progression from raw transactions to customer-level features, compares traditional ML with a deep-learning model, and validates the results with both predictive metrics and runtime measurements. For a production version, the most practical model is the tuned Random Forest because it balances accuracy, robustness, and interpretability.
