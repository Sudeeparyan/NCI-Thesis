# Diabetes Risk Prediction using Machine Learning and Deep Learning

**Mastan Vali Shaik**  
MSc in Artificial Intelligence (MSCAI1)  
H9MLAI: Machine Learning  
National College of Ireland  
Dublin, Ireland  
x24226807@student.ncirl.ie  
Student ID: 24226807

---

## Motivation and Introduction

Diabetes is a common health condition, and early detection can help reduce serious complications. For this project, I will use a small real healthcare dataset with routine medical measurements to predict whether a patient is likely to have diabetes.

This keeps the core idea in healthcare AI, but it is much simpler than medical named entity recognition because the task is standard binary classification on tabular data. The dataset is easy to download, easy to train on locally, and suitable for clear model comparison.

The project will compare traditional machine learning models with a small neural network. The goal is to produce a simple, reproducible healthcare project with useful performance results.

## Research Question

How accurately can simple machine learning and deep learning models predict diabetes from routine patient measurements, and which model gives the best balance of accuracy, F1-score, and inference speed?

## Initial Review of Literature

Early diabetes prediction studies often used linear models and tree-based methods on routine clinical measurements. Logistic Regression is a common baseline because it is fast and easy to explain. Random Forest usually performs well on structured medical data because it can model non-linear relationships and provide feature importance. Small feed-forward neural networks are also widely used when a deep learning comparison is required.

The main gap this project addresses is a practical comparison on a small public dataset that is simple enough to train quickly but still realistic enough to support a healthcare use case.

## Data Sources and Statistics

**Dataset:** Pima Indians Diabetes Dataset  
**Source:** Public CSV available online and downloadable locally  
**Size:** 768 patient records  
**Features:** 8 numerical health measurements  
**Target:** Binary diabetes outcome (0 = no diabetes, 1 = diabetes)

**Features include:** pregnancies, glucose, blood pressure, skin thickness, insulin, BMI, diabetes pedigree function, and age.  
**Split:** 70% train, 15% validation, 15% test

The dataset is small, public, and easy to download, which makes it suitable for a local project without any synthetic data generation.

## Methods

1. **Logistic Regression**  
   A fast and interpretable baseline for binary classification.

2. **Random Forest**  
   A stronger traditional machine learning model that handles non-linear patterns well.

3. **Artificial Neural Network (ANN / MLP)**  
   A small deep learning model with one or two dense layers for comparison against the classical models.

## Evaluation Methods

The models will be evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Training time
- Inference latency

I will also compare confusion matrices and feature importance, especially for the Random Forest model. This keeps the analysis simple and practical while still satisfying the course requirement to compare ML and deep learning methods.

## Dataset Download

The dataset will be downloaded locally before training. I will use a real public CSV from an online source and save it inside the `data/` folder so the project stays reproducible.

## References

1. Pima Indians Diabetes Dataset, UCI / public CSV mirror.
2. Scikit-learn documentation for Logistic Regression and Random Forest.
3. TensorFlow/Keras documentation for the ANN model.