# Presentation Script — Diabetes Risk Prediction
## Mastan Vali Shaik | x24226807 | NCI

**Total duration: ~7 minutes**

---

## Slide 1: Title Slide (~30 seconds)

**What's on the slide:** Project title, your name, student ID, course, NCI logo

**Script:**

> "Hello everyone, my name is Mastan Vali Shaik, and I am a student in the MSc Artificial Intelligence programme at National College of Ireland. Today I will present my machine learning project titled **Diabetes Risk Prediction using Machine Learning and Deep Learning**. In this project, I built and compared three different models to predict whether a patient is likely to have diabetes, using simple health measurements."

---

## Slide 2: Problem & Research Question (~1 minute)

**What's on the slide:** Why diabetes prediction matters, the research question, key statistics

**Script:**

> "So, why diabetes prediction? Diabetes affects over 537 million people worldwide, and this number is expected to grow to 783 million by 2045. The problem is — if diabetes is not detected early, it can lead to serious health issues like heart disease, kidney failure, and vision loss.
>
> Currently, doctors use single tests like blood sugar levels to check for diabetes. But what if we could use **multiple health measurements together** — like glucose, BMI, age, and blood pressure — to make a better prediction?
>
> That's exactly what my project tries to answer. My research question is: **How accurately can machine learning and deep learning models predict diabetes from routine patient measurements, and which model gives the best balance of accuracy and speed?**"

---

## Slide 3: Dataset & Preprocessing (~1 minute)

**What's on the slide:** Dataset details, class distribution chart, preprocessing steps

**Script:**

> "For this project, I used the **Pima Indians Diabetes Dataset**. This is a well-known public dataset with **768 patient records** and **8 health features** — things like glucose level, blood pressure, BMI, age, and insulin.
>
> The target is a simple yes or no — does the patient have diabetes? About **65% of patients are non-diabetic** and **35% are diabetic**, so there is a moderate class imbalance.
>
> For preprocessing, I did three main things:
> 1. **Zero-value imputation** — some features had zeros where it's biologically impossible, like zero glucose or zero BMI. I replaced these with the median of the non-zero values.
> 2. **Stratified train/test split** — I split the data 80/20, keeping the class ratio the same in both sets.
> 3. **Standard scaling** — I normalised all features to have zero mean and equal variance, and I fitted the scaler only on the training data to avoid data leakage."

---

## Slide 4: Methods — Three Models (~1 minute 30 seconds)

**What's on the slide:** Three model cards (LR, RF, ANN) with key configurations

**Script:**

> "I trained three models, each one more complex than the last.
>
> **First, Logistic Regression** — this is my linear baseline. It's fast, simple, and easy to explain. I used GridSearchCV to find the best regularisation strength, and I set class weights to 'balanced' so the model pays more attention to the diabetic patients.
>
> **Second, Random Forest** — this is my main machine learning model. It's an ensemble of many decision trees that vote together. I used RandomizedSearchCV with 80 different parameter combinations to find the best settings — things like how many trees, how deep they go, and how many features to consider at each split.
>
> **Third, an Artificial Neural Network**, or MLP — this is my deep learning model. It has three hidden layers with 128, 64, and 32 neurons. I used the Adam optimiser with an adaptive learning rate and early stopping to prevent overfitting. I also used **SMOTE-style oversampling** — this creates synthetic copies of the minority class patients with small random noise added, so the network sees a balanced dataset during training.
>
> All three models were also validated using **5-fold stratified cross-validation** on the training data for robust estimates."

---

## Slide 5: Results & Performance (~1 minute 30 seconds)

**What's on the slide:** Performance comparison chart, ROC curves, results table, cross-validation chart

**Script:**

> "Now let's look at the results. The good news is — **all three models exceeded 80% accuracy**, which was our target.
>
> Looking at the numbers:
> - **Logistic Regression** achieved 82.5% accuracy with an F1-score of 0.75 and ROC-AUC of 0.88.
> - **Random Forest** also achieved 82.5% accuracy with the same F1-score, but a slightly higher ROC-AUC of 0.89.
> - **The ANN** achieved 82.5% accuracy as well, with a slightly lower F1 of 0.74, but matching the Random Forest's ROC-AUC of 0.89.
>
> The ROC curves show that all three models have strong discriminative ability — they can effectively separate diabetic from non-diabetic patients at different thresholds.
>
> For cross-validation, all models showed stable performance across different data folds, with small standard deviations — this means the results are reliable, not just a lucky split.
>
> In terms of **speed**, Logistic Regression is the fastest at inference — just 0.004 milliseconds per patient. The ANN trains the fastest at under 1 second. Random Forest takes longest to train because of the hyperparameter search, but it's still very fast at prediction."

---

## Slide 6: Error Analysis & Feature Importance (~1 minute)

**What's on the slide:** Confusion matrices, feature importance chart

**Script:**

> "Let me show you what the models get wrong and what features matter most.
>
> Looking at the **confusion matrices**, the main errors happen with patients who have **borderline glucose values** — between 120 and 140. These patients are right at the edge of the clinical threshold, so they're genuinely hard to classify.
>
> Another source of errors is patients who had **multiple zero values** that were imputed — the median imputation might not capture their true clinical picture.
>
> Now for **feature importance** — from the Random Forest analysis, **glucose is by far the most important predictor**, which makes clinical sense because glucose is the primary diagnostic marker for diabetes. After that, **BMI, age, and the diabetes pedigree function** are also strong predictors. Features like blood pressure and skin thickness are least important."

---

## Slide 7: Conclusions & Future Work (~30 seconds)

**What's on the slide:** Key conclusions, future work bullet points (RAG, LLMs, AI Agents)

**Script:**

> "To wrap up — this project successfully demonstrates that simple machine learning and deep learning models can predict diabetes from routine health measurements with over 80% accuracy. All three models are competitive, with Random Forest offering the best balance of performance and interpretability.
>
> For future work, I would like to explore three exciting directions:
> 1. **RAG systems** — to augment predictions with relevant medical literature.
> 2. **Large Language Models** — to explain the model's predictions in simple language for doctors and patients.
> 3. **AI Agents** — to build a complete diabetes management system that monitors patients continuously.
>
> Thank you for listening. I'm happy to take any questions."

---

## Quick Tips for Recording

- Speak slowly and clearly — you have 7 minutes, no need to rush
- Show the notebook or code briefly when you mention methods
- Point to specific parts of the charts when explaining results
- Keep your student ID (x24226807) visible on the title slide
- Practice once before recording — it will feel much smoother
