# Classification Metrics - Machine Learning

A comprehensive repository for learning and implementing **Classification Metrics** used to evaluate machine learning classification models. This repository covers accuracy, precision, recall, F1-score, confusion matrix, ROC-AUC, log loss, specificity, sensitivity, balanced accuracy, and Precision-Recall analysis using Python and Scikit-learn.

---

## 📚 About the Project

Building a classification model is only half the job. The other half is understanding **how well the model performs**.

Classification metrics help measure different aspects of model performance and are especially important when dealing with:

- Imbalanced datasets
- False positives
- False negatives
- Multiple classes
- Probability-based predictions

Different metrics answer different questions.

For example:

```text
Accuracy  → How many predictions were correct?
Precision → When the model predicts positive, how often is it correct?
Recall    → How many actual positives did the model find?
F1 Score  → How well does the model balance precision and recall?
ROC-AUC   → How well can the model separate classes?
```

---

# 🎯 Learning Objectives

By completing this repository, you will understand:

- Why model evaluation is important
- Confusion Matrix
- True Positive
- True Negative
- False Positive
- False Negative
- Accuracy
- Precision
- Recall
- Sensitivity
- Specificity
- F1 Score
- F-beta Score
- Balanced Accuracy
- Log Loss
- ROC Curve
- AUC
- Precision-Recall Curve
- Average Precision
- Classification Report
- Macro Average
- Micro Average
- Weighted Average
- Threshold tuning
- Metrics for imbalanced datasets
- Classification metrics using Scikit-learn

---

# 📖 Topics Covered

## 1. Classification Model Evaluation

Classification algorithms produce predictions such as:

```text
0 → Negative Class
1 → Positive Class
```

Examples:

```text
Spam / Not Spam
Disease / No Disease
Fraud / Not Fraud
Pass / Fail
Churn / No Churn
```

A model's accuracy alone may not fully describe its performance.

For example, suppose a dataset contains:

```text
990 Negative samples
10 Positive samples
```

A model predicting every observation as negative would achieve:

```text
Accuracy = 99%
```

But it would detect:

```text
0 / 10 positive samples
```

This is why multiple evaluation metrics are necessary.

---

# 🧩 Confusion Matrix

The **Confusion Matrix** is the foundation of many classification metrics.

For binary classification:

```text
                  Predicted
                Negative   Positive

Actual Negative     TN        FP

Actual Positive     FN        TP
```

Where:

### True Positive (TP)

The model predicts positive and the actual class is positive.

```text
Actual = 1
Predicted = 1
```

### True Negative (TN)

The model predicts negative and the actual class is negative.

```text
Actual = 0
Predicted = 0
```

### False Positive (FP)

The model predicts positive but the actual class is negative.

```text
Actual = 0
Predicted = 1
```

Also called a:

**Type I Error**

### False Negative (FN)

The model predicts negative but the actual class is positive.

```text
Actual = 1
Predicted = 0
```

Also called a:

**Type II Error**

---

# 📊 Confusion Matrix Using Scikit-Learn

```python
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)

print(cm)
```

Example output:

```text
[[90 10]
 [ 5 95]]
```

This means:

```text
TN = 90
FP = 10
FN = 5
TP = 95
```

---

# ✅ Accuracy

Accuracy measures the proportion of correct predictions.

### Formula

```text
Accuracy = (TP + TN) / (TP + TN + FP + FN)
```

Example:

```python
from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)
```

### When to Use

Accuracy works well when:

- Classes are reasonably balanced
- False positives and false negatives have similar costs

### Limitation

Accuracy can be misleading for highly imbalanced datasets.

---

# 🎯 Precision

Precision measures how many predicted positive observations were actually positive.

### Formula

```text
Precision = TP / (TP + FP)
```

In simple terms:

> Of everything the model predicted as positive, how much was actually positive?

Example:

```python
from sklearn.metrics import precision_score

precision = precision_score(y_test, y_pred)

print("Precision:", precision)
```

### High Precision

High precision means:

```text
Few False Positives
```

Precision is particularly important when false positives are expensive.

Example:

```text
Spam Detection
```

You may not want legitimate emails incorrectly classified as spam.

---

# 🔍 Recall

Recall measures how many actual positive observations were correctly identified.

### Formula

```text
Recall = TP / (TP + FN)
```

In simple terms:

> Of all actual positive cases, how many did the model find?

Example:

```python
from sklearn.metrics import recall_score

recall = recall_score(y_test, y_pred)

print("Recall:", recall)
```

### High Recall

High recall means:

```text
Few False Negatives
```

Recall is especially important when missing a positive case is costly.

Example:

```text
Disease Detection
```

Missing a genuinely positive patient may be more serious than sending some false alarms.

---

# ❤️ Sensitivity

Sensitivity is another name for **Recall**.

```text
Sensitivity = TP / (TP + FN)
```

Therefore:

```text
Sensitivity = Recall
```

---

# 🛡️ Specificity

Specificity measures how well the model identifies negative cases.

### Formula

```text
Specificity = TN / (TN + FP)
```

In simple terms:

> Of all actual negative cases, how many did the model correctly identify?

Example:

```python
from sklearn.metrics import confusion_matrix

tn, fp, fn, tp = confusion_matrix(
    y_test,
    y_pred
).ravel()

specificity = tn / (tn + fp)

print("Specificity:", specificity)
```

---

# ⚖️ Precision vs Recall

Precision and Recall focus on different types of errors.

| Metric | Focus |
|---|---|
| Precision | Reduce False Positives |
| Recall | Reduce False Negatives |

### Precision Example

```text
Fraud Detection
```

You may want a high precision model so that legitimate transactions are not constantly flagged.

### Recall Example

```text
Disease Detection
```

You may prioritize recall so that fewer actual disease cases are missed.

---

# 📐 F1 Score

F1 Score combines Precision and Recall into a single metric.

It is the **harmonic mean** of precision and recall.

### Formula

```text
F1 = 2 × (Precision × Recall)
     ----------------------------
       Precision + Recall
```

Example:

```python
from sklearn.metrics import f1_score

f1 = f1_score(y_test, y_pred)

print("F1 Score:", f1)
```

### When to Use

F1 Score is particularly useful when:

- Classes are imbalanced
- Both precision and recall are important
- You need a single metric balancing both

---

# 🧮 F-Beta Score

F-beta allows you to give more importance to either precision or recall.

### Formula

```text
Fβ = (1 + β²) ×
     (Precision × Recall)
     -----------------------
     (β² × Precision) + Recall
```

### Interpretation

```text
β = 1
→ Equal importance to Precision and Recall

β > 1
→ More importance to Recall

β < 1
→ More importance to Precision
```

Example:

```python
from sklearn.metrics import fbeta_score

score = fbeta_score(
    y_test,
    y_pred,
    beta=2
)

print("F2 Score:", score)
```

---

# ⚖️ Balanced Accuracy

Balanced Accuracy is useful for imbalanced classification datasets.

It is the average of sensitivity and specificity:

```text
Balanced Accuracy =
(Recall + Specificity) / 2
```

Example:

```python
from sklearn.metrics import balanced_accuracy_score

score = balanced_accuracy_score(
    y_test,
    y_pred
)

print("Balanced Accuracy:", score)
```

---

# 📉 Log Loss

**Log Loss**, also called **Cross-Entropy Loss**, evaluates the quality of predicted probabilities.

Unlike accuracy, it considers:

```text
How confident was the model?
```

For binary classification:

```text
Log Loss =
-1/n Σ [
    yᵢ log(pᵢ)
    +
    (1-yᵢ) log(1-pᵢ)
]
```

Lower Log Loss is better.

Example:

```python
from sklearn.metrics import log_loss

loss = log_loss(y_test, y_prob)

print("Log Loss:", loss)
```

Where:

```python
y_prob = model.predict_proba(X_test)[:, 1]
```

---

# 📈 ROC Curve

ROC stands for:

**Receiver Operating Characteristic**

The ROC Curve plots:

```text
True Positive Rate
        vs
False Positive Rate
```

Where:

```text
TPR = TP / (TP + FN)
```

and:

```text
FPR = FP / (FP + TN)
```

Example:

```python
from sklearn.metrics import roc_curve
import matplotlib.pyplot as plt

fpr, tpr, thresholds = roc_curve(
    y_test,
    y_prob
)

plt.plot(fpr, tpr)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.show()
```

---

# 🏆 AUC

AUC stands for:

**Area Under the ROC Curve**

It measures how well a model separates positive and negative classes across thresholds.

Example:

```python
from sklearn.metrics import roc_auc_score

auc = roc_auc_score(
    y_test,
    y_prob
)

print("ROC-AUC:", auc)
```

### General Interpretation

```text
AUC ≈ 1.0
→ Excellent discrimination

AUC ≈ 0.5
→ Random-like discrimination

AUC < 0.5
→ Worse than random
```

AUC should be interpreted in context rather than treated as a universal quality score.

---

# 📊 Precision-Recall Curve

A Precision-Recall Curve shows the relationship between:

```text
Precision
    vs
Recall
```

It is particularly informative when the positive class is rare.

Example:

```python
from sklearn.metrics import precision_recall_curve
import matplotlib.pyplot as plt

precision, recall, thresholds = precision_recall_curve(
    y_test,
    y_prob
)

plt.plot(recall, precision)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.show()
```

---

# 📌 Average Precision

Average Precision summarizes the Precision-Recall relationship across thresholds.

Example:

```python
from sklearn.metrics import average_precision_score

ap = average_precision_score(
    y_test,
    y_prob
)

print("Average Precision:", ap)
```

Average Precision is often useful for evaluating models on imbalanced classification problems.

---

# 📋 Classification Report

Scikit-learn provides a convenient classification report containing:

- Precision
- Recall
- F1 Score
- Support

Example:

```python
from sklearn.metrics import classification_report

report = classification_report(
    y_test,
    y_pred
)

print(report)
```

Example format:

```text
              precision    recall  f1-score   support

           0       0.92      0.95      0.93       100
           1       0.94      0.91      0.92       100

    accuracy                           0.93       200
   macro avg       0.93      0.93      0.93       200
weighted avg       0.93      0.93      0.93       200
```

---

# 🧠 Macro, Micro and Weighted Average

These averaging methods become especially important for **multiclass classification**.

## Macro Average

Calculate the metric independently for each class and then take the average.

```text
Macro Average =
Metric₁ + Metric₂ + ... + Metricₙ
---------------------------------
              n
```

Every class receives equal importance.

---

## Micro Average

Aggregate all:

```text
TP
FP
FN
```

across classes before calculating the metric.

Micro averaging gives more influence to classes with more samples.

---

## Weighted Average

Calculate the metric for each class and then weight it according to the number of samples in that class.

Weighted average is useful when class sizes are unequal.

---

# 🎚️ Classification Threshold

Many classification models produce probabilities.

Example:

```text
0.91
0.76
0.53
0.42
0.18
```

A threshold converts these probabilities into class labels.

With the default threshold:

```text
Probability ≥ 0.5 → Class 1
Probability < 0.5 → Class 0
```

But the threshold does not always have to be `0.5`.

For example:

```text
Threshold = 0.3
```

can increase recall but may also increase false positives.

Therefore, threshold selection can be used to balance business or application requirements.

---

# 🔄 Precision-Recall Tradeoff

Increasing recall often causes precision to decrease.

Similarly:

```text
Higher Precision
        ↕
Lower Recall
```

and:

```text
Higher Recall
        ↕
Lower Precision
```

There is usually no single threshold that maximizes everything simultaneously.

---

# 🧪 Complete Metrics Example

```python
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    log_loss
)

# Predictions
y_pred = model.predict(X_test)

# Probabilities
y_prob = model.predict_proba(X_test)[:, 1]

# Metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_prob)
loss = log_loss(y_test, y_prob)

print("Accuracy :", accuracy)
print("Precision:", precision)
print("Recall   :", recall)
print("F1 Score :", f1)
print("ROC-AUC  :", auc)
print("Log Loss :", loss)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))
```

---

# 🧭 Choosing the Right Metric

| Situation | Recommended Metric |
|---|---|
| Balanced classes | Accuracy |
| False positives are costly | Precision |
| False negatives are costly | Recall |
| Precision and Recall both matter | F1 Score |
| Strongly imbalanced data | F1 / PR-AUC / Balanced Accuracy |
| Probability quality matters | Log Loss |
| Threshold-independent ranking | ROC-AUC |
| Rare positive class | Precision-Recall Curve / Average Precision |
| Negative-class detection | Specificity |

---

# 🚨 Imbalanced Classification

An imbalanced dataset contains classes with very different numbers of samples.

Example:

```text
Class 0 → 950 samples
Class 1 → 50 samples
```

A model can achieve high accuracy without actually identifying many Class 1 samples.

Therefore, for imbalanced datasets, examine metrics such as:

- Precision
- Recall
- F1 Score
- Balanced Accuracy
- ROC-AUC
- Precision-Recall Curve
- Average Precision

Do not rely on accuracy alone.

---

# 📊 Visualization of Confusion Matrix

A heatmap makes the confusion matrix easier to understand.

```python
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()
```

---

# 🛠️ Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

---

# 🔄 Classification Evaluation Workflow

```text
Dataset
   ↓
Train Classification Model
   ↓
Generate Predictions
   ↓
Generate Probabilities
   ↓
Confusion Matrix
   ↓
Accuracy
Precision
Recall
F1 Score
Specificity
   ↓
ROC Curve / ROC-AUC
   ↓
Precision-Recall Curve
   ↓
Log Loss
   ↓
Threshold Analysis
   ↓
Final Model Evaluation
```

---

# 🌍 Real-World Applications

Classification metrics are used across many machine learning applications:

- Medical Diagnosis
- Fraud Detection
- Spam Detection
- Credit Risk Assessment
- Customer Churn Prediction
- Intrusion Detection
- Recommendation Systems
- Sentiment Classification
- Loan Default Prediction
- Marketing Campaign Response
- Quality Control
- Anomaly Detection

---

# 💡 Key Insights

### Accuracy

Good for balanced datasets.

### Precision

Focuses on reducing false positives.

### Recall

Focuses on reducing false negatives.

### F1 Score

Balances precision and recall.

### Specificity

Measures how well negative samples are identified.

### ROC-AUC

Measures class-ranking performance across thresholds.

### Precision-Recall

Especially useful when the positive class is rare.

### Log Loss

Measures the quality and confidence of predicted probabilities.

---

# 🆚 Classification Metrics Summary

| Metric | Formula | Main Purpose |
|---|---|---|
| Accuracy | `(TP+TN)/(TP+TN+FP+FN)` | Overall correctness |
| Precision | `TP/(TP+FP)` | Reduce false positives |
| Recall | `TP/(TP+FN)` | Reduce false negatives |
| Specificity | `TN/(TN+FP)` | Identify negatives |
| F1 Score | `2PR/(P+R)` | Balance precision & recall |
| Balanced Accuracy | `(Recall+Specificity)/2` | Imbalanced datasets |
| ROC-AUC | Area under ROC | Class discrimination |
| Log Loss | Cross-Entropy | Probability quality |
| Average Precision | PR summary | Rare positive class |

---

# 🧠 Key Takeaways

- A classification model should not be evaluated using accuracy alone.
- The Confusion Matrix is the foundation of binary classification evaluation.
- Precision focuses on false positives.
- Recall focuses on false negatives.
- Sensitivity is another name for recall.
- Specificity measures the ability to identify negative cases.
- F1 Score balances precision and recall.
- Balanced Accuracy is useful for imbalanced datasets.
- ROC-AUC evaluates ranking performance across thresholds.
- Precision-Recall analysis is especially useful for rare positive classes.
- Log Loss evaluates predicted probabilities rather than just class labels.
- Classification thresholds can be adjusted depending on application requirements.
- Macro, Micro, and Weighted averages are important for multiclass classification.
- The best metric depends on the problem, data distribution, and cost of errors.

---

# 🚀 Future Improvements

- Add complete binary classification examples
- Add multiclass classification metrics
- Add interactive threshold analysis
- Add ROC-AUC visualizations
- Add Precision-Recall comparisons
- Add imbalanced dataset experiments
- Compare multiple classification models
- Add threshold optimization experiments
- Add real-world classification datasets
- Add model evaluation dashboards
- Add cross-validation metric comparison
- Add end-to-end classification projects

---

# 📚 Learning Resources

- *Introduction to Statistical Learning (ISLR)*
- *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow*
- Scikit-learn Documentation
- Andrew Ng Machine Learning Course
- StatQuest

---

# 👨‍💻 Author

**Maganpreet Singh**

B.Tech Computer Science & Engineering

**Machine Learning | Data Science | Python**

---

# ⭐ Support

If you find this repository useful for learning Classification Metrics, consider giving it a ⭐ on GitHub.

**Keep learning. Keep building. Keep experimenting. 🚀**
