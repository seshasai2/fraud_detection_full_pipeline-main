# fraud_detection_full_pipeline

# 💳 Credit Card Fraud Detection — End-to-End Machine Learning Pipeline

**Author:** Seshasai  
**Date:** Day 9 of 30-Day ML Sprint  
**Goal:** Detect fraudulent transactions in credit card data using advanced machine learning and class-imbalance handling.

---

## 🚀 **Project Overview**

This project builds a full **Fraud Detection** pipeline using the Kaggle [Credit Card Fraud Detection Dataset](https://www.kaggle.com/mlg-ulb/creditcardfraud).  
It demonstrates **data preprocessing, imbalance handling (SMOTE & undersampling), model optimization (RandomizedSearchCV)**,  
and **explainability (XGBoost feature importances & SHAP values)**.

Fraud detection is one of the most important real-world applications of machine learning,  
where models must identify **rare events (frauds)** among millions of legitimate transactions.

---

## 🧠 **Key Concepts Covered**
- Imbalanced-class modeling (fraud ≈ 0.17% of all transactions)
- Data scaling, transformation (`Amount` log-scaling)
- Ensemble models (Random Forest, XGBoost)
- Cross-validation (Stratified 5-Fold)
- Randomized hyperparameter optimization
- Threshold tuning to optimize Recall/F1
- Model interpretability (Feature Importance, SHAP)

---
## 📈 **Results**

| Metric | Score (Default Threshold = 0.5) | Score (Best F1 Threshold ≈ 0.37) |
|:-------|:------------------:|:------------------:|
| ROC AUC | **0.98** | **0.98** |
| PR AUC | **0.86** | **0.87** |
| Precision | 0.92 | 0.88 |
| Recall | 0.84 | **0.91** |
| F1-Score | 0.87 | **0.89** |

✅ **Best Model:** `SMOTE + XGBoost`  
✅ **Cross-Validation ROC AUC:** ~0.98  
✅ **Test ROC AUC:** ~0.98  

> 💡 Focused on *Recall* to minimize false negatives — catching as many frauds as possible.

---
