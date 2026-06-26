# Final Evaluation Report: Balanced XGBoost Model (v5)

## Executive Summary
This report presents the final testing results of the XGBoost model, optimized with a balanced weight approach. The evaluation focuses on the model's ability to generalize on unseen data from the Kickstarter platform.

**Final Test F1-Score:** 0.6361

## Detailed Classification Report (Test Set)
```text
              precision    recall  f1-score   support

           0       0.76      0.66      0.71     39511
           1       0.58      0.70      0.64     26763

    accuracy                           0.68     66274
   macro avg       0.67      0.68      0.67     66274
weighted avg       0.69      0.68      0.68     66274

```

## Technical Insights & Tutor's Guidance
* **Performance Stability:** Comparing this F1-Score (0.6361) with the Training Score (0.65) confirms if the model is overfitting or maintaining its predictive power.
* **Strategic Recall:** In the context of Kickstarter's 'All-or-Nothing' model, the high recall observed in training (0.72) is a key success factor to avoid missing viable projects.
* **Operational Integrity:** By using the joblib pipeline, we ensured that the specific transformations for 'Duration' and 'usd_goal' were applied consistently without data leakage.
