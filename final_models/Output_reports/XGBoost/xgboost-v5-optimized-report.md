# Technical Report: Optimized XGBoost Model (v5)

## Executive Summary
This report details the optimization of the XGBoost classifier for Kickstarter success prediction. By using an ensemble of decision trees, the model captures non-linear relationships between financial goals and campaign timing.

**Best Cross-Validation F1-Score:** 0.5730
**Selected Parameters:** `{'classifier__learning_rate': 0.1, 'classifier__max_depth': 7, 'classifier__n_estimators': 200, 'classifier__subsample': 0.8}`

## Detailed Training Performance
```text
              precision    recall  f1-score   support

           0       0.72      0.82      0.77    158043
           1       0.67      0.53      0.59    107053

    accuracy                           0.70    265096
   macro avg       0.70      0.68      0.68    265096
weighted avg       0.70      0.70      0.70    265096

```

## Technical Insights
* **Non-Linear Dynamics:** Unlike Logistic Regression, XGBoost effectively handles interactions between categories and seasonal features.
* **Feature Engineering:** The inclusion of 'Duration' provides a critical signal for the model to distinguish between realistic and unrealistic campaign goals.
* **Safety Protocol:** Full pipeline encapsulation ensures that scaling and encoding statistics are calculated independently for each cross-validation fold.
