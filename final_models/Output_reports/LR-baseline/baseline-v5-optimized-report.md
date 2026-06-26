# Optimized Baseline Report: Logistic Regression (v5)

## Best Model Summary
- **Best Cross-Validation F1-Score:** 0.6147
- **Optimized Parameters:** `{'classifier__C': 100, 'classifier__solver': 'liblinear'}`

## Training Set Report (Best Estimator)
```text
              precision    recall  f1-score   support

           0       0.75      0.66      0.70    158043
           1       0.57      0.67      0.62    107053

    accuracy                           0.66    265096
   macro avg       0.66      0.66      0.66    265096
weighted avg       0.67      0.66      0.67    265096

```

## Technical Configuration
- **Preprocessing:** Log transformation (usd_goal), Scaling (Duration), OHE (drop='first').
- **Methodology:** Stratified 5-Fold Cross-Validation.
