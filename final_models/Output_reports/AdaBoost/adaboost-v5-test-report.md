# Final Test Evaluation: AdaBoost Model (v5)

## Executive Summary
This report validates the AdaBoost classifier's performance on unseen data. AdaBoost focuses on instances that are difficult to classify, which is key given the noisy nature of project names and categories.

**Final Test F1-Score:** 0.5672

## Detailed Classification Report (Test Set)
```text
              precision    recall  f1-score   support

           0       0.71      0.80      0.75     39511
           1       0.63      0.51      0.57     26763

    accuracy                           0.68     66274
   macro avg       0.67      0.66      0.66     66274
weighted avg       0.68      0.68      0.68     66274

```

## Technical Analysis
* **Generalization:** This F1-score (0.5672) should be compared with the CV score (0.5683) to check for stability.
* **All-or-Nothing Dynamics:** While AdaBoost offers good precision, its recall in this context must be analyzed to ensure we aren't missing too many successful projects.
* **Data Integrity:** Scaling and transformations were strictly based on training statistics, ensuring no data leakage occurred.