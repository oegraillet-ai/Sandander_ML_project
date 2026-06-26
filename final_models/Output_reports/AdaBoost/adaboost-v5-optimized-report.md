# Technical Report: Optimized AdaBoost Model (v5)

## Executive Summary
Best CV F1-Score: 0.5683
Selected Hyperparameters: `{'classifier__learning_rate': 1.0, 'classifier__n_estimators': 200}`

## Training Performance
```text
              precision    recall  f1-score   support

           0       0.71      0.80      0.75    158043
           1       0.63      0.52      0.57    107053

    accuracy                           0.68    265096
   macro avg       0.67      0.66      0.66    265096
weighted avg       0.68      0.68      0.68    265096

```

## Methodology Details
* **Preprocessors:** Logarithmic transformation for skewed goals and scaling for campaign duration.
* **Ensemble Strategy:** AdaBoost focuses on correcting classification errors from previous weak learners.