# Technical Report: Balanced XGBoost Model (v5)

**Calculated scale_pos_weight:** 1.4763

## Performance Analysis
```text
              precision    recall  f1-score   support

           0       0.78      0.67      0.72    158043
           1       0.60      0.72      0.65    107053

    accuracy                           0.69    265096
   macro avg       0.69      0.69      0.69    265096
weighted avg       0.70      0.69      0.69    265096

```

## Tutor's Insight
By adjusting the positive class weight, we have forced the model to prioritize the identification of successful campaigns, aligning with Kickstarter's financial dynamics.