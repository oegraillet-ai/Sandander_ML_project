# Final Evaluation Report: Optimized Logistic Regression (v5)

## Executive Summary
Este reporte valida el rendimiento final del baseline optimizado en el set de prueba. El objetivo es confirmar que el modelo mantiene su capacidad predictiva fuera del entrenamiento.

**Final Test F1-Score:** 0.6158

## Detailed Classification Report (Test Set)
```text
              precision    recall  f1-score   support

           0       0.75      0.66      0.70     39511
           1       0.57      0.67      0.62     26763

    accuracy                           0.66     66274
   macro avg       0.66      0.66      0.66     66274
weighted avg       0.68      0.66      0.67     66274

```

## Technical Insights
* **Generalization Check:** Comparar este F1 (0.6158) con el F1 de entrenamiento (0.6147). Una diferencia mínima indica un modelo altamente estable.
* **Business Impact:** El modelo mantiene un Recall equilibrado, lo cual es vital para capturar proyectos exitosos bajo la dinámica de 'Todo o Nada' de Kickstarter.
* **Pipeline Integrity:** El preprocesamiento se ejecutó de forma encapsulada, garantizando que no hubo filtración de información del set de prueba.
