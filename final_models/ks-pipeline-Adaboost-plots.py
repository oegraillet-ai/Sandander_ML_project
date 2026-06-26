"""
Visual Performance Metrics: AdaBoost (v5)
Este script genera las visualizaciones clave para el modelo optimizado,
incluyendo la importancia de las variables para validar la ingeniería de features.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve, auc

# --- DEFINICIÓN DE RUTAS ---
BASE_DIR = r"D:\Weiterbildung2026\NeueFischeAIEngCurso\GivenMaterials\W8\ds-ml-project-template\data\Obj2\AdaBoost"
TEST_DATA_PATH = r"D:\Weiterbildung2026\NeueFischeAIEngCurso\GivenMaterials\W8\ds-ml-project-template\data\Obj2\LR-baseline\kickstarter_test_v5.csv"
MODEL_PATH = os.path.join(BASE_DIR, "kickstarter_adaboost_v5_optimized.pkl")

def export_adaboost_visuals():
    # 1. Carga de artefactos
    if not os.path.exists(MODEL_PATH):
        print(f"Error: No se encontró el modelo en {MODEL_PATH}")
        return

    pipeline = joblib.load(MODEL_PATH)
    df_test = pd.read_csv(TEST_DATA_PATH)
    
    X_test = df_test.drop(columns=['success'])
    y_test = df_test['success']

    # 2. Generación de predicciones
    y_pred = pipeline.predict(X_test)
    y_probs = pipeline.predict_proba(X_test)[:, 1]

    # --- PLOT 1: MATRIZ DE CONFUSIÓN ---
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Purples', cbar=False)
    plt.title('Confusion Matrix: AdaBoost Optimized (v5)\nFocus on Recall (Class 1)')
    plt.xlabel('Predicted Success (0: Fail, 1: Success)')
    plt.ylabel('True Outcome (0: Fail, 1: Success)')
    plt.savefig(os.path.join(BASE_DIR, "confusion_matrix_ada_v5.png"), dpi=300, bbox_inches='tight')
    plt.close()

    # --- PLOT 2: CURVA ROC ---
    fpr, tpr, _ = roc_curve(y_test, y_probs)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkviolet', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Naive Guess')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate (Recall)')
    plt.title('ROC Curve: AdaBoost Success Prediction')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.savefig(os.path.join(BASE_DIR, "roc_curve_ada_v5.png"), dpi=300, bbox_inches='tight')
    plt.close()

    # --- PLOT 3: IMPORTANCIA DE VARIABLES (CORREGIDO) ---
    # Extraemos el preprocesador y el transformador categórico (OneHotEncoder) de forma segura
    preprocessor = pipeline.named_steps['preprocessor']
    cat_encoder = preprocessor.named_transformers_['cat']
    
    # Obtenemos los nombres generados por el OneHotEncoder para las categorías
    cat_features = list(cat_encoder.get_feature_names_out(['category', 'country', 'launch_month', 'launch_year']))
    
    # Las numéricas las mapeamos a mano ya que sabemos exactamente cuáles son
    num_features = ['usd_goal', 'Duration']
    
    # Combinamos ambas listas para reconstruir el orden exacto del ColumnTransformer
    feature_names = num_features + cat_features
    
    # Extraemos las importancias desde el clasificador
    importances = pipeline.named_steps['classifier'].feature_importances_
    
    # Tomamos las top 10 para evitar saturación visual y facilitar la lectura
    indices = np.argsort(importances)[-10:]
    
    plt.figure(figsize=(10, 6))
    plt.title('Top 10 Feature Importances (AdaBoost v5)')
    plt.barh(range(len(indices)), importances[indices], color='mediumpurple', align='center')
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.xlabel('Relative Importance')
    plt.savefig(os.path.join(BASE_DIR, "feature_importance_ada_v5.png"), dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Visualizaciones generadas exitosamente en: {BASE_DIR}")

if __name__ == "__main__":
    export_adaboost_visuals()
    