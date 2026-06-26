"""
XGBoost Visual Metrics Script (v5): 
Este script carga la pipeline de XGBoost optimizada y genera la 
Matriz de Confusión y la Curva ROC en el directorio del modelo.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
from sklearn.metrics import confusion_matrix, roc_curve, auc

# --- DEFINICIÓN DE RUTAS ---
# Ubicación del pipeline balanceado y carpeta de salida para imágenes
PIPELINE_PATH = r"D:\Weiterbildung2026\NeueFischeAIEngCurso\GivenMaterials\W8\ds-ml-project-template\data\Obj2\XGBoost\kickstarter_xgboost_balanced_v5.pkl"
TEST_DATA_PATH = r"D:\Weiterbildung2026\NeueFischeAIEngCurso\GivenMaterials\W8\ds-ml-project-template\data\Obj2\LR-baseline\kickstarter_test_v5.csv"
OUTPUT_DIR = os.path.dirname(PIPELINE_PATH)

def generate_v5_xgboost_visuals():
    # 1. Validación de existencia de archivos (Prevención de errores)
    if not os.path.exists(PIPELINE_PATH):
        print(f"Error: No se encontró el pipeline en {PIPELINE_PATH}")
        return
    if not os.path.exists(TEST_DATA_PATH):
        print(f"Error: No se encontró el dataset de prueba en {TEST_DATA_PATH}")
        return

    # 2. Carga de artefactos
    print("Cargando Pipeline y datos de prueba...")
    model_pipeline = joblib.load(PIPELINE_PATH)
    df_test = pd.read_csv(TEST_DATA_PATH)
    
    X_test = df_test.drop(columns=['success'])
    y_test = df_test['success']

    # 3. Generación de predicciones y probabilidades
    # predict_proba es crucial para la curva ROC y entender la confianza del modelo
    y_pred = model_pipeline.predict(X_test)
    y_probs = model_pipeline.predict_proba(X_test)[:, 1] 

    # --- GRÁFICA 1: MATRIZ DE CONFUSIÓN ---
    # Visualiza el balance entre Precision y Recall bajo el modelo Todo o Nada
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', cbar=False)
    plt.title('Confusion Matrix: XGBoost Balanced (v5)\nKickstarter Context')
    plt.xlabel('Predicted Success (0: Fail, 1: Success)')
    plt.ylabel('True Outcome (0: Fail, 1: Success)')
    
    cm_path = os.path.join(OUTPUT_DIR, "confusion_matrix_xgboost_v5.png")
    plt.savefig(cm_path, dpi=300, bbox_inches='tight')
    print(f"Matriz de Confusión guardada en: {cm_path}")
    plt.close()

    # --- GRÁFICA 2: CURVA ROC ---
    # Mide la capacidad de separación del modelo (AUC)
    fpr, tpr, _ = roc_curve(y_test, y_probs)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
    
    # CORRECCIÓN: Se añadieron las secuencias de coordenadas [0, 1] y [0, 1] para la línea diagonal
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Guess')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (Falsas Alarmas)')
    plt.ylabel('True Positive Rate (Éxitos Detectados)')
    plt.title('ROC Curve: XGBoost Balanced (v5)')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    
    roc_path = os.path.join(OUTPUT_DIR, "roc_curve_xgboost_v5.png")
    plt.savefig(roc_path, dpi=300, bbox_inches='tight')
    print(f"Curva ROC guardada en: {roc_path}")
    plt.close()

    print("\nVisualización completada con éxito.")

if __name__ == "__main__":
    generate_v5_xgboost_visuals()
    