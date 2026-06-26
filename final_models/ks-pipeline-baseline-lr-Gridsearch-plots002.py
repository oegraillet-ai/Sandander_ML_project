"""
Visual Performance Metrics Script (v5): 
Este script carga la pipeline optimizada y genera las visualizaciones 
estratégicas para validar el modelo en el contexto de Kickstarter.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
from sklearn.metrics import confusion_matrix, roc_curve, auc

# --- PATH DEFINITIONS ---
# Directory for the new Obj2 Baseline
BASE_DIR = r"D:\Weiterbildung2026\NeueFischeAIEngCurso\GivenMaterials\W8\ds-ml-project-template\data\Obj2\LR-baseline"
MODEL_PATH = os.path.join(BASE_DIR, "kickstarter_baseline_v5_optimized.pkl")
TEST_DATA_PATH = os.path.join(BASE_DIR, "kickstarter_test_v5.csv")

def export_v5_visual_metrics():
    # 1. Carga de la Pipeline y el Dataset de Prueba
    # El archivo .pkl contiene tanto el ColumnTransformer como el modelo optimizado
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model not found at {MODEL_PATH}")
        return

    print("Cargando modelo y datos de prueba v5...")
    model = joblib.load(MODEL_PATH)
    df_test = pd.read_csv(TEST_DATA_PATH)
    
    X_test = df_test.drop(columns=['success'])
    y_test = df_test['success']

    # 2. Generación de predicciones y probabilidades
    # predict_proba() es esencial para calcular el AUC de la curva ROC
    y_pred = model.predict(X_test)
    y_probs = model.predict_proba(X_test)[:, 1] 

    # --- PLOT 1: CONFUSION MATRIX ---
    # Fundamental para visualizar cuántos proyectos exitosos perdemos (False Negatives)
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', cbar=False)
    plt.title('Confusion Matrix: Optimized Logistic Regression (v5)\n(Kickstarter "All-or-Nothing" Context)')
    plt.xlabel('Predicted Success (0: Fail, 1: Success)')
    plt.ylabel('True Outcome (0: Fail, 1: Success)')
    
    cm_filename = os.path.join(BASE_DIR, "confusion_matrix_v5.png")
    plt.savefig(cm_filename, dpi=300, bbox_inches='tight')
    print(f"Confusion Matrix saved as: {cm_filename}")
    plt.close() 

    # --- PLOT 2: ROC CURVE ---
    # El AUC mide la capacidad del modelo para distinguir el éxito bajo presión temporal
    fpr, tpr, _ = roc_curve(y_test, y_probs)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkgreen', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
    
    # CORRECCIÓN: Se añadieron las listas [0, 1] y [0, 1] para trazar la línea diagonal base
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Guess')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (Fallar al predecir fracasos)')
    plt.ylabel('True Positive Rate (Acierto en éxitos)')
    plt.title('ROC Curve: Logistic Regression v5 Optimized')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    
    roc_filename = os.path.join(BASE_DIR, "roc_curve_v5.png")
    plt.savefig(roc_filename, dpi=300, bbox_inches='tight')
    print(f"ROC Curve saved as: {roc_filename}")
    plt.close()

    print("\nVisual report generation complete. Check the Obj2 directory.")

if __name__ == "__main__":
    export_v5_visual_metrics()
    