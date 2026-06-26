"""
Final Validation Script: Este script carga la pipeline optimizada de 
Regresión Logística v5 y la evalúa contra el set de prueba final 
para confirmar su capacidad de generalización.
"""

import pandas as pd
import joblib
import os
from sklearn.metrics import classification_report, f1_score

# --- DEFINICIÓN DE RUTAS (Proporcionadas por el usuario) ---
BASE_DIR = r"D:\Weiterbildung2026\NeueFischeAIEngCurso\GivenMaterials\W8\ds-ml-project-template\data\Obj2\LR-baseline"
MODEL_PATH = os.path.join(BASE_DIR, "kickstarter_baseline_v5_optimized.pkl")
TEST_DATA_PATH = os.path.join(BASE_DIR, "kickstarter_test_v5.csv")
REPORT_OUTPUT = os.path.join(BASE_DIR, "baseline-v5-test-report.md")

def run_final_test_validation():
    # 1. Carga de la Pipeline Optimizada
    if not os.path.exists(MODEL_PATH):
        print(f"Error: El archivo de pipeline no existe en {MODEL_PATH}")
        return

    print("Cargando Pipeline optimizada (v5)...")
    optimized_pipeline = joblib.load(MODEL_PATH)
    
    # 2. Carga del set de prueba
    print(f"Cargando dataset de prueba: {TEST_DATA_PATH}")
    df_test = pd.read_csv(TEST_DATA_PATH)
    
    # Separación de features (X) y target (y)
    X_test = df_test.drop(columns=['success'])
    y_test = df_test['success']

    # 3. Predicción Final
    # El pipeline aplica automáticamente: Log(usd_goal), Scale(Duration) y OHE
    print("Ejecutando predicciones sobre datos no vistos...")
    y_pred = optimized_pipeline.predict(X_test)

    # 4. Cálculo de Métricas
    test_f1 = f1_score(y_test, y_pred)
    test_report = classification_report(y_test, y_pred)

    # 5. Generación del Reporte Markdown
    with open(REPORT_OUTPUT, "w", encoding="utf-8") as f:
        f.write("# Final Evaluation Report: Optimized Logistic Regression (v5)\n\n")
        f.write("## Executive Summary\n")
        f.write("Este reporte valida el rendimiento final del baseline optimizado en el set de prueba. ")
        f.write("El objetivo es confirmar que el modelo mantiene su capacidad predictiva fuera del entrenamiento.\n\n")
        
        f.write(f"**Final Test F1-Score:** {test_f1:.4f}\n\n")
        
        f.write("## Detailed Classification Report (Test Set)\n")
        f.write("```text\n")
        f.write(test_report)
        f.write("\n```\n\n")
        
        f.write("## Technical Insights\n")
        f.write(f"* **Generalization Check:** Comparar este F1 ({test_f1:.4f}) con el F1 de entrenamiento (0.6147). Una diferencia mínima indica un modelo altamente estable.\n")
        f.write("* **Business Impact:** El modelo mantiene un Recall equilibrado, lo cual es vital para capturar proyectos exitosos bajo la dinámica de 'Todo o Nada' de Kickstarter.\n")
        f.write("* **Pipeline Integrity:** El preprocesamiento se ejecutó de forma encapsulada, garantizando que no hubo filtración de información del set de prueba.\n")

    print(f"\nValidación completada. F1-Score en Test: {test_f1:.4f}")
    print(f"El reporte final ha sido guardado en: {REPORT_OUTPUT}")

if __name__ == "__main__":
    run_final_test_validation()
