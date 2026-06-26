"""
XGBoost Final Test Evaluation (v5): 
Este script carga la pipeline balanceada de XGBoost y la somete al 
set de prueba final para validar su rendimiento en el mundo real.
"""

import pandas as pd
import joblib
import os
from sklearn.metrics import classification_report, f1_score

# --- DEFINICIÓN DE RUTAS ---
# Ubicación del pipeline balanceado
MODEL_PATH = r"D:\Weiterbildung2026\NeueFischeAIEngCurso\GivenMaterials\W8\ds-ml-project-template\data\Obj2\XGBoost\kickstarter_xgboost_balanced_v5.pkl"
# Ubicación del dataset de prueba (v5)
TEST_DATA_PATH = r"D:\Weiterbildung2026\NeueFischeAIEngCurso\GivenMaterials\W8\ds-ml-project-template\data\Obj2\LR-baseline\kickstarter_test_v5.csv"
# Ubicación del reporte (misma que el pipeline)
REPORT_OUTPUT = r"D:\Weiterbildung2026\NeueFischeAIEngCurso\GivenMaterials\W8\ds-ml-project-template\data\Obj2\XGBoost\xgboost-balanced-v5-test-report.md"

def evaluate_balanced_xgboost_test():
    # 1. Verificación de seguridad y carga de archivos
    if not os.path.exists(MODEL_PATH):
        print(f"Error Crítico: No se encontró el archivo del modelo en: {MODEL_PATH}")
        return
    
    if not os.path.exists(TEST_DATA_PATH):
        print(f"Error Crítico: No se encontró el dataset de prueba en: {TEST_DATA_PATH}")
        return

    print("Cargando Pipeline de XGBoost Balanced v5...")
    model_pipeline = joblib.load(MODEL_PATH)
    
    print("Cargando dataset de prueba...")
    df_test = pd.read_csv(TEST_DATA_PATH)
    
    # Separación de características y target
    X_test = df_test.drop(columns=['success'])
    y_test = df_test['success']

    # 2. Ejecución de predicciones
    # El pipeline aplica automáticamente: log(usd_goal), scale(Duration) y OneHotEncoding
    print("Realizando predicciones sobre datos no vistos...")
    y_pred = model_pipeline.predict(X_test)

    # 3. Cálculo de métricas finales
    final_f1 = f1_score(y_test, y_pred)
    full_report = classification_report(y_test, y_pred)

    # 4. Generación del Reporte Markdown (en inglés como se solicitó)
    with open(REPORT_OUTPUT, "w", encoding="utf-8") as f:
        f.write("# Final Evaluation Report: Balanced XGBoost Model (v5)\n\n")
        f.write("## Executive Summary\n")
        f.write("This report presents the final testing results of the XGBoost model, optimized with a balanced weight approach. ")
        f.write("The evaluation focuses on the model's ability to generalize on unseen data from the Kickstarter platform.\n\n")
        
        f.write(f"**Final Test F1-Score:** {final_f1:.4f}\n\n")
        
        f.write("## Detailed Classification Report (Test Set)\n")
        f.write("```text\n")
        f.write(full_report)
        f.write("\n```\n\n")
        
        f.write("## Technical Insights & Tutor's Guidance\n")
        f.write(f"* **Performance Stability:** Comparing this F1-Score ({final_f1:.4f}) with the Training Score (0.65) confirms if the model is overfitting or maintaining its predictive power.\n")
        f.write("* **Strategic Recall:** In the context of Kickstarter's 'All-or-Nothing' model, the high recall observed in training (0.72) is a key success factor to avoid missing viable projects.\n")
        f.write("* **Operational Integrity:** By using the joblib pipeline, we ensured that the specific transformations for 'Duration' and 'usd_goal' were applied consistently without data leakage.\n")

    print(f"\n¡Validación final completada!")
    print(f"Final Test F1-Score: {final_f1:.4f}")
    print(f"Reporte técnico generado en: {REPORT_OUTPUT}")

if __name__ == "__main__":
    evaluate_balanced_xgboost_test()
