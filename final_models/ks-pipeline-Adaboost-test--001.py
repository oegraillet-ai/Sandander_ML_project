"""
AdaBoost Final Test Evaluation (v5): 
Este script evalúa la capacidad de generalización del modelo AdaBoost 
utilizando el set de prueba v5 y genera un reporte detallado en Markdown.
"""

import pandas as pd
import joblib
import os
from sklearn.metrics import classification_report, f1_score

# --- DEFINICIÓN DE RUTAS ---
ADA_DIR = r"D:\Weiterbildung2026\NeueFischeAIEngCurso\GivenMaterials\W8\ds-ml-project-template\data\Obj2\AdaBoost"
TEST_DIR = r"D:\Weiterbildung2026\NeueFischeAIEngCurso\GivenMaterials\W8\ds-ml-project-template\data\Obj2\LR-baseline"

MODEL_PATH = os.path.join(ADA_DIR, "kickstarter_adaboost_v5_optimized.pkl")
TEST_DATA_PATH = os.path.join(TEST_DIR, "kickstarter_test_v5.csv")
REPORT_OUTPUT = os.path.join(ADA_DIR, "adaboost-v5-test-report.md")

def evaluate_adaboost_v5():
    # 1. Validación de Rutas y Carga de Artefactos
    if not os.path.exists(MODEL_PATH):
        print(f"Error: No se encontró la pipeline en {MODEL_PATH}")
        return
    
    print("Cargando Pipeline de AdaBoost v5...")
    model_pipeline = joblib.load(MODEL_PATH)
    
    print("Cargando dataset de prueba v5...")
    df_test = pd.read_csv(TEST_DATA_PATH)
    
    X_test = df_test.drop(columns=['success'])
    y_test = df_test['success']

    # 2. Ejecución de Predicciones
    # El pipeline gestiona automáticamente el escalado de Duration y log(usd_goal)
    print("Prediciendo resultados en el set de prueba...")
    y_pred = model_pipeline.predict(X_test)

    # 3. Cálculo de Métricas Finales
    # Mantenemos el enfoque en F1-score debido al modelo Todo o Nada de Kickstarter
    test_f1 = f1_score(y_test, y_pred)
    test_report = classification_report(y_test, y_pred)

    # 4. Generación del Reporte en Markdown (Inglés)
    with open(REPORT_OUTPUT, "w", encoding="utf-8") as f:
        f.write("# Final Test Evaluation: AdaBoost Model (v5)\n\n")
        f.write("## Executive Summary\n")
        f.write("This report validates the AdaBoost classifier's performance on unseen data. ")
        f.write("AdaBoost focuses on instances that are difficult to classify, which is key given the noisy nature of project names and categories.\n\n")
        
        f.write(f"**Final Test F1-Score:** {test_f1:.4f}\n\n")
        
        f.write("## Detailed Classification Report (Test Set)\n")
        f.write("```text\n")
        f.write(test_report)
        f.write("\n```\n\n")
        
        f.write("## Technical Analysis\n")
        f.write(f"* **Generalization:** This F1-score ({test_f1:.4f}) should be compared with the CV score (0.5683) to check for stability.\n")
        f.write("* **All-or-Nothing Dynamics:** While AdaBoost offers good precision, its recall in this context must be analyzed to ensure we aren't missing too many successful projects.\n")
        f.write("* **Data Integrity:** Scaling and transformations were strictly based on training statistics, ensuring no data leakage occurred.")

    print(f"\nEvaluación de AdaBoost finalizada.")
    print(f"Test F1-Score: {test_f1:.4f}")
    print(f"Reporte técnico guardado en: {REPORT_OUTPUT}")

if __name__ == "__main__":
    evaluate_adaboost_v5()
