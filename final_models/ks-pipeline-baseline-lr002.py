"""
Baseline Training & Reporting Script (v5) - CORREGIDO:
Se actualiza la referencia de 'main_category' a 'category' para 
alinearse con la estructura del dataset v4/v5.
"""

import pandas as pd
import numpy as np
import os
import joblib
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score

# --- DEFINICIÓN DE RUTAS ---
BASE_DIR = r"D:\Weiterbildung2026\NeueFischeAIEngCurso\GivenMaterials\W8\ds-ml-project-template\data\Obj2\LR-baseline"
INPUT_TRAIN = os.path.join(BASE_DIR, "kickstarter_train_v5.csv")
MODEL_OUTPUT = os.path.join(BASE_DIR, "kickstarter_baseline_v5_pipeline.pkl")
REPORT_OUTPUT = os.path.join(BASE_DIR, "baseline-v5-report.md")

def train_baseline_fixed():
    # 1. Carga de datos
    df_train = pd.read_csv(INPUT_TRAIN)
    X_train = df_train.drop(columns=['success'])
    y_train = df_train['success']

    # 2. Configuración del Preprocesamiento (Criterio v5)
    # IMPORTANTE: Cambiamos 'main_category' por 'category'
    log_scaler = Pipeline(steps=[
        ('log', FunctionTransformer(np.log1p)),
        ('scaler', StandardScaler())
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num_log', log_scaler, ['usd_goal']),
            ('num_std', StandardScaler(), ['Duration']),
            ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), 
             ['category', 'country', 'launch_month', 'launch_year']) # <--- Cambio aquí
        ]
    )

    # 3. Pipeline y Modelo
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(class_weight='balanced', random_state=42, max_iter=1000))
    ])

    # 4. Entrenamiento
    print("Entrenando nuevo baseline v5 con columnas corregidas...")
    pipeline.fit(X_train, y_train)

    # 5. Evaluación y Reporte
    y_pred_train = pipeline.predict(X_train)
    f1_train = f1_score(y_train, y_pred_train)
    class_report = classification_report(y_train, y_pred_train)

    # 6. Almacenamiento
    joblib.dump(pipeline, MODEL_OUTPUT)

    with open(REPORT_OUTPUT, "w", encoding="utf-8") as f:
        f.write("# Baseline Model Report: Logistic Regression (v5)\n\n")
        f.write(f"**Training F1-Score:** {f1_train:.4f}\n\n")
        f.write("## Detailed Classification Report\n")
        f.write(f"```text\n{class_report}\n```\n")

    print(f"Proceso completado. Reporte en: {REPORT_OUTPUT}")

if __name__ == "__main__":
    train_baseline_fixed()
