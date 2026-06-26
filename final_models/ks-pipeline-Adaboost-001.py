"""
AdaBoost Optimization Script (v5):
Este script implementa la optimización de AdaBoost para el dataset v5,
almacenando el modelo y el reporte en la carpeta específica de AdaBoost.
"""

import pandas as pd
import numpy as np
import os
import joblib
from sklearn.ensemble import AdaBoostClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, f1_score, make_scorer

# --- DEFINICIÓN DE RUTAS ---
# Ubicación del dataset de entrenamiento (v5)
INPUT_TRAIN = r"D:\Weiterbildung2026\NeueFischeAIEngCurso\GivenMaterials\W8\ds-ml-project-template\data\Obj2\LR-baseline\kickstarter_train_v5.csv"

# NUEVA Ubicación para los outputs de AdaBoost
OUTPUT_DIR = r"D:\Weiterbildung2026\NeueFischeAIEngCurso\GivenMaterials\W8\ds-ml-project-template\data\Obj2\AdaBoost"
MODEL_OUTPUT = os.path.join(OUTPUT_DIR, "kickstarter_adaboost_v5_optimized.pkl")
REPORT_OUTPUT = os.path.join(OUTPUT_DIR, "adaboost-v5-optimized-report.md")

# Asegurar la existencia del directorio de salida
os.makedirs(OUTPUT_DIR, exist_ok=True)

def train_adaboost_v5():
    # 1. Carga de datos
    print(f"Cargando dataset de entrenamiento: {INPUT_TRAIN}")
    df_train = pd.read_csv(INPUT_TRAIN)
    X_train = df_train.drop(columns=['success'])
    y_train = df_train['success']

    # 2. Preprocesamiento (Consistente con los hallazgos de Kickstarter)
    # Log transformation para usd_goal y Standard Scaling para Duration
    log_scaler = Pipeline(steps=[
        ('log', FunctionTransformer(np.log1p)),
        ('scaler', StandardScaler())
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num_log', log_scaler, ['usd_goal']),
            ('num_std', StandardScaler(), ['Duration']),
            ('cat', OneHotEncoder(handle_unknown='ignore'), 
             ['category', 'country', 'launch_month', 'launch_year'])
        ]
    )

    # 3. Pipeline de AdaBoost
    # El preprocesador se integra para evitar data leakage
    ada_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', AdaBoostClassifier(random_state=42))
    ])

    # 4. Hiperparámetros para Grid Search CORREGIDO
    # Se asignó una lista con cantidad de estimadores válidos para la optimización
    param_grid = {
        'classifier__n_estimators': [50, 100, 200],
        'classifier__learning_rate': [0.01, 0.1, 1.0]
    }

    # 5. Ejecución del Grid Search
    # Usamos F1-score debido a la dinámica All-or-Nothing de Kickstarter
    grid_search = GridSearchCV(
        estimator=ada_pipeline,
        param_grid=param_grid,
        scoring=make_scorer(f1_score),
        cv=5,
        verbose=1,
        n_jobs=-1
    )

    print("Iniciando optimización de AdaBoost...")
    grid_search.fit(X_train, y_train)

    # 6. Almacenamiento del Artefacto
    best_model = grid_search.best_estimator_
    joblib.dump(best_model, MODEL_OUTPUT)

    # 7. Generación del Reporte Técnico (Markdown)
    y_pred_train = best_model.predict(X_train)
    train_report = classification_report(y_train, y_pred_train)
    
    with open(REPORT_OUTPUT, "w", encoding="utf-8") as f:
        f.write("# Technical Report: Optimized AdaBoost Model (v5)\n\n")
        f.write("## Executive Summary\n")
        f.write(f"Best CV F1-Score: {grid_search.best_score_:.4f}\n")
        f.write(f"Selected Hyperparameters: `{grid_search.best_params_}`\n\n")
        f.write("## Training Performance\n")
        f.write(f"```text\n{train_report}\n```\n\n")
        f.write("## Methodology Details\n")
        f.write("* **Preprocessors:** Logarithmic transformation for skewed goals and scaling for campaign duration.\n")
        f.write("* **Ensemble Strategy:** AdaBoost focuses on correcting classification errors from previous weak learners.")

    print(f"\nProceso finalizado con éxito.")
    print(f"Modelo guardado en: {MODEL_OUTPUT}")
    print(f"Reporte generado en: {REPORT_OUTPUT}")

if __name__ == "__main__":
    train_adaboost_v5()
    