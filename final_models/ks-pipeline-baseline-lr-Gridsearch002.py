"""
Optimized Baseline Training: Este script utiliza GridSearchCV para encontrar 
los mejores hiperparámetros de la Regresión Logística sobre el dataset v5,
asegurando el mejor F1-score posible mediante validación cruzada.
"""

import pandas as pd
import numpy as np
import os
import joblib
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, f1_score, make_scorer

# --- DEFINICIÓN DE RUTAS ---
BASE_DIR = r"D:\Weiterbildung2026\NeueFischeAIEngCurso\GivenMaterials\W8\ds-ml-project-template\data\Obj2\LR-baseline"
INPUT_TRAIN = os.path.join(BASE_DIR, "kickstarter_train_v5.csv")
MODEL_OUTPUT = os.path.join(BASE_DIR, "kickstarter_baseline_v5_optimized.pkl")
REPORT_OUTPUT = os.path.join(BASE_DIR, "baseline-v5-optimized-report.md")

def train_optimized_baseline():
    # 1. Carga de datos
    df_train = pd.read_csv(INPUT_TRAIN)
    X_train = df_train.drop(columns=['success'])
    y_train = df_train['success']

    # 2. Configuración del Preprocesamiento (Criterio v5)
    # Log para usd_goal y Standard Scaling para Duration
    log_scaler = Pipeline(steps=[
        ('log', FunctionTransformer(np.log1p)),
        ('scaler', StandardScaler())
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num_log', log_scaler, ['usd_goal']),
            ('num_std', StandardScaler(), ['Duration']),
            ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), 
             ['category', 'country', 'launch_month', 'launch_year']) #
        ]
    )

    # 3. Pipeline Base
    # Usamos class_weight='balanced' para compensar el desbalance de Kickstarter
    full_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(random_state=42, max_iter=2000, class_weight='balanced'))
    ])

    # 4. Definición del Espacio de Búsqueda (Grid Search)
    # Buscamos optimizar la fuerza de la regularización (C)
    param_grid = {
        'classifier__C': [0.01, 0.1, 1, 10, 100],
        'classifier__solver': ['liblinear', 'lbfgs'] # Probamos diferentes optimizadores
    }

    # 5. Ejecución de GridSearchCV
    # Optimizamos para F1-score balanceado (beta=1)
    grid_search = GridSearchCV(
        estimator=full_pipeline,
        param_grid=param_grid,
        scoring=make_scorer(f1_score),
        cv=5,            # Validación cruzada de 5 pliegues
        verbose=1,
        n_jobs=-1        # Uso de todos los núcleos del procesador
    )

    print("Iniciando búsqueda de hiperparámetros para el Baseline v5...")
    grid_search.fit(X_train, y_train)

    # 6. Resultados y Persistencia
    best_model = grid_search.best_estimator_
    best_params = grid_search.best_params_
    best_score = grid_search.best_score_
    
    # Guardamos el artefacto completo (Pipeline + Modelo Optimizado)
    joblib.dump(best_model, MODEL_OUTPUT)

    # 7. Generación del Reporte Técnico
    y_pred_train = best_model.predict(X_train)
    train_report = classification_report(y_train, y_pred_train)

    with open(REPORT_OUTPUT, "w", encoding="utf-8") as f:
        f.write("# Optimized Baseline Report: Logistic Regression (v5)\n\n")
        f.write(f"## Best Model Summary\n")
        f.write(f"- **Best Cross-Validation F1-Score:** {best_score:.4f}\n")
        f.write(f"- **Optimized Parameters:** `{best_params}`\n\n")
        f.write("## Training Set Report (Best Estimator)\n")
        f.write(f"```text\n{train_report}\n```\n\n")
        f.write("## Technical Configuration\n")
        f.write("- **Preprocessing:** Log transformation (usd_goal), Scaling (Duration), OHE (drop='first').\n")
        f.write("- **Methodology:** Stratified 5-Fold Cross-Validation.\n")

    print(f"\n¡Optimización completada!")
    print(f"Mejor F1 (CV): {best_score:.4f}")
    print(f"Reporte generado en: {REPORT_OUTPUT}")

if __name__ == "__main__":
    train_optimized_baseline()
