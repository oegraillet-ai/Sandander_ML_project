"""
XGBoost Balanced Optimization (v5):
Este script ajusta el parámetro scale_pos_weight para compensar el desbalance
del dataset y maximizar el Recall de los proyectos exitosos.
"""

import pandas as pd
import numpy as np
import os
import joblib
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, f1_score, make_scorer

# --- RUTAS DE ACCESO ---
INPUT_TRAIN = r"D:\Weiterbildung2026\NeueFischeAIEngCurso\GivenMaterials\W8\ds-ml-project-template\data\Obj2\LR-baseline\kickstarter_train_v5.csv"
OUTPUT_DIR = r"D:\Weiterbildung2026\NeueFischeAIEngCurso\GivenMaterials\W8\ds-ml-project-template\data\Obj2\XGBoost"
MODEL_OUTPUT = os.path.join(OUTPUT_DIR, "kickstarter_xgboost_balanced_v5.pkl")
REPORT_OUTPUT = os.path.join(OUTPUT_DIR, "xgboost-balanced-v5-report.md")

os.makedirs(OUTPUT_DIR, exist_ok=True)

def train_balanced_xgboost():
    # 1. Carga de datos
    df_train = pd.read_csv(INPUT_TRAIN)
    X_train = df_train.drop(columns=['success'])
    y_train = df_train['success']

    # 2. Cálculo del scale_pos_weight
    # Basado en la distribución: 158,172 (Fracasos) / 107,165 (Éxitos)
    # Según fuentes, el ratio suele rondar 1.47 para este dataset
    num_neg = (y_train == 0).sum()
    num_pos = (y_train == 1).sum()
    ratio = num_neg / num_pos
    print(f"Calculando scale_pos_weight: {ratio:.4f}")

    # 3. Preprocesamiento (Criterio v5)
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

    # 4. Pipeline con scale_pos_weight incorporado
    xgb_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', XGBClassifier(
            scale_pos_weight=ratio, # <--- Ajuste agresivo para subir Recall
            random_state=42,
            eval_metric='logloss'
        ))
    ])

    # 5. Grid Search enfocado en la estructura de los árboles CORREGIDO
    # Se añadieron listas de valores válidas para n_estimators y max_depth
    param_grid = {
        'classifier__n_estimators': [100, 200],
        'classifier__max_depth': [3, 5, 7],
        'classifier__learning_rate': [0.1]
    }

    grid_search = GridSearchCV(
        estimator=xgb_pipeline,
        param_grid=param_grid,
        scoring=make_scorer(f1_score),
        cv=5,
        n_jobs=-1
    )

    print("Entrenando XGBoost con balanceo de clases...")
    grid_search.fit(X_train, y_train)

    # 6. Almacenamiento y Reporte
    best_model = grid_search.best_estimator_
    joblib.dump(best_model, MODEL_OUTPUT)
    
    y_pred_train = best_model.predict(X_train)
    train_report = classification_report(y_train, y_pred_train)

    with open(REPORT_OUTPUT, "w", encoding="utf-8") as f:
        f.write("# Technical Report: Balanced XGBoost Model (v5)\n\n")
        f.write(f"**Calculated scale_pos_weight:** {ratio:.4f}\n\n")
        f.write("## Performance Analysis\n")
        f.write("```text\n")
        f.write(train_report)
        f.write("\n```\n\n")
        f.write("## Tutor's Insight\n")
        f.write("By adjusting the positive class weight, we have forced the model to prioritize the identification of successful campaigns, aligning with Kickstarter's financial dynamics.")

    print(f"Modelo balanceado guardado. Reporte en: {REPORT_OUTPUT}")

if __name__ == "__main__":
    train_balanced_xgboost()
    