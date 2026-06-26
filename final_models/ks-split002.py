"""
Data Splitting Script: Este script carga el dataset v5 enriquecido, 
separa el target de las características y realiza una división 
estratificada para el entrenamiento del modelo baseline (Logistic Regression).
"""

import pandas as pd
import os
from sklearn.model_selection import train_test_split

# --- DEFINICIÓN DE RUTAS ---
INPUT_FILE = r"D:\Weiterbildung2026\NeueFischeAIEngCurso\GivenMaterials\W8\ds-ml-project-template\data\kickstarter_binary_v5_processed.csv"
OUTPUT_DIR = r"D:\Weiterbildung2026\NeueFischeAIEngCurso\GivenMaterials\W8\ds-ml-project-template\data\Obj2\LR-baseline"

# Crear el directorio de salida si no existe (incluyendo la nueva carpeta Obj2)
os.makedirs(OUTPUT_DIR, exist_ok=True)

def split_kickstarter_data():
    # 1. Cargar el dataset v5 (Limpio y con ingeniería de features)
    print(f"Cargando dataset desde: {INPUT_FILE}")
    df = pd.read_csv(INPUT_FILE)

    # 2. Separación de características (X) y target (y)
    # El target 'success' es lo que queremos predecir
    X = df.drop(columns=['success'])
    y = df['success']

    # 3. Data Split Estratificado (80% Train / 20% Test)
    # Usamos stratify=y para mantener la proporción de éxitos/fracasos en ambos sets
    print("Realizando split estratificado (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=0.2, 
        random_state=42, 
        stratify=y
    )

    # 4. Consolidar sets de entrenamiento y prueba para su almacenamiento
    # Guardamos el target junto con las features para facilitar la carga en el baseline
    train_set = pd.concat([X_train, y_train], axis=1)
    test_set = pd.concat([X_test, y_test], axis=1)

    # 5. Almacenamiento de archivos resultantes
    train_path = os.path.join(OUTPUT_DIR, "kickstarter_train_v5.csv")
    test_path = os.path.join(OUTPUT_DIR, "kickstarter_test_v5.csv")

    train_set.to_csv(train_path, index=False)
    test_set.to_csv(test_path, index=False)

    print(f"\n¡Split completado con éxito!")
    print(f"Registros de entrenamiento: {len(train_set)}")
    print(f"Registros de prueba: {len(test_set)}")
    print(f"Archivos guardados en: {OUTPUT_DIR}")

if __name__ == "__main__":
    split_kickstarter_data()
