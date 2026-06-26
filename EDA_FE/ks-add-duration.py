"""
Dataset Consolidation Script (v5): 
Este script extrae la métrica de duración del dataset v3 y la integra 
en el dataset procesado v4 para crear una versión enriquecida (v5).
"""

import pandas as pd
import os

# --- DEFINICIÓN DE RUTAS ---
DATA_DIR = r"D:\Weiterbildung2026\NeueFischeAIEngCurso\GivenMaterials\W8\ds-ml-project-template\data"
PATH_V3 = os.path.join(DATA_DIR, "kickstarter_binary_v3.csv")
PATH_V4 = os.path.join(DATA_DIR, "kickstarter_binary_v4_processed.csv")
PATH_V5 = os.path.join(DATA_DIR, "kickstarter_binary_v5_processed.csv")

def generate_kickstarter_v5():
    # 1. Cargar los datasets
    print("Cargando datasets v3 y v4...")
    df_v3 = pd.read_csv(PATH_V3)
    df_v4 = pd.read_csv(PATH_V4)

    # 2. Calcular la duración en el dataset v3
    # Convertimos a datetime para asegurar la operación matemática
    launched = pd.to_datetime(df_v3['launched'])
    deadline = pd.to_datetime(df_v3['deadline'])
    
    # Creamos la serie temporal 'Duration' (en días)
    duration_series = (deadline - launched).dt.days
    duration_series.name = "Duration"

    # 3. Verificación de integridad
    if len(duration_series) == len(df_v4):
        print(f"Verificación exitosa: Ambos datasets tienen {len(df_v4)} registros.")
        
        # 4. Crear el dataset v5 añadiendo Duration al v4
        # Usamos concat para asegurar que se mantenga la alineación de índices
        df_v5 = pd.concat([df_v4, duration_series], axis=1)
        
        # 5. Limpieza de registros con Duración 0
        # Según las reglas de Kickstarter, el mínimo es 1 día
        initial_count = len(df_v5)
        df_v5 = df_v5[df_v5['Duration'] > 0]
        dropped_count = initial_count - len(df_v5)
        
        print(f"Registros eliminados con duración 0: {dropped_count}")

        # 6. Almacenar el nuevo dataset
        df_v5.to_csv(PATH_V5, index=False)
        print(f"Éxito: Dataset v5 guardado en: {PATH_V5}")
        print(f"Dimensiones finales: {df_v5.shape}")
    else:
        print("Error: La cantidad de registros no coincide. No se puede realizar la unión.")

if __name__ == "__main__":
    generate_kickstarter_v5()
