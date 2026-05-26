# src/processing/data_cleaner.py

import pandas as pd
import os

def unify_and_deduplicate(
    df: pd.DataFrame, 
    unique_output_path: str, 
    duplicates_output_path: str,
    deduplication_column: str = 'title'
):
    """
    Unifica los datos, elimina duplicados basados en una columna, y guarda
    los registros únicos y los duplicados en archivos separados.

    Args:
        df (pd.DataFrame): El DataFrame con los datos cargados.
        unique_output_path (str): Ruta para guardar el archivo CSV con registros únicos.
        duplicates_output_path (str): Ruta para guardar el archivo CSV con registros duplicados.
        deduplication_column (str): Nombre de la columna para identificar duplicados (por defecto 'title').
    """
    if df.empty:
        print("El DataFrame está vacío. No hay datos para procesar.")
        return

    # Asegurarse de que la columna de deduplicación exista
    if deduplication_column not in df.columns:
        print(f"Error: La columna '{deduplication_column}' no se encuentra en los datos. No se puede deduplicar.")
        return

    # Normalizar la columna de título para una mejor detección de duplicados
    # (convierte a minúsculas y elimina espacios extra)
    df[deduplication_column] = df[deduplication_column].str.lower().str.strip()

    # Identificar duplicados
    # keep='first' marca todas las ocurrencias excepto la primera como duplicadas
    is_duplicate = df.duplicated(subset=[deduplication_column], keep='first')
    
    # Separar el DataFrame en únicos y duplicados
    df_duplicates = df[is_duplicate]
    df_unique = df[~is_duplicate]

    print("Proceso de deduplicación completado:")
    print(f" - Registros únicos encontrados: {len(df_unique)}")
    print(f" - Registros duplicados eliminados: {len(df_duplicates)}")

    # --- Guardar archivos de salida ---
    
    # Crear directorios si no existen
    os.makedirs(os.path.dirname(unique_output_path), exist_ok=True)
    os.makedirs(os.path.dirname(duplicates_output_path), exist_ok=True)

    # Guardar los DataFrames en archivos CSV
    try:
        df_unique.to_csv(unique_output_path, index=False, encoding='utf-8')
        print(f"Archivo de registros únicos guardado en: {unique_output_path}")
        
        df_duplicates.to_csv(duplicates_output_path, index=False, encoding='utf-8')
        print(f"Archivo de registros duplicados guardado en: {duplicates_output_path}")
    except Exception as e:
        print(f"Error al guardar los archivos: {e}")
