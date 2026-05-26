import pandas as pd
import os
import bibtexparser
from bibtexparser.bwriter import BibTexWriter
from bibtexparser.bibdatabase import BibDatabase
import numpy as np

def unify_and_deduplicate(
    df: pd.DataFrame, 
    unique_output_path: str, 
    duplicates_output_path: str,
    deduplication_column: str = 'title'
):
    """
    Unifica los datos, elimina duplicados basados en una columna, y guarda
    los registros únicos y los duplicados en archivos BibTeX separados.

    Args:
        df (pd.DataFrame): El DataFrame con los datos cargados.
        unique_output_path (str): Ruta para guardar el archivo .bib con registros únicos.
        duplicates_output_path (str): Ruta para guardar el archivo .bib con registros duplicados.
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

    # Función auxiliar para convertir DataFrame a archivo BibTeX
    def write_bibtex_file(dataframe: pd.DataFrame, output_path: str):
        if dataframe.empty:
            # Si no hay datos, crea un archivo vacío
            with open(output_path, 'w') as f:
                pass
            return

        # Reemplazar valores NaN de numpy por None, que bibtexparser maneja mejor
        df_cleaned = dataframe.replace({np.nan: None})
        
        # Renombrar las columnas 'entrytype' e 'id' a mayúsculas para que bibtexparser las reconozca.
        rename_map = {}
        if 'entrytype' in df_cleaned.columns:
            rename_map['entrytype'] = 'ENTRYTYPE'
        if 'id' in df_cleaned.columns:
            rename_map['id'] = 'ID'
        
        if rename_map:
            df_cleaned = df_cleaned.rename(columns=rename_map)
        
        # Procesamiento de entradas para asegurar compatibilidad con bibtexparser
        entries = []
        for _, row in df_cleaned.iterrows():
            entry = {}
            for col, value in row.items():
                # Tratamiento especial para columnas ENTRYTYPE e ID
                if col in ['ENTRYTYPE', 'ID']:
                    entry[col] = value
                # Para el resto de campos, convertir a string si no es None
                elif value is not None:
                    try:
                        entry[col] = str(value)
                    except Exception:
                        # En caso de error de conversión, usar una cadena segura
                        entry[col] = "Valor no convertible"
            entries.append(entry)
        
        # Crear un objeto BibDatabase y asignarle las entradas
        bib_database = BibDatabase()
        bib_database.entries = entries
        
        # Escribir en el archivo de salida
        writer = BibTexWriter()
        with open(output_path, 'w', encoding='utf-8') as bibfile:
            bibfile.write(writer.write(bib_database))

    # Guardar los DataFrames en archivos .bib
    try:
        write_bibtex_file(df_unique, unique_output_path)
        print(f"Archivo de registros únicos guardado en: {unique_output_path}")
        
        write_bibtex_file(df_duplicates, duplicates_output_path)
        print(f"Archivo de registros duplicados guardado en: {duplicates_output_path}")
    except Exception as e:
        print(f"Error al guardar los archivos BibTeX: {e}")
        # Imprimir más detalles sobre el error para facilitar la depuración
        import traceback
        traceback.print_exc()