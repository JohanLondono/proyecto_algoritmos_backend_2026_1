import os
import bibtexparser
import pandas as pd

def load_and_normalize_bib_files(directory_path: str) -> pd.DataFrame:
    """
    Carga todos los archivos .bib de un directorio, los normaliza y los
    convierte en un único DataFrame de pandas.

    Args:
        directory_path (str): La ruta al directorio que contiene los archivos .bib.

    Returns:
        pd.DataFrame: Un DataFrame con todas las entradas bibliográficas combinadas.
                      Retorna un DataFrame vacío si no se encuentran archivos o datos.
    """
    all_entries = []
    
    if not os.path.isdir(directory_path):
        print(f"Error: El directorio '{directory_path}' no existe.")
        return pd.DataFrame()

    # Recorrer todos los archivos en el directorio especificado
    for filename in os.listdir(directory_path):
        if filename.endswith(".bib"):
            file_path = os.path.join(directory_path, filename)
            try:
                with open(file_path, 'r', encoding='utf-8') as bibtex_file:
                    # Cargar el archivo bibtex
                    bib_database = bibtexparser.load(bibtex_file)
                    all_entries.extend(bib_database.entries)
            except Exception as e:
                print(f"No se pudo procesar el archivo {filename}: {e}")

    if not all_entries:
        print("No se encontraron entradas bibliográficas en los archivos .bib.")
        return pd.DataFrame()

    # Convertir la lista de diccionarios a un DataFrame
    df = pd.DataFrame(all_entries)
    
    # Normalizar los nombres de las columnas (ej. a minúsculas) para consistencia
    df.columns = [col.lower() for col in df.columns]

    print(f"Se cargaron un total de {len(df)} registros de {len(os.listdir(directory_path))} archivos.")
    
    return df


def load_processed_data(file_path: str = None) -> pd.DataFrame:
    """
    Carga los datos procesados desde un archivo CSV.
    
    Args:
        file_path (str, opcional): Ruta al archivo CSV procesado. Si no se proporciona,
                                   se usa el archivo por defecto en data/processed/unique_entries.csv.
                                   
    Returns:
        pd.DataFrame: Un DataFrame con los datos procesados.
                      Lanza FileNotFoundError si el archivo no existe.
    """
    if file_path is None:
        file_path = 'data/processed/unique_entries.csv'
    
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"El archivo de datos procesados '{file_path}' no existe.")
    
    # Cargar los datos desde el CSV
    df = pd.read_csv(file_path)
    print(f"Se cargaron {len(df)} registros del archivo {file_path}")
    
    return df