# 1. Importa la nueva función al principio del archivo
from scraping.scrapers import scrape_acm, scrape_ieee
from processing.data_reader import load_and_normalize_bib_files
from processing.data_cleaner import unify_and_deduplicate
import os

# ... (el resto de la configuración de rutas y query no cambia) ...
RAW_DATA_DIR = 'data/raw'
PROCESSED_DATA_DIR = 'data/processed'
UNIQUE_ENTRIES_FILE = f'{PROCESSED_DATA_DIR}/unique_entries.csv'
DUPLICATE_ENTRIES_FILE = f'{PROCESSED_DATA_DIR}/duplicate_entries.csv'

# Actualizar la consulta de búsqueda si es necesario
SEARCH_QUERY = "generative artificial intelligence"


def main():
    """
    Punto de entrada principal para el pipeline de procesamiento de datos.
    """
    print("--- Iniciando el pipeline de análisis bibliométrico ---")

    if os.path.exists(RAW_DATA_DIR):
        print(f"Limpiando directorio de datos crudos: '{RAW_DATA_DIR}'...")
        for f in os.listdir(RAW_DATA_DIR):
            try:
                os.remove(os.path.join(RAW_DATA_DIR, f))
            except OSError as e:
                print(f"Error al eliminar el archivo {f}: {e}")
    else:
        os.makedirs(RAW_DATA_DIR)
        print(f"Directorio '{RAW_DATA_DIR}' creado.")

    # 1. Automatizar la descarga de datos
    print("\n[Paso 1/3] Descargando archivos de bases de datos...")
    
    # Llama a las funciones de scraping que necesites. Puedes comentar las que no quieras usar.
    #scrape_acm(SEARCH_QUERY, RAW_DATA_DIR)
    #scrape_ieee(SEARCH_QUERY, RAW_DATA_DIR)
    
    print("\n--- Proceso de descarga finalizado. ---")

    # 2. Cargar y normalizar los datos descargados
    print("\n[Paso 2/3] Leyendo archivos descargados...")
    raw_dataframe = load_and_normalize_bib_files(RAW_DATA_DIR)

    # 3. Unificar, deduplicar y guardar los resultados
    if not raw_dataframe.empty:
        print("\n[Paso 3/3] Unificando datos y eliminando duplicados...")
        unify_and_deduplicate(
            df=raw_dataframe,
            unique_output_path=UNIQUE_ENTRIES_FILE,
            duplicates_output_path=DUPLICATE_ENTRIES_FILE,
            deduplication_column='title'
        )
    else:
        print("\nPipeline detenido porque no se descargaron o no se pudieron leer datos.")
    
    print("\n--- Pipeline de procesamiento finalizado ---")


if __name__ == "__main__":
    main()