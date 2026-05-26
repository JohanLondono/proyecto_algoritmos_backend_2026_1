from processing.data_reader import load_and_normalize_bib_files
from processing.data_cleaner import unify_and_deduplicate

# --- Configuración de Rutas ---
# Define las rutas relativas para que el script se pueda ejecutar desde la raíz del proyecto
RAW_DATA_DIR = 'data/raw'
PROCESSED_DATA_DIR = 'data/processed'

UNIQUE_ENTRIES_FILE = f'{PROCESSED_DATA_DIR}/unique_entries.csv'
DUPLICATE_ENTRIES_FILE = f'{PROCESSED_DATA_DIR}/duplicate_entries.csv'


def main():
    """
    Punto de entrada principal para el pipeline de procesamiento de datos.
    """
    print("--- Iniciando el pipeline de procesamiento de datos bibliográficos ---")

    # 1. Cargar y normalizar los datos de los archivos .bib
    print("\n[Paso 1/2] Leyendo archivos de la carpeta 'data/raw'...")
    raw_dataframe = load_and_normalize_bib_files(RAW_DATA_DIR)

    # 2. Unificar, deduplicar y guardar los resultados
    if not raw_dataframe.empty:
        print("\n[Paso 2/2] Unificando datos y eliminando duplicados...")
        unify_and_deduplicate(
            df=raw_dataframe,
            unique_output_path=UNIQUE_ENTRIES_FILE,
            duplicates_output_path=DUPLICATE_ENTRIES_FILE,
            deduplication_column='title'  # Usamos el título para encontrar duplicados
        )
    else:
        print("\nPipeline detenido porque no se cargaron datos.")
    
    print("\n--- Pipeline de procesamiento finalizado ---")


if __name__ == "__main__":
    main()