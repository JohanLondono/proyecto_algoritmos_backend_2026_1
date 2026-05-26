"""
Script principal unificado para el proyecto de análisis de algoritmos.
Integra todas las funcionalidades:
1. Procesamiento de datos
2. Web scraping + procesamiento
3. Análisis de similitud textual
4. Análisis de frecuencia de palabras
"""

import os
import sys
import argparse
from typing import Callable

# Asegurar que los módulos del proyecto sean accesibles
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Verificación inicial de recursos NLTK (especialmente punkt_tab)
try:
    from src.nltk_resources import check_nltk_resources, ensure_punkt_tab
    
    # Intentar garantizar que punkt_tab esté disponible
    punkt_tab_available = ensure_punkt_tab()
    if not punkt_tab_available:
        print("\n⚠️ El recurso 'punkt_tab' no está disponible.")
        print("   Esto puede causar errores en algunas funcionalidades.")
        print("   Por favor, ejecute: python download_punkt_tab.py")
except ImportError:
    pass

# Importaciones para procesamiento de datos
from src.processing.data_reader import load_and_normalize_bib_files
from src.processing.data_cleaner import unify_and_deduplicate

# Importaciones para web scraping
from src.scraping.scrapers import scrape_acm, scrape_ieee

# Importaciones para análisis de similitud y frecuencia de palabras
# (Importaciones condicionales para evitar errores si faltan dependencias)
similarity_analyzer_available = False
word_frequency_analyzer_available = False
sorting_module_available = False
clustering_module_available = False

try:
    from src.similarity_analyzer import main as run_similarity_analysis
    similarity_analyzer_available = True
except ImportError:
    pass

try:
    from src.word_frequency_analyzer import main as run_word_frequency_analysis
    word_frequency_analyzer_available = True
except ImportError:
    pass

try:
    from src.sorting import run_sorting_activity
    sorting_module_available = True
except ImportError:
    pass

try:
    from src.clustering import run_clustering_activity
    clustering_module_available = True
except ImportError:
    pass

# --- Configuración de rutas ---
RAW_DATA_DIR = 'data/raw'
PROCESSED_DATA_DIR = 'data/processed'
UNIQUE_ENTRIES_FILE = f'{PROCESSED_DATA_DIR}/unique_entries.csv'
DUPLICATE_ENTRIES_FILE = f'{PROCESSED_DATA_DIR}/duplicate_entries.csv'
SEARCH_QUERY = "generative artificial intelligence"

def ensure_directories():
    """Asegura que existan los directorios necesarios."""
    for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR]:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"Directorio '{directory}' creado.")

def process_data():
    """
    Procesa los archivos bibliográficos existentes en data/raw.
    """
    print("\n=== PROCESAMIENTO DE DATOS BIBLIOGRÁFICOS ===")
    print("Esta opción procesa los archivos BibTeX existentes en data/raw.")
    
    # Verificar que existen archivos para procesar
    if not os.path.exists(RAW_DATA_DIR) or not os.listdir(RAW_DATA_DIR):
        print(f"\n⚠️ El directorio '{RAW_DATA_DIR}' no existe o está vacío.")
        print("Primero debes obtener archivos BibTeX mediante web scraping o colocándolos manualmente.")
        return
    
    # Cargar y normalizar los datos
    print("\n[Paso 1/2] Leyendo archivos de la carpeta 'data/raw'...")
    raw_dataframe = load_and_normalize_bib_files(RAW_DATA_DIR)

    # Unificar, deduplicar y guardar los resultados
    if not raw_dataframe.empty:
        print("\n[Paso 2/2] Unificando datos y eliminando duplicados...")
        unify_and_deduplicate(
            df=raw_dataframe,
            unique_output_path=UNIQUE_ENTRIES_FILE,
            duplicates_output_path=DUPLICATE_ENTRIES_FILE,
            deduplication_column='title'
        )
        print(f"\n✅ Procesamiento completado. Archivos guardados en {PROCESSED_DATA_DIR}")
    else:
        print("\n❌ No se pudieron cargar datos válidos de los archivos.")

def scrape_and_process():
    """
    Realiza web scraping y procesa los datos obtenidos.
    """
    print("\n=== WEB SCRAPING Y PROCESAMIENTO DE DATOS ===")
    
    # Limpiar directorio de datos crudos si existe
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

    # 1. Realizar el web scraping
    print("\n[Paso 1/3] Descargando archivos de bases de datos...")
    
    # Preguntar al usuario qué bases de datos desea consultar
    print("\nSeleccione las bases de datos a consultar:")
    print("1. ACM Digital Library")
    print("2. IEEE Xplore")
    print("3. Ambas")
    
    while True:
        try:
            choice = int(input("\nSelección (1-3): "))
            if 1 <= choice <= 3:
                break
            else:
                print("Por favor, ingrese un número entre 1 y 3.")
        except ValueError:
            print("Por favor, ingrese un número válido.")

    # Ejecutar las funciones de scraping según la selección
    if choice in [1, 3]:
        scrape_acm(SEARCH_QUERY, RAW_DATA_DIR)
    
    if choice in [2, 3]:
        scrape_ieee(SEARCH_QUERY, RAW_DATA_DIR)
    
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
        print(f"\n✅ Procesamiento completado. Archivos guardados en {PROCESSED_DATA_DIR}")
    else:
        print("\n❌ Pipeline detenido porque no se descargaron o no se pudieron leer datos.")

def check_csv_exists():
    """Verifica si existe el archivo CSV procesado."""
    if not os.path.exists(UNIQUE_ENTRIES_FILE):
        print(f"\n⚠️ El archivo {UNIQUE_ENTRIES_FILE} no existe.")
        print("Primero debes procesar los datos bibliográficos.")
        return False
    return True

def run_similarity():
    """
    Ejecuta el análisis de similitud textual.
    """
    print("\n=== ANÁLISIS DE SIMILITUD TEXTUAL ===")
    
    if not similarity_analyzer_available:
        print("\n❌ El módulo de análisis de similitud no está disponible.")
        print("Asegúrate de instalar todas las dependencias necesarias.")
        return
        
    if not check_csv_exists():
        return
        
    # Ejecutar el análisis de similitud
    try:
        run_similarity_analysis()
    except Exception as e:
        print(f"\n❌ Error al ejecutar el análisis de similitud: {e}")

def run_word_frequency():
    """
    Ejecuta el análisis de frecuencia de palabras.
    """
    print("\n=== ANÁLISIS DE FRECUENCIA DE PALABRAS ===")
    
    if not word_frequency_analyzer_available:
        print("\n❌ El módulo de análisis de frecuencia de palabras no está disponible.")
        print("Asegúrate de instalar todas las dependencias necesarias.")
        return
        
    if not check_csv_exists():
        return
        
    # Ejecutar el análisis de frecuencia de palabras
    try:
        run_word_frequency_analysis()
    except Exception as e:
        print(f"\n❌ Error al ejecutar el análisis de frecuencia de palabras: {e}")


def run_clustering():
    """
    Ejecuta el análisis de clustering jerárquico.
    """
    print("\n=== ANÁLISIS DE CLUSTERING JERÁRQUICO ===")
    
    if not clustering_module_available:
        print("\n❌ El módulo de clustering jerárquico no está disponible.")
        print("Asegúrate de instalar todas las dependencias necesarias.")
        print("Puedes instalar las dependencias con: pip install scipy scikit-learn matplotlib nltk")
        return
        
    if not check_csv_exists():
        return
        
    # Ejecutar el análisis de clustering jerárquico
    try:
        run_clustering_activity()
    except Exception as e:
        print(f"\n❌ Error al ejecutar el análisis de clustering jerárquico: {e}")
        import traceback
        traceback.print_exc()


def run_visual_production():
    """
    Ejecuta el analisis visual de produccion cientifica.
    """
    print("\n=== ANALISIS VISUAL DE PRODUCCION CIENTIFICA ===")

    if not check_csv_exists():
        return

    try:
        from src.analysis.production_visualizer import run_visual_production_analysis
        results = run_visual_production_analysis(UNIQUE_ENTRIES_FILE, 'visual_results')
        print("\n✅ Analisis visual completado.")
        print(f"Mapa de calor: {results.get('heatmap')}")
        print(f"Nube de palabras: {results.get('word_cloud')}")
        print(f"Linea temporal: {results.get('timeline')}")
        print(f"PDF: {results.get('pdf')}")
    except Exception as e:
        print(f"\n❌ Error al ejecutar el analisis visual: {e}")
        import traceback
        traceback.print_exc()

def show_menu():
    """
    Muestra el menú principal y maneja la selección del usuario.
    """
    while True:
        print("\n" + "="*60)
        print("  SISTEMA DE ANÁLISIS DE ARTÍCULOS CIENTÍFICOS")
        print("="*60)
        print("\nSeleccione una opción:")
        print("1. Procesar archivos bibliográficos existentes")
        print("2. Realizar web scraping y procesamiento")
        print("3. Análisis de similitud textual")
        print("4. Análisis de frecuencia de palabras")
        print("5. Actividad de ordenamiento")
        print("6. Clustering jerárquico de abstracts")
        print("7. Analisis visual de produccion cientifica")
        print("0. Salir")
        
        try:
            choice = int(input("\nSelección: "))
            
            if choice == 0:
                print("\n¡Hasta pronto!")
                break
            elif choice == 1:
                process_data()
            elif choice == 2:
                scrape_and_process()
            elif choice == 3:
                run_similarity()
            elif choice == 4:
                run_word_frequency()
            elif choice == 5:
                run_sorting_activity()
            elif choice == 6:
                run_clustering()
            elif choice == 7:
                run_visual_production()
            else:
                print("\n❌ Opción no válida. Por favor, seleccione una opción del menú.")
                
        except ValueError:
            print("\n❌ Por favor, ingrese un número válido.")
            
        except KeyboardInterrupt:
            print("\n\n¡Operación cancelada por el usuario!")
            break
            
        input("\nPresione Enter para volver al menú principal...")

def main():
    """
    Función principal que maneja los argumentos de línea de comandos
    o muestra el menú interactivo.
    """
    # Asegurar que los directorios existan
    ensure_directories()
    
    parser = argparse.ArgumentParser(description='Sistema de Análisis de Artículos Científicos')
    
    parser.add_argument('--mode', type=str, 
                      choices=['process', 'scrape', 'similarity', 'frequency', 'sorting', 'clustering', 'visual'],
                      help='Modo de ejecución: procesar datos, hacer scraping, analizar similitud, frecuencia, ejecutar ordenamiento o clustering jerárquico')
                      
    parser.add_argument('--query', type=str, 
                      help='Consulta de búsqueda para el web scraping (solo con --mode=scrape)')
    
    args = parser.parse_args()
    
    # Si se especifica un modo, ejecutar directamente esa funcionalidad
    if args.mode:
        # Si se proporciona una consulta para el scraping, actualizar la global
        if args.mode == 'scrape' and args.query:
            global SEARCH_QUERY
            SEARCH_QUERY = args.query
            print(f"Consulta de búsqueda establecida: '{SEARCH_QUERY}'")
        
        # Ejecutar el modo seleccionado
        if args.mode == 'process':
            process_data()
        elif args.mode == 'scrape':
            scrape_and_process()
        elif args.mode == 'similarity':
            run_similarity()
        elif args.mode == 'frequency':
            run_word_frequency()
        elif args.mode == 'sorting':
            run_sorting_activity()
        elif args.mode == 'clustering':
            run_clustering()
        elif args.mode == 'visual':
            run_visual_production()
    else:
        # Si no hay argumentos, mostrar el menú interactivo
        show_menu()

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nOperación cancelada por el usuario.")
    except Exception as e:
        print(f"\nError inesperado: {e}")
