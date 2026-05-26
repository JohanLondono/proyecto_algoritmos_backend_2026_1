"""
Utilidades para el módulo de ordenamiento y análisis de datos bibliográficos.
"""

import os
import time
import pandas as pd
import matplotlib.pyplot as plt
from typing import List, Dict, Callable, Tuple, Any
import csv
from datetime import datetime
from matplotlib.ticker import MaxNLocator

# Constantes
PROCESSED_DATA_DIR = 'data/processed'
UNIQUE_ENTRIES_FILE = f'{PROCESSED_DATA_DIR}/unique_entries.csv'
SORTED_DATA_DIR = 'data/sorted'
RESULTS_DIR = 'sorting_results'

def ensure_directories():
    """
    Asegura que existan los directorios necesarios.
    """
    for directory in [SORTED_DATA_DIR, RESULTS_DIR]:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"Directorio '{directory}' creado.")

def load_data():
    """
    Carga los datos bibliográficos del archivo CSV procesado.
    
    Returns:
        DataFrame con los datos bibliográficos
    """
    if not os.path.exists(UNIQUE_ENTRIES_FILE):
        raise FileNotFoundError(f"El archivo {UNIQUE_ENTRIES_FILE} no existe. "
                               "Por favor, procesa primero los datos bibliográficos.")
    
    return pd.read_csv(UNIQUE_ENTRIES_FILE)

def df_to_dict_list(df):
    """
    Convierte un DataFrame a una lista de diccionarios.
    
    Args:
        df: DataFrame a convertir
        
    Returns:
        Lista de diccionarios con los datos del DataFrame
    """
    return df.to_dict('records')

def save_sorted_data(data, algorithm_name, key_name):
    """
    Guarda los datos ordenados en un archivo CSV.
    
    Args:
        data: Lista de diccionarios con los datos ordenados
        algorithm_name: Nombre del algoritmo utilizado
        key_name: Nombre de la clave por la que se ordenó
    
    Returns:
        Ruta del archivo guardado
    """
    ensure_directories()
    
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    filename = f"{SORTED_DATA_DIR}/{algorithm_name}_{key_name}_{timestamp}.csv"
    
    # Convertir la lista de diccionarios a DataFrame y guardar como CSV
    pd.DataFrame(data).to_csv(filename, index=False)
    
    print(f"Datos ordenados guardados en '{filename}'")
    return filename

def measure_sorting_time(sort_function, data, key_fn, reverse=False):
    """
    Mide el tiempo que tarda un algoritmo de ordenamiento en ejecutarse.
    
    Args:
        sort_function: Función de ordenamiento a medir
        data: Datos a ordenar
        key_fn: Función para extraer la clave de ordenamiento
        reverse: Si es True, ordena en orden descendente
        
    Returns:
        Tupla con el tiempo de ejecución y los datos ordenados
    """
    start_time = time.time()
    sorted_data = sort_function(data, key_fn, reverse)
    end_time = time.time()
    
    return end_time - start_time, sorted_data

def generate_performance_report(algorithm_name, execution_time, data_size, complexity):
    """
    Genera un informe de rendimiento del algoritmo de ordenamiento.
    
    Args:
        algorithm_name: Nombre del algoritmo utilizado
        execution_time: Tiempo de ejecución en segundos
        data_size: Tamaño de los datos ordenados
        complexity: Complejidad algorítmica del algoritmo
    
    Returns:
        Texto con el informe de rendimiento
    """
    report = f"=== INFORME DE RENDIMIENTO: {algorithm_name.upper()} ===\n"
    report += f"Tiempo de ejecución: {execution_time:.6f} segundos\n"
    report += f"Tamaño de datos: {data_size} elementos\n"
    report += f"Complejidad algorítmica: {complexity}\n"
    
    return report

def save_performance_report(report, algorithm_name):
    """
    Guarda el informe de rendimiento en un archivo de texto.
    
    Args:
        report: Texto con el informe de rendimiento
        algorithm_name: Nombre del algoritmo utilizado
    
    Returns:
        Ruta del archivo guardado
    """
    ensure_directories()
    
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    filename = f"{RESULTS_DIR}/{algorithm_name}_performance_{timestamp}.txt"
    
    with open(filename, 'w') as f:
        f.write(report)
    
    print(f"Informe de rendimiento guardado en '{filename}'")
    return filename

def plot_year_distribution(data, key='year', title=None):
    """
    Genera un gráfico de distribución de los datos por año.
    
    Args:
        data: Lista de diccionarios con los datos
        key: Clave que contiene el año
        title: Título del gráfico
    
    Returns:
        Ruta del archivo de imagen guardado
    """
    ensure_directories()
    
    # Extraer los años válidos
    years = []
    for item in data:
        try:
            year = int(item.get(key, 0))
            if year > 1900:  # Filtrar años válidos
                years.append(year)
        except (ValueError, TypeError):
            continue
    
    # Si no hay años válidos
    if not years:
        print("No se encontraron años válidos para generar el gráfico.")
        return None
    
    # Contar ocurrencias de cada año
    year_counts = {}
    for year in years:
        year_counts[year] = year_counts.get(year, 0) + 1
    
    # Ordenar por año
    sorted_years = sorted(year_counts.keys())
    counts = [year_counts[year] for year in sorted_years]
    
    # Crear el gráfico
    plt.figure(figsize=(12, 6))
    plt.bar(sorted_years, counts, color='skyblue', edgecolor='navy')
    
    # Configurar el gráfico
    plt.xlabel('Año de publicación')
    plt.ylabel('Número de publicaciones')
    plt.title(title or 'Distribución de publicaciones por año')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Ajustar el eje X para mostrar años enteros
    plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
    
    # Guardar el gráfico
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    filename = f"{RESULTS_DIR}/year_distribution_{timestamp}.png"
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    
    print(f"Gráfico guardado en '{filename}'")
    return filename

def print_data_preview(data, num_items=5):
    """
    Imprime una vista previa de los datos.
    
    Args:
        data: Lista de diccionarios con los datos
        num_items: Número de elementos a mostrar
    """
    if not data:
        print("No hay datos para mostrar.")
        return
    
    print(f"\n=== VISTA PREVIA ({min(num_items, len(data))} de {len(data)} elementos) ===")
    
    # Intentar mostrar campos relevantes
    fields = ['year', 'title', 'author']
    
    for i, item in enumerate(data[:num_items]):
        print(f"\nElemento {i+1}:")
        for field in fields:
            if field in item:
                # Formatear el título para que se vea bien
                if field == 'title' and len(str(item[field])) > 70:
                    print(f"  {field}: {str(item[field])[:70]}...")
                else:
                    print(f"  {field}: {item[field]}")
        
        # Mostrar otros campos que podrían ser relevantes
        other_fields = [k for k in item.keys() if k not in fields and k in ['journal', 'booktitle', 'publisher']]
        for field in other_fields[:2]:  # Limitar a 2 campos adicionales
            if field in item:
                print(f"  {field}: {item[field]}")
    
    if len(data) > num_items:
        print(f"\n... y {len(data) - num_items} elementos más.")


def compare_sorting_algorithms(data, algorithms=None):
    """
    Compara los tiempos de ejecución de diferentes algoritmos de ordenamiento.
    
    Args:
        data: Lista de diccionarios con los datos a ordenar
        algorithms: Diccionario con los algoritmos a comparar
                   (si es None, se usan todos los algoritmos disponibles)
    
    Returns:
        Tupla con la ruta del gráfico guardado y un informe de texto
    """
    from src.sorting.algorithms import SORTING_ALGORITHMS
    import matplotlib.pyplot as plt
    import numpy as np
    from datetime import datetime
    
    # Usar todos los algoritmos disponibles si no se especifican
    if algorithms is None:
        algorithms = SORTING_ALGORITHMS
    
    # Función para extraer la clave de ordenamiento (año)
    def key_function(item):
        year = 0
        if 'year' in item and item['year'] not in (None, "", "NA"):
            try:
                year = int(item['year'])
            except (ValueError, TypeError):
                pass
        return year
    
    # Ejecutar y medir cada algoritmo
    results = {}
    print("\nComparando tiempos de ejecución de algoritmos de ordenamiento...")
    
    for name, info in algorithms.items():
        print(f"Ejecutando {name}...", end="", flush=True)
        start_time = time.time()
        info['function'](data, key_function)
        end_time = time.time()
        execution_time = end_time - start_time
        results[name] = execution_time
        print(f" {execution_time:.6f} segundos")
    
    # Ordenar los resultados por tiempo de ejecución (ascendente)
    sorted_results = dict(sorted(results.items(), key=lambda x: x[1]))
    
    # Crear el gráfico de barras
    plt.figure(figsize=(14, 8))
    
    # Obtener nombres y tiempos
    algorithm_names = list(sorted_results.keys())
    execution_times = list(sorted_results.values())
    
    # Crear barras
    bars = plt.bar(algorithm_names, execution_times, color='skyblue', edgecolor='navy')
    
    # Configurar el gráfico
    plt.title('Tiempos de ejecución de algoritmos de ordenamiento (orden ascendente)', fontsize=15)
    plt.xlabel('Algoritmos', fontsize=12)
    plt.ylabel('Tiempo de ejecución (segundos)', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Añadir etiquetas con los tiempos exactos
    for i, bar in enumerate(bars):
        time_value = execution_times[i]
        plt.text(
            bar.get_x() + bar.get_width()/2, 
            bar.get_height() + 0.0005,
            f'{time_value:.6f}s', 
            ha='center', va='bottom', 
            rotation=45
        )
    
    # Ajustar diseño y guardar el gráfico
    plt.tight_layout()
    
    # Guardar gráfico
    ensure_directories()
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    filename = f"{RESULTS_DIR}/algorithms_comparison_{timestamp}.png"
    plt.savefig(filename)
    plt.close()
    
    # Crear informe de texto
    report = "=== COMPARACIÓN DE TIEMPOS DE ALGORITMOS DE ORDENAMIENTO ===\n"
    report += f"Tamaño de datos: {len(data)} elementos\n\n"
    report += "Resultados (orden ascendente por tiempo de ejecución):\n"
    
    for i, (name, execution_time) in enumerate(sorted_results.items(), 1):
        complexity = algorithms[name]['complexity']
        report += f"{i}. {name.capitalize()} - {execution_time:.6f} segundos - {complexity}\n"
    
    # Guardar informe
    report_filename = f"{RESULTS_DIR}/algorithms_comparison_{timestamp}.txt"
    with open(report_filename, 'w') as f:
        f.write(report)
    
    print(f"\nGráfico guardado en '{filename}'")
    print(f"Informe guardado en '{report_filename}'")
    
    return filename, report_filename


def analyze_top_authors(data, num_authors=15):
    """
    Analiza los autores con más publicaciones.
    
    Args:
        data: Lista de diccionarios con los datos bibliográficos
        num_authors: Número de autores principales a mostrar
        
    Returns:
        Tupla con la ruta del gráfico guardado y un informe de texto
    """
    import matplotlib.pyplot as plt
    import re
    from collections import Counter
    from datetime import datetime
    
    print(f"\nAnalizando los {num_authors} autores con más publicaciones...")
    
    # Extraer todos los autores
    all_authors = []
    for item in data:
        if 'author' in item and item['author']:
            # La columna author puede contener múltiples autores separados por "and" o "y"
            authors_text = str(item['author'])
            
            # Intentar separar por patrones comunes
            if ' and ' in authors_text:
                authors = authors_text.split(' and ')
            elif ' y ' in authors_text:
                authors = authors_text.split(' y ')
            elif ',' in authors_text:
                # Separación más compleja (por comas)
                authors_temp = []
                parts = authors_text.split(',')
                i = 0
                while i < len(parts):
                    if i + 1 < len(parts) and re.search(r'[A-Za-z]\.', parts[i+1].strip()):
                        # Si la siguiente parte parece ser iniciales, combinar con la actual
                        authors_temp.append(f"{parts[i].strip()}, {parts[i+1].strip()}")
                        i += 2
                    else:
                        authors_temp.append(parts[i].strip())
                        i += 1
                authors = authors_temp
            else:
                # Si no hay separadores obvios, asumir un solo autor
                authors = [authors_text]
            
            # Limpiar cada autor y añadirlo a la lista
            for author in authors:
                author = author.strip()
                if author:  # Asegurarse de que no esté vacío
                    all_authors.append(author)
    
    # Contar la frecuencia de cada autor
    author_counts = Counter(all_authors)
    
    # Obtener los autores más frecuentes
    top_authors = author_counts.most_common(num_authors)
    
    if not top_authors:
        print("No se encontraron autores para analizar.")
        return None, None
    
    # Extraer nombres y conteos para el gráfico
    author_names = [author for author, _ in top_authors]
    counts = [count for _, count in top_authors]
    
    # Crear gráfico de barras
    plt.figure(figsize=(14, 8))
    
    # Ordenar los datos por número de publicaciones (ascendente)
    sorted_indices = sorted(range(len(counts)), key=lambda i: counts[i])
    sorted_names = [author_names[i] for i in sorted_indices]
    sorted_counts = [counts[i] for i in sorted_indices]
    
    # Crear barras
    bars = plt.barh(sorted_names, sorted_counts, color='lightgreen', edgecolor='darkgreen')
    
    # Configurar el gráfico
    plt.title(f'Top {num_authors} autores por número de publicaciones (orden ascendente)', fontsize=15)
    plt.xlabel('Número de publicaciones', fontsize=12)
    plt.ylabel('Autores', fontsize=12)
    plt.grid(axis='x', linestyle='--', alpha=0.7)
    
    # Añadir etiquetas con los conteos
    for bar in bars:
        plt.text(
            bar.get_width() + 0.1, 
            bar.get_y() + bar.get_height()/2, 
            str(int(bar.get_width())), 
            ha='left', va='center'
        )
    
    # Ajustar diseño y guardar el gráfico
    plt.tight_layout()
    
    # Guardar gráfico
    ensure_directories()
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    filename = f"{RESULTS_DIR}/top_authors_{timestamp}.png"
    plt.savefig(filename)
    plt.close()
    
    # Crear informe de texto
    report = f"=== TOP {num_authors} AUTORES POR NÚMERO DE PUBLICACIONES ===\n"
    report += f"Total de autores analizados: {len(author_counts)}\n\n"
    report += "Resultados (orden ascendente por número de publicaciones):\n"
    
    for i, (author, count) in enumerate(sorted(top_authors, key=lambda x: x[1]), 1):
        report += f"{i}. {author}: {count} publicaciones\n"
    
    # Guardar informe
    report_filename = f"{RESULTS_DIR}/top_authors_{timestamp}.txt"
    with open(report_filename, 'w') as f:
        f.write(report)
    
    print(f"\nGráfico guardado en '{filename}'")
    print(f"Informe guardado en '{report_filename}'")
    
    return filename, report_filename