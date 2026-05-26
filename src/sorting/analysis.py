"""
Utilidades adicionales para el módulo de ordenamiento y análisis de datos bibliográficos.
Incluye funciones para comparar algoritmos y analizar autores.
"""

import os
import time
import pandas as pd
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple, Any
from datetime import datetime
import re
from collections import Counter
from matplotlib.ticker import MaxNLocator

# Importaciones de algoritmos y utilidades
from src.sorting.algorithms import (
    tim_sort,
    comb_sort,
    selection_sort,
    tree_sort,
    pigeonhole_sort,
    bucket_sort,
    quick_sort,
    heap_sort,
    bitonic_sort,
    gnome_sort,
    binary_insertion_sort,
    radix_sort
)

from src.sorting.utils import (
    load_data,
    df_to_dict_list,
    measure_sorting_time,
    save_performance_report,
    ensure_directories,
    RESULTS_DIR
)
from src.sorting.main import get_key_function

# Importar diccionario de algoritmos
from src.sorting.algorithms import SORTING_ALGORITHMS

def compare_sorting_algorithms(data: List[Dict], max_algorithms: int = None, use_all_data: bool = False) -> Tuple[str, str]:
    """
    Compara el tiempo de ejecución de todos los algoritmos de ordenamiento
    y genera un gráfico comparativo.
    
    Args:
        data: Lista de diccionarios con los datos a ordenar
        max_algorithms: Número máximo de algoritmos a comparar (opcional)
        use_all_data: Si es True, usa todos los registros sin importar la cantidad.
                      Si es False, limita a 1000 registros para mayor rapidez.
    
    Returns:
        Tuple con las rutas del gráfico y el informe generados
    """
    # Asegurar que los directorios existan
    ensure_directories()
    
    # Crear función de clave compuesta (año y título)
    key_fn = get_key_function(primary_key='year', secondary_key='title')
    
    # Determinar si usar todos los datos o una muestra limitada
    if use_all_data:
        # Usar todos los registros disponibles
        sample_data = data.copy()
        sample_size = len(data)
    else:
        # Limitar a 1000 registros para mayor rapidez
        sample_size = min(1000, len(data))
        sample_data = data[:sample_size] if len(data) > sample_size else data.copy()
    
    # Lista para almacenar resultados
    results = []
    
    # Limitar el número de algoritmos a comparar si se especifica
    algorithms = list(SORTING_ALGORITHMS.items())
    if max_algorithms:
        algorithms = algorithms[:max_algorithms]
    
    print(f"\nComparando {len(algorithms)} algoritmos con {sample_size} registros (muestra uniforme)...")
    
    # Medir tiempo para cada algoritmo
    for name, info in algorithms:
        print(f"Ejecutando {name.capitalize()}...")
        
        # Todos los algoritmos usan el mismo conjunto de datos
        dataset = sample_data
        data_size = len(dataset)
        
        # Medir tiempo de ejecución
        try:
            execution_time, _ = measure_sorting_time(
                info['function'], dataset, key_fn, reverse=False
            )
            
            # Ya no necesitamos ajustar el tiempo porque todos usan el mismo dataset
            scaling_factor = ""
            # Si el conjunto de datos es una muestra del total, indicarlo en el informe
            if len(data) > sample_size:
                scaling_factor = f" (muestra uniforme de {data_size} registros)"
            
            results.append({
                'algorithm': name.capitalize(),
                'complexity': info['complexity'],
                'time': execution_time,
                'data_size': data_size,
                'scaling_factor': scaling_factor
            })
            
            print(f"  ✅ {name.capitalize()}: {execution_time:.6f} segundos")
            
        except Exception as e:
            print(f"  ❌ {name.capitalize()} falló: {str(e)}")
            
    # Ordenar resultados por tiempo de ejecución (más rápido primero)
    results.sort(key=lambda x: x['time'])
    
    # Generar gráfico
    plt.figure(figsize=(12, 8))
    
    # Extraer datos para la gráfica
    algorithms = [r['algorithm'] for r in results]
    times = [r['time'] for r in results]
    complexities = [r['complexity'] for r in results]
    
    # Crear barras con colores según complejidad
    colors = []
    for complexity in complexities:
        if 'n log n' in complexity.lower() and 'n²' not in complexity:
            colors.append('green')  # Muy eficiente
        elif 'n²' in complexity.lower():
            colors.append('red')    # Menos eficiente
        elif 'n+' in complexity.lower():
            colors.append('blue')   # Lineal o casi lineal
        else:
            colors.append('orange') # Otro caso
    
    # Crear gráfico de barras
    bars = plt.bar(algorithms, times, color=colors)
    plt.xlabel('Algoritmo de ordenamiento')
    plt.ylabel('Tiempo de ejecución (segundos)')
    plt.title('Comparación de tiempos de ejecución entre algoritmos de ordenamiento')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    # Añadir etiquetas de tiempo y complejidad
    for i, bar in enumerate(bars):
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width()/2.,
            height + 0.02 * max(times),
            f"{times[i]:.6f}s\n{complexities[i]}",
            ha='center', va='bottom', rotation=0, fontsize=8
        )
    
    # Guardar gráfico
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    graph_file = f"{RESULTS_DIR}/sorting_comparison_{timestamp}.png"
    plt.savefig(graph_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    # Generar informe
    report = "COMPARACIÓN DE ALGORITMOS DE ORDENAMIENTO\n"
    report += "=" * 60 + "\n\n"
    report += f"Fecha y hora: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
    report += f"Cantidad de registros total: {len(data)}\n"
    report += f"Muestra utilizada: {sample_size} registros\n\n"
    report += "RESULTADOS:\n"
    report += "-" * 60 + "\n"
    report += f"{'Posición':<10} {'Algoritmo':<20} {'Complejidad':<15} {'Tiempo (s)':<15} {'Eficiencia':<15}\n"
    report += "-" * 60 + "\n"
    
    # Calcular tiempo del algoritmo más rápido para calcular eficiencia relativa
    fastest_time = min(r['time'] for r in results)
    
    # Evitar división por cero añadiendo un pequeño valor si fastest_time es cero
    if fastest_time <= 0.0000001:  # Si es cero o extremadamente pequeño
        fastest_time = 0.0000001   # Usar un valor muy pequeño pero no cero
    
    for i, r in enumerate(results, 1):
        # Calcular eficiencia relativa (cuántas veces más lento que el algoritmo más rápido)
        efficiency = f"{r['time'] / fastest_time:.2f}x"
        report += f"{i:<10} {r['algorithm']:<20} {r['complexity']:<15} {r['time']:<15.6f} {efficiency}\n"
    
    # Guardar informe
    report_file = f"{RESULTS_DIR}/sorting_comparison_{timestamp}.txt"
    with open(report_file, "w", encoding="utf-8") as f:
        f.write(report)
    
    return graph_file, report_file

def extract_authors(entry: Dict) -> List[str]:
    """
    Extrae y normaliza los nombres de los autores de una entrada bibliográfica.
    
    Args:
        entry: Diccionario con la entrada bibliográfica
        
    Returns:
        Lista de nombres de autores normalizados
    """
    authors = []
    
    # Obtener texto de autores
    author_text = entry.get('author', '')
    if not author_text or not isinstance(author_text, str):
        return []
    
    # Dividir por 'and' para separar autores
    author_list = author_text.split(' and ')
    
    for author in author_list:
        # Normalizar formato
        author = author.strip()
        if author:
            # Extraer apellido y primera inicial
            parts = author.split(', ')
            if len(parts) >= 2:
                last_name = parts[0].strip()
                first_name = parts[1].split()[0] if parts[1].split() else ""
                
                # Normalizar nombre
                normalized = f"{last_name}, {first_name[0]}." if first_name else last_name
                authors.append(normalized)
            else:
                # Si no tiene el formato apellido, nombre
                authors.append(author)
    
    return authors

def analyze_top_authors(data: List[Dict], num_authors: int = 15) -> Tuple[str, str]:
    """
    Analiza los autores con más publicaciones y genera un gráfico.
    
    Args:
        data: Lista de diccionarios con los datos a analizar
        num_authors: Número de autores a mostrar en el gráfico
        
    Returns:
        Tuple con las rutas del gráfico y el informe generados
    """
    # Asegurar que los directorios existan
    ensure_directories()
    
    print(f"\nAnalizando frecuencia de autores en {len(data)} publicaciones...")
    
    # Extraer todos los autores
    all_authors = []
    for entry in data:
        authors = extract_authors(entry)
        all_authors.extend(authors)
    
    # Contar frecuencia de cada autor
    author_counts = Counter(all_authors)
    
    # Obtener los N autores más frecuentes
    top_authors = author_counts.most_common(num_authors)
    
    if not top_authors:
        print("❌ No se encontraron autores para analizar.")
        return None, None
    
    # Separar datos para el gráfico
    authors = [author for author, _ in top_authors]
    counts = [count for _, count in top_authors]
    
    # Crear gráfico
    plt.figure(figsize=(12, 8))
    bars = plt.barh(authors[::-1], counts[::-1], color='skyblue')  # Invertir para mostrar de mayor a menor
    
    plt.xlabel('Número de publicaciones')
    plt.ylabel('Autor')
    plt.title(f'Top {num_authors} autores con más publicaciones')
    plt.tight_layout()
    
    # Añadir etiquetas de conteo
    for bar in bars:
        width = bar.get_width()
        plt.text(width + 0.5, bar.get_y() + bar.get_height()/2., 
                str(int(width)), ha='left', va='center')
    
    # Guardar gráfico
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    graph_file = f"{RESULTS_DIR}/top_authors_{timestamp}.png"
    plt.savefig(graph_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    # Generar informe
    report = "ANÁLISIS DE AUTORES MÁS FRECUENTES\n"
    report += "=" * 60 + "\n\n"
    report += f"Fecha y hora: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
    report += f"Total de publicaciones analizadas: {len(data)}\n"
    report += f"Total de autores únicos: {len(author_counts)}\n\n"
    report += "TOP AUTORES:\n"
    report += "-" * 60 + "\n"
    report += f"{'Posición':<10} {'Autor':<40} {'Publicaciones':<15} {'Porcentaje':<10}\n"
    report += "-" * 60 + "\n"
    
    total_publications = sum(author_counts.values())
    
    for i, (author, count) in enumerate(top_authors, 1):
        percentage = (count / len(data)) * 100
        report += f"{i:<10} {author:<40} {count:<15} {percentage:.2f}%\n"
    
    # Guardar informe
    report_file = f"{RESULTS_DIR}/top_authors_{timestamp}.txt"
    with open(report_file, "w", encoding="utf-8") as f:
        f.write(report)
    
    print(f"✅ Se identificaron {len(author_counts)} autores únicos.")
    print(f"✅ Top {num_authors} autores analizados.")
    
    return graph_file, report_file