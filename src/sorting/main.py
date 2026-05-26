"""
Módulo principal para la actividad de ordenamiento.
Permite ordenar datos bibliográficos según diferentes algoritmos.
"""

import os
import sys
import pandas as pd
from typing import Dict, List, Any, Callable
from datetime import datetime

# Mensajes comunes
MSG_NO_DATA = "Primero debes procesar los datos bibliográficos."
MSG_OPCION = "\nOpción (número): "

# Importar algoritmos de ordenamiento y utilidades
from src.sorting.algorithms import SORTING_ALGORITHMS
from src.sorting.utils import (
    load_data, df_to_dict_list, save_sorted_data, measure_sorting_time,
    generate_performance_report, save_performance_report, print_data_preview,
    plot_year_distribution
)

def get_key_function(primary_key='year', secondary_key='title'):
    """
    Crea una función para extraer la clave compuesta de ordenamiento.
    Prioriza el primary_key y en caso de empate, utiliza el secondary_key.
    
    Args:
        primary_key: Nombre del campo principal para ordenar
        secondary_key: Nombre del campo secundario para ordenar en caso de empate
        
    Returns:
        Función que extrae la clave compuesta de un diccionario
    """
    def key_function(item):
        # Para ordenar por año (entero) y luego por título (texto)
        primary_val = 0  # Valor por defecto para manejar casos de valores ausentes
        
        # Procesar el valor primario (año)
        if primary_key in item and item[primary_key] not in (None, "", "NA"):
            try:
                # Intentar convertir a entero (para años)
                primary_val = int(item[primary_key])
            except (ValueError, TypeError):
                try:
                    # Si no se puede convertir a entero, intentar float
                    primary_val = float(item[primary_key])
                except (ValueError, TypeError):
                    # Si tampoco se puede convertir a float, usar un valor especial
                    # que vaya al final (o al principio) en la ordenación
                    primary_val = float('-inf')  # O cualquier otro valor por defecto
        
        # Para el caso de empate en el primary_key
        # Asegurar que secondary_val sea siempre un string
        secondary_val = ""
        if secondary_key in item and item[secondary_key] not in (None, "NA"):
            secondary_val = str(item.get(secondary_key, ""))
        
        return (primary_val, secondary_val)
    
    return key_function

def list_available_algorithms():
    """
    Muestra la lista de algoritmos disponibles con su complejidad y descripción.
    """
    print("\n=== ALGORITMOS DE ORDENAMIENTO DISPONIBLES ===")
    for i, (name, info) in enumerate(SORTING_ALGORITHMS.items(), 1):
        print(f"{i}. {name.capitalize()} - {info['complexity']}")
        print(f"   {info['description']}")

def select_algorithm():
    """
    Permite al usuario seleccionar un algoritmo de la lista.
    
    Returns:
        Nombre del algoritmo seleccionado
    """
    algorithms = list(SORTING_ALGORITHMS.keys())
    
    while True:
        print("\nSeleccione un algoritmo de ordenamiento:")
        for i, name in enumerate(algorithms, 1):
            print(f"{i}. {name.capitalize()} - {SORTING_ALGORITHMS[name]['complexity']}")
        
        try:
            choice = int(input(MSG_OPCION))
            if 1 <= choice <= len(algorithms):
                return algorithms[choice - 1]
            else:
                print(f"Por favor, ingrese un número entre 1 y {len(algorithms)}.")
        except ValueError:
            print("Por favor, ingrese un número válido.")

def select_sort_order():
    """
    Permite al usuario seleccionar el orden de ordenamiento.
    
    Returns:
        True si el orden es descendente, False si es ascendente
    """
    while True:
        print("\nSeleccione el orden de ordenamiento:")
        print("1. Ascendente (de menor a mayor)")
        print("2. Descendente (de mayor a menor)")
        
        try:
            choice = int(input(MSG_OPCION))
            if choice == 1:
                return False  # Ascendente
            elif choice == 2:
                return True   # Descendente
            else:
                print("Por favor, ingrese 1 para ascendente o 2 para descendente.")
        except ValueError:
            print("Por favor, ingrese un número válido.")

def ordenamiento_individual():
    """
    Permite al usuario seleccionar un algoritmo y ordenar los datos.
    """
    try:
        # Cargar los datos
        print("\n[Paso 1/4] Cargando datos bibliográficos...")
        df = load_data()
        data = df_to_dict_list(df)
        print(f"✅ Datos cargados correctamente: {len(data)} registros encontrados.")
        
        # Vista previa de los datos
        print_data_preview(data)
        
        # Listar y seleccionar algoritmo de ordenamiento
        print("\n[Paso 2/4] Seleccionando algoritmo de ordenamiento...")
        list_available_algorithms()
        selected_algorithm = select_algorithm()
        reverse_order = select_sort_order()
        
        algorithm_info = SORTING_ALGORITHMS[selected_algorithm]
        print(f"\n✅ Algoritmo seleccionado: {selected_algorithm.capitalize()} - {algorithm_info['complexity']}")
        print(f"   Orden: {'Descendente' if reverse_order else 'Ascendente'}")
        
        # Crear función de clave compuesta (año y título)
        print("\n[Paso 3/4] Ordenando datos por año de publicación y título...")
        key_fn = get_key_function(primary_key='year', secondary_key='title')
        
        # Medir tiempo y ordenar
        execution_time, sorted_data = measure_sorting_time(
            algorithm_info['function'], data, key_fn, reverse_order
        )
        
        print(f"\n✅ Ordenamiento completado en {execution_time:.6f} segundos.")
        
        # Mostrar datos ordenados
        print_data_preview(sorted_data)
        
        # Guardar resultados y generar informes
        print("\n[Paso 4/4] Guardando resultados y generando informes...")
        
        # Generar informe de rendimiento
        report = generate_performance_report(
            selected_algorithm, execution_time, len(sorted_data),
            algorithm_info['complexity']
        )
        report_file = save_performance_report(report, selected_algorithm)
        
        # Guardar datos ordenados
        order_type = "desc" if reverse_order else "asc"
        data_file = save_sorted_data(sorted_data, selected_algorithm, f"year_title_{order_type}")
        
        # Generar gráfico de distribución por año
        graph_title = f"Distribución de publicaciones por año - {selected_algorithm.capitalize()}"
        graph_file = plot_year_distribution(sorted_data, title=graph_title)
        
        print("\n✅ Proceso finalizado con éxito.")
        print(f"   Datos ordenados: '{data_file}'")
        print(f"   Informe de rendimiento: '{report_file}'")
        if graph_file:
            print(f"   Gráfico de distribución: '{graph_file}'")
        
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        print(MSG_NO_DATA)
    except Exception as e:
        print(f"\n❌ Error inesperado: {e}")


def seleccionar_tamaño_dataset():
    """
    Permite al usuario seleccionar si utilizar todos los datos disponibles
    o limitar a una muestra de 1000 registros para mayor rapidez.
    
    Returns:
        bool: True si se deben usar todos los datos, False para limitar la muestra
    """
    while True:
        print("\nSeleccione el tamaño del conjunto de datos a utilizar:")
        print("1. Muestra limitada (1000 registros) - Recomendado para pruebas rápidas")
        print("2. Conjunto completo de datos - Mayor precisión pero puede tardar más")
        
        try:
            choice = int(input("\nOpción (número): "))
            if choice == 1:
                return False  # Usar muestra limitada
            elif choice == 2:
                return True   # Usar todos los datos
            else:
                print("Por favor, ingrese 1 o 2.")
        except ValueError:
            print("Por favor, ingrese un número válido.")

def comparar_algoritmos():
    """
    Compara los tiempos de ejecución de todos los algoritmos de ordenamiento.
    """
    try:
        # Cargar los datos
        print("\n[Paso 1/3] Cargando datos bibliográficos...")
        df = load_data()
        data = df_to_dict_list(df)
        print(f"✅ Datos cargados correctamente: {len(data)} registros encontrados.")
        
        # Vista previa de los datos
        print_data_preview(data, num_items=3)  # Mostrar menos elementos para no saturar
        
        # Seleccionar tamaño del dataset
        print("\n[Paso 2/3] Seleccionando tamaño del conjunto de datos...")
        use_all_data = seleccionar_tamaño_dataset()
        dataset_desc = f"todos los registros ({len(data)})" if use_all_data else f"muestra limitada (máx. 1000 registros)"
        print(f"✅ Se utilizará {dataset_desc} para la comparación.")
        
        # Importar la función compare_sorting_algorithms
        from src.sorting.analysis import compare_sorting_algorithms
        
        # Comparar algoritmos
        print("\n[Paso 3/3] Comparando todos los algoritmos de ordenamiento...")
        graph_file, report_file = compare_sorting_algorithms(data, use_all_data=use_all_data)
        
        print("\n✅ Comparación finalizada con éxito.")
        print(f"   Gráfico de comparación: '{graph_file}'")
        print(f"   Informe de comparación: '{report_file}'")
        
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        print(MSG_NO_DATA)
    except Exception as e:
        print(f"\n❌ Error inesperado: {e}")


def analizar_autores():
    """
    Analiza y muestra los 15 autores con más publicaciones.
    """
    try:
        # Cargar los datos
        print("\n[Paso 1/2] Cargando datos bibliográficos...")
        df = load_data()
        data = df_to_dict_list(df)
        print(f"✅ Datos cargados correctamente: {len(data)} registros encontrados.")
        
        # Importar la función analyze_top_authors
        from src.sorting.analysis import analyze_top_authors
        
        # Analizar autores
        print("\n[Paso 2/2] Analizando frecuencia de autores...")
        graph_file, report_file = analyze_top_authors(data, num_authors=15)
        
        if graph_file and report_file:
            print("\n✅ Análisis finalizado con éxito.")
            print(f"   Gráfico de autores: '{graph_file}'")
            print(f"   Informe de autores: '{report_file}'")
        else:
            print("\n⚠️ No se pudo completar el análisis de autores.")
        
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        print(MSG_NO_DATA)
    except Exception as e:
        print(f"\n❌ Error inesperado: {e}")


def mostrar_menu_ordenamiento():
    """
    Muestra el menú de opciones para la actividad de ordenamiento.
    """
    while True:
        print("\n" + "="*60)
        print("  ACTIVIDAD DE ORDENAMIENTO DE DATOS BIBLIOGRÁFICOS")
        print("="*60)
        print("\nSeleccione una opción:")
        print("1. Ordenar datos con un algoritmo específico")
        print("2. Comparar tiempos de ejecución de todos los algoritmos")
        print("3. Mostrar top 15 autores por número de publicaciones")
        print("0. Volver al menú principal")
        
        try:
            choice = int(input(MSG_OPCION))
            
            if choice == 0:
                print("\nVolviendo al menú principal...")
                break
            elif choice == 1:
                ordenamiento_individual()
            elif choice == 2:
                comparar_algoritmos()
            elif choice == 3:
                analizar_autores()
            else:
                print("\n❌ Opción no válida. Por favor, seleccione una opción del menú.")
                
        except ValueError:
            print("\n❌ Por favor, ingrese un número válido.")
            
        except KeyboardInterrupt:
            print("\n\n¡Operación cancelada por el usuario!")
            break
            
        input("\nPresione Enter para continuar...")


def main():
    """
    Función principal para la actividad de ordenamiento.
    """
    print("\n=== ACTIVIDAD DE ORDENAMIENTO DE DATOS BIBLIOGRÁFICOS ===")
    print("Esta opción permite ordenar los datos bibliográficos procesados.")
    
    # Mostrar el menú de opciones
    mostrar_menu_ordenamiento()

if __name__ == "__main__":
    main()