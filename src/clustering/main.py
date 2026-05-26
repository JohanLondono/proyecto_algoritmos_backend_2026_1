"""
Módulo principal para la actividad de clustering jerárquico.
Permite analizar la similitud entre abstracts de artículos científicos
mediante diferentes algoritmos de agrupamiento jerárquico.
"""

import os
import sys
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Callable, Tuple, Optional
from datetime import datetime

# Importamos el módulo de selección de artículos
from src.clustering.selection import select_articles_interactive

# Mensajes comunes
MSG_NO_DATA = "Primero debes procesar los datos bibliográficos."
MSG_OPCION = "\nOpción (número): "
MSG_NO_ABSTRACTS = "No se encontraron abstracts en los datos. Asegúrate de que los datos contienen el campo 'abstract'."
MSG_MISSING_DEPENDENCIES = """
⚠️ Algunas dependencias necesarias para el módulo de clustering no están instaladas.
Para instalar todas las dependencias, ejecute:

pip install -r requirements.txt

O instale manualmente las dependencias faltantes:
- scipy: pip install scipy
- scikit-learn: pip install scikit-learn
- matplotlib: pip install matplotlib
- nltk: pip install nltk
"""

# Importaciones con manejo de errores
preprocessing_available = True
similarity_available = True
algorithms_available = True
visualization_available = True
evaluation_available = True

try:
    from src.clustering.preprocessing import preprocess_abstracts
except ImportError as e:
    preprocessing_available = False
    print(f"Error al importar el módulo de preprocesamiento: {e}")

try:
    from src.clustering.similarity import calculate_similarity_matrix
except ImportError as e:
    similarity_available = False
    print(f"Error al importar el módulo de similitud: {e}")

try:
    from src.clustering.algorithms import CLUSTERING_ALGORITHMS
except ImportError as e:
    algorithms_available = False
    print(f"Error al importar el módulo de algoritmos: {e}")

try:
    from src.clustering.visualization import plot_dendrogram
except ImportError as e:
    visualization_available = False
    print(f"Error al importar el módulo de visualización: {e}")

try:
    from src.clustering.evaluation import evaluate_clustering
except ImportError as e:
    evaluation_available = False
    print(f"Error al importar el módulo de evaluación: {e}")

# Importar utilidades generales del proyecto
try:
    from src.processing.data_reader import load_processed_data
except ImportError as e:
    print(f"Error al importar load_processed_data: {e}")
    
# Verificar si las dependencias básicas están disponibles
def check_dependencies() -> bool:
    """
    Verifica si todas las dependencias necesarias están disponibles.
    
    Returns:
        bool: True si todas las dependencias están disponibles, False en caso contrario.
    """
    dependencies_available = (
        preprocessing_available and 
        similarity_available and 
        algorithms_available and 
        visualization_available and 
        evaluation_available
    )
    
    if not dependencies_available:
        print(MSG_MISSING_DEPENDENCIES)
    
    return dependencies_available

def ensure_directories():
    """
    Asegura que existan los directorios necesarios para guardar resultados.
    """
    directories = [
        'clustering_results',
        'clustering_results/dendrograms',
        'clustering_results/evaluations',
    ]
    
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"Directorio '{directory}' creado.")


def select_algorithm():
    """
    Permite al usuario seleccionar un algoritmo de clustering.
    
    Returns:
        Nombre del algoritmo seleccionado
    """
    algorithms = list(CLUSTERING_ALGORITHMS.keys())
    
    while True:
        print("\nSeleccione un algoritmo de clustering jerárquico:")
        for i, name in enumerate(algorithms, 1):
            print(f"{i}. {name.replace('_', ' ').title()} - {CLUSTERING_ALGORITHMS[name]['description']}")
        
        try:
            choice = int(input(MSG_OPCION))
            if 1 <= choice <= len(algorithms):
                return algorithms[choice - 1]
            else:
                print(f"Por favor, ingrese un número entre 1 y {len(algorithms)}.")
        except ValueError:
            print("Por favor, ingrese un número válido.")


def select_similarity_metric():
    """
    Permite al usuario seleccionar una métrica de similitud.
    
    Returns:
        Nombre de la métrica seleccionada
    """
    metrics = [
        "cosine", 
        "euclidean", 
        "manhattan", 
        "jaccard"
    ]
    
    while True:
        print("\nSeleccione una métrica de similitud:")
        print("1. Similitud del coseno (recomendada para textos)")
        print("2. Distancia euclidiana")
        print("3. Distancia de Manhattan")
        print("4. Similitud de Jaccard")
        
        try:
            choice = int(input(MSG_OPCION))
            if 1 <= choice <= len(metrics):
                return metrics[choice - 1]
            else:
                print(f"Por favor, ingrese un número entre 1 y {len(metrics)}.")
        except ValueError:
            print("Por favor, ingrese un número válido.")


def ejecutar_clustering_individual():
    """
    Permite al usuario seleccionar un algoritmo y realizar el clustering.
    """
    try:
        # Cargar los datos
        print("\n[Paso 1/6] Cargando datos bibliográficos...")
        df = load_processed_data()
        
        # Verificar que existan abstracts
        if 'abstract' not in df.columns or df['abstract'].isna().all():
            print(MSG_NO_ABSTRACTS)
            return
            
        # Filtrar entradas que tengan abstract
        df = df.dropna(subset=['abstract']).reset_index(drop=True)
        print(f"✅ Datos cargados correctamente: {len(df)} registros con abstract encontrados.")
        
        # Mostrar vista previa de los abstracts
        print("\nVista previa de abstracts:")
        for i in range(min(3, len(df))):
            abstract = df.iloc[i]['abstract']
            # Mostrar primeros 100 caracteres del abstract
            print(f"[{i+1}] {abstract[:100]}...")
        
        # Seleccionar artículos específicos para el análisis
        print("\n[Paso 2/6] Seleccionando artículos para clustering...")
        selected_indices = select_articles_interactive(df)
        selected_df = df.iloc[selected_indices].copy()
        
        # Seleccionar algoritmo de clustering
        print("\n[Paso 3/6] Seleccionando algoritmo de clustering...")
        selected_algorithm = select_algorithm()
        algorithm_info = CLUSTERING_ALGORITHMS[selected_algorithm]
        print(f"\n✅ Algoritmo seleccionado: {selected_algorithm.replace('_', ' ').title()}")
        print(f"   {algorithm_info['description']}")
        
        # Seleccionar métrica de similitud
        print("\n[Paso 4/6] Seleccionando métrica de similitud...")
        metric = select_similarity_metric()
        print(f"\n✅ Métrica seleccionada: {metric}")
        
        # Preprocesar abstracts
        print("\n[Paso 5/6] Preprocesando abstracts...")
        abstracts_to_process = selected_df['abstract'].tolist()
        preprocessed_abstracts, vectorized_abstracts = preprocess_abstracts(abstracts_to_process)
        print(f"✅ {len(preprocessed_abstracts)} abstracts preprocesados y vectorizados.")
        
        # Calcular matriz de similitud
        print("\nCalculando matriz de similitud...")
        similarity_matrix = calculate_similarity_matrix(vectorized_abstracts, metric=metric)
        print(f"✅ Matriz de similitud calculada con dimensiones {similarity_matrix.shape}")
        
        # Aplicar algoritmo de clustering
        print(f"\n[Paso 6/6] Aplicando algoritmo de clustering {selected_algorithm.replace('_', ' ').title()}...")
        clustering_fn = algorithm_info['function']
        
        # Generar timestamp para archivos de salida
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        
        # Ejecutar clustering y generar resultados
        result = clustering_fn(similarity_matrix)
        
        # Verificar si estamos trabajando con un subconjunto debido al tamaño de los datos
        labels = [f"Doc {i+1}" for i in range(len(similarity_matrix))]
        if isinstance(result, tuple) and len(result) == 2:
            Z, selected_indices = result
            # Ajustar las etiquetas para reflejar el subconjunto
            subset_labels = [labels[i] for i in selected_indices]
            labels = subset_labels
            print("   ⚠️ Se está utilizando un subconjunto aleatorio de datos debido al tamaño del dataset.")
        else:
            Z = result
        
        # Generar dendrograma con títulos más descriptivos
        print("\nGenerando dendrograma...")
        dendrogram_file = f"clustering_results/dendrograms/{selected_algorithm}_{metric}_{timestamp}.png"
        
        # Usar títulos de artículos como etiquetas si es posible
        if len(selected_df) <= 30:  # Solo si hay pocos artículos para mantener legibilidad
            try:
                # Intentar usar títulos acortados como etiquetas
                doc_labels = []
                for idx, row in selected_df.iterrows():
                    title = str(row.get('title', f"Doc {idx}"))
                    # Acortar título para visualización
                    if len(title) > 30:
                        title = title[:27] + "..."
                    doc_labels.append(title)
                labels = doc_labels
            except Exception as e:
                # Fallback a etiquetas genéricas
                labels = [f"Doc {i+1}" for i in range(len(labels))]
                
        plot_dendrogram(Z, labels, title=f"Dendrograma: {selected_algorithm.replace('_', ' ').title()} con {metric}", 
                        filename=dendrogram_file)
        
        # Evaluar clustering - si usamos un subconjunto, debemos ajustar la matriz de similitud
        print("\nEvaluando calidad del clustering...")
        if 'selected_indices' in locals():
            # Si estamos trabajando con un subconjunto, usar la submatriz correspondiente
            sub_similarity_matrix = similarity_matrix[np.ix_(selected_indices, selected_indices)]
            evaluation_metrics = evaluate_clustering(sub_similarity_matrix, Z)
        else:
            evaluation_metrics = evaluate_clustering(similarity_matrix, Z)
        
        # Guardar evaluación
        evaluation_file = f"clustering_results/evaluations/{selected_algorithm}_{metric}_{timestamp}.txt"
        with open(evaluation_file, 'w', encoding='utf-8') as f:
            f.write(f"Evaluación del clustering: {selected_algorithm.replace('_', ' ').title()} con {metric}\n")
            f.write(f"Fecha: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            for metric_name, value in evaluation_metrics.items():
                f.write(f"{metric_name}: {value}\n")
        
        print("\n✅ Proceso finalizado con éxito.")
        print(f"   Dendrograma: '{dendrogram_file}'")
        print(f"   Evaluación: '{evaluation_file}'")
        
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        print(MSG_NO_DATA)
    except Exception as e:
        print(f"\n❌ Error inesperado: {e}")
        import traceback
        traceback.print_exc()


def comparar_algoritmos():
    """
    Compara los resultados de los tres algoritmos de clustering jerárquico.
    """
    try:
        # Cargar los datos
        print("\n[Paso 1/5] Cargando datos bibliográficos...")
        df = load_processed_data()
        
        # Verificar que existan abstracts
        if 'abstract' not in df.columns or df['abstract'].isna().all():
            print(MSG_NO_ABSTRACTS)
            return
            
        # Filtrar entradas que tengan abstract
        df = df.dropna(subset=['abstract']).reset_index(drop=True)
        print(f"✅ Datos cargados correctamente: {len(df)} registros con abstract encontrados.")
        
        # Mostrar vista previa de los abstracts
        print("\nVista previa de abstracts:")
        for i in range(min(2, len(df))):
            abstract = df.iloc[i]['abstract']
            # Mostrar primeros 100 caracteres del abstract
            print(f"[{i+1}] {abstract[:100]}...")
        
        # Seleccionar artículos específicos para el análisis
        print("\n[Paso 2/5] Seleccionando artículos para clustering...")
        selected_indices = select_articles_interactive(df)
        selected_df = df.iloc[selected_indices].copy()
        
        # Seleccionar métrica de similitud
        print("\n[Paso 3/5] Seleccionando métrica de similitud...")
        metric = select_similarity_metric()
        print(f"\n✅ Métrica seleccionada: {metric}")
        
        # Preprocesar abstracts
        print("\n[Paso 4/5] Preprocesando abstracts...")
        abstracts_to_process = selected_df['abstract'].tolist()
        preprocessed_abstracts, vectorized_abstracts = preprocess_abstracts(abstracts_to_process)
        print(f"✅ {len(preprocessed_abstracts)} abstracts preprocesados y vectorizados.")
        
        # Calcular matriz de similitud
        print("\nCalculando matriz de similitud...")
        similarity_matrix = calculate_similarity_matrix(vectorized_abstracts, metric=metric)
        print(f"✅ Matriz de similitud calculada con dimensiones {similarity_matrix.shape}")
        
        # Comparar algoritmos
        print("\n[Paso 5/5] Comparando algoritmos de clustering...")
        
        # Generar timestamp para archivos de salida
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        
        # Para almacenar resultados
        results = []
        
        # Generar etiquetas para los nodos del dendrograma
        if len(selected_df) <= 30:  # Solo si hay pocos artículos para mantener legibilidad
            try:
                # Intentar usar títulos acortados como etiquetas
                doc_labels = []
                for idx, row in selected_df.iterrows():
                    title = str(row.get('title', f"Doc {idx}"))
                    # Acortar título para visualización
                    if len(title) > 30:
                        title = title[:27] + "..."
                    doc_labels.append(title)
                labels = doc_labels
            except Exception as e:  # Capturar excepción específica
                # Fallback a etiquetas genéricas
                labels = [f"Doc {i+1}" for i in range(len(similarity_matrix))]
        else:
            labels = [f"Doc {i+1}" for i in range(len(similarity_matrix))]
        
        # Ejecutar cada algoritmo y evaluar
        for name, info in CLUSTERING_ALGORITHMS.items():
            print(f"\nAplicando algoritmo {name.replace('_', ' ').title()}...")
            
            # Ejecutar clustering
            result = info['function'](similarity_matrix)
            
            # Verificar si estamos trabajando con un subconjunto debido al tamaño de los datos
            if isinstance(result, tuple) and len(result) == 2:
                Z, selected_indices = result
                # Ajustar las etiquetas para reflejar el subconjunto
                subset_labels = [labels[i] for i in selected_indices]
                labels_to_use = subset_labels
                print("   ⚠️ Se está utilizando un subconjunto aleatorio de datos debido al tamaño del dataset.")
            else:
                Z = result
                labels_to_use = labels
            
            # Generar dendrograma
            dendrogram_file = f"clustering_results/dendrograms/{name}_{metric}_{timestamp}.png"
            plot_dendrogram(Z, labels_to_use, title=f"Dendrograma: {name.replace('_', ' ').title()} con {metric}", 
                            filename=dendrogram_file)
            
            # Evaluar clustering - si usamos un subconjunto, debemos ajustar la matriz de similitud
            if isinstance(result, tuple) and len(result) == 2:
                # Si estamos trabajando con un subconjunto, usar la submatriz correspondiente
                Z, selected_indices = result
                sub_similarity_matrix = similarity_matrix[np.ix_(selected_indices, selected_indices)]
                evaluation_metrics = evaluate_clustering(sub_similarity_matrix, Z)
            else:
                evaluation_metrics = evaluate_clustering(similarity_matrix, Z)
            
            # Almacenar resultados
            results.append({
                'algorithm': name,
                'metrics': evaluation_metrics,
                'dendrogram': dendrogram_file
            })
        
        # Guardar comparativa
        comparison_file = f"clustering_results/evaluations/comparison_{metric}_{timestamp}.txt"
        with open(comparison_file, 'w', encoding='utf-8') as f:
            f.write(f"Comparación de algoritmos de clustering con métrica {metric}\n")
            f.write(f"Fecha: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            for result in results:
                f.write(f"\nAlgoritmo: {result['algorithm'].replace('_', ' ').title()}\n")
                f.write(f"Dendrograma: {result['dendrogram']}\n")
                f.write("Métricas de evaluación:\n")
                
                for metric_name, value in result['metrics'].items():
                    f.write(f"  - {metric_name}: {value}\n")
                    
            # Determinar el mejor algoritmo basado en métricas
            best_algorithm = max(results, key=lambda x: x['metrics']['cophenetic_correlation'])
            f.write(f"\nMejor algoritmo según correlación cofenética: {best_algorithm['algorithm'].replace('_', ' ').title()}\n")
            f.write(f"Valor de correlación cofenética: {best_algorithm['metrics']['cophenetic_correlation']}\n")
        
        print("\n✅ Comparación finalizada con éxito.")
        print(f"   Informe de comparación: '{comparison_file}'")
        for result in results:
            print(f"   Dendrograma {result['algorithm'].replace('_', ' ').title()}: '{result['dendrogram']}'")
        
        print(f"\nMejor algoritmo según correlación cofenética: {best_algorithm['algorithm'].replace('_', ' ').title()}")
        print(f"Valor de correlación cofenética: {best_algorithm['metrics']['cophenetic_correlation']}")
        
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        print(MSG_NO_DATA)
    except Exception as e:
        print(f"\n❌ Error inesperado: {e}")
        import traceback
        traceback.print_exc()


def mostrar_menu_clustering():
    """
    Muestra el menú de opciones para la actividad de clustering jerárquico.
    """
    # Verificar primero si todas las dependencias están disponibles
    if not check_dependencies():
        print("\n❌ No se pueden ejecutar las operaciones de clustering debido a dependencias faltantes.")
        print("   Por favor, instale las dependencias necesarias y vuelva a intentarlo.")
        input("\nPresione Enter para volver al menú principal...")
        return
        
    while True:
        print("\n" + "="*60)
        print("  ANÁLISIS DE SIMILITUD CON CLUSTERING JERÁRQUICO")
        print("="*60)
        print("\nSeleccione una opción:")
        print("1. Ejecutar clustering con un algoritmo específico")
        print("2. Comparar los tres algoritmos de clustering")
        print("0. Volver al menú principal")
        
        try:
            choice = int(input(MSG_OPCION))
            
            if choice == 0:
                print("\nVolviendo al menú principal...")
                break
            elif choice == 1:
                ejecutar_clustering_individual()
            elif choice == 2:
                comparar_algoritmos()
            else:
                print("\n❌ Opción no válida. Por favor, seleccione una opción del menú.")
                
        except ValueError:
            print("\n❌ Por favor, ingrese un número válido.")
            
        except KeyboardInterrupt:
            print("\n\n¡Operación cancelada por el usuario!")
            break
        except ImportError as e:
            print(f"\n❌ Error al ejecutar la operación: {e}")
            print("   Es posible que falte instalar alguna dependencia.")
            
        input("\nPresione Enter para continuar...")


def main():
    """
    Función principal para la actividad de clustering jerárquico.
    """
    print("\n=== ANÁLISIS DE SIMILITUD CON CLUSTERING JERÁRQUICO ===")
    print("Esta opción permite analizar la similitud entre abstracts científicos")
    print("mediante algoritmos de agrupamiento jerárquico.")
    
    # Asegurar que los directorios existan
    try:
        ensure_directories()
    except Exception as e:
        print(f"\n❌ Error al crear directorios: {e}")
        return
        
    # Mostrar el menú de opciones
    mostrar_menu_clustering()

if __name__ == "__main__":
    main()