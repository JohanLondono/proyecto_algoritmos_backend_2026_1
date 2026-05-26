"""
Herramienta de línea de comandos para analizar la similitud textual entre abstracts de artículos.
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np
from typing import List, Dict, Any
import matplotlib.pyplot as plt

# Importar nuestros módulos de similitud
# Corregir la ruta de importación
from src.similarity.analyzer import SimilarityAnalyzer
from src.similarity.visualizer import SimilarityVisualizer

def load_articles(csv_path: str) -> pd.DataFrame:
    """Carga artículos desde un archivo CSV."""
    try:
        df = pd.read_csv(csv_path)
        required_cols = ['title', 'abstract']
        
        # Verificar columnas requeridas
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"El archivo CSV debe contener una columna '{col}'")
        
        # Filtrar artículos sin abstract
        df = df.dropna(subset=['abstract'])
        
        if len(df) == 0:
            raise ValueError("No hay artículos con abstract para analizar")
        
        return df
    except Exception as e:
        print(f"Error al cargar artículos: {e}")
        sys.exit(1)

def select_articles_interactive(df: pd.DataFrame) -> List[int]:
    """
    Permite al usuario seleccionar artículos de manera interactiva.
    
    Returns:
        Lista de índices de los artículos seleccionados
    """
    print("\n=== SELECCIÓN DE ARTÍCULOS PARA COMPARACIÓN ===")
    print(f"Hay {len(df)} artículos disponibles para comparar.")
    
    # Mostrar artículos
    print("\nLista de artículos disponibles:")
    for i, (idx, row) in enumerate(df.iterrows()):
        authors = row.get('authors', 'Unknown')
        if isinstance(authors, str) and len(authors) > 50:
            authors = authors[:47] + "..."
        elif not isinstance(authors, str):
            authors = 'Unknown'
        
        # Manejar el caso donde el título no sea una cadena
        title = row.get('title', f"Article {idx}")
        if not isinstance(title, str):
            # Si el título es NaN o un float, usar un título genérico
            title = f"Article {idx}"
        elif len(title) > 70:
            title = title[:67] + "..."
        
        print(f"{i+1}. {title} (por {authors})")
    
    # Solicitar selección al usuario
    print("\nSeleccione los artículos a comparar (al menos 2).")
    print("Ingrese los números separados por comas (ejemplo: 1,3,5)")
    
    while True:
        selection_input = input("\nSelección: ")
        
        try:
            # Parsear selección
            selected_nums = [int(x.strip()) for x in selection_input.split(',') if x.strip()]
            
            # Validar selección
            if len(selected_nums) < 2:
                print("Error: Debe seleccionar al menos 2 artículos.")
                continue
            
            # Convertir a índices de 0-based
            selected_indices = [num-1 for num in selected_nums]
            
            # Validar índices
            if any(idx < 0 or idx >= len(df) for idx in selected_indices):
                print(f"Error: Los números deben estar entre 1 y {len(df)}.")
                continue
            
            return selected_indices
            
        except ValueError:
            print("Error: Ingrese números válidos separados por comas.")

def select_algorithms_interactive() -> List[str]:
    """
    Permite al usuario seleccionar los algoritmos a utilizar.
    
    Returns:
        Lista de nombres de algoritmos seleccionados
    """
    algorithms = {
        '1': ('levenshtein', 'Distancia de Levenshtein (clásico)'),
        '2': ('jaccard', 'Similitud de Jaccard (clásico)'),
        '3': ('cosine_tfidf', 'Similitud del Coseno con TF-IDF (clásico)'),
        '4': ('jaro_winkler', 'Similitud de Jaro-Winkler (clásico)'),
        '5': ('word2vec', 'Word Embeddings - Word2Vec/GloVe (IA)'),
        '6': ('transformer', 'Sentence Transformers - BERT (IA)')
    }
    
    print("\n=== SELECCIÓN DE ALGORITMOS ===")
    print("Seleccione los algoritmos que desea utilizar:")
    
    for key, (_, name) in algorithms.items():
        print(f"{key}. {name}")
    
    print("7. Todos los algoritmos")
    
    while True:
        selection_input = input("\nSelección (números separados por comas): ")
        
        try:
            # Parsear selección
            selected_nums = [x.strip() for x in selection_input.split(',') if x.strip()]
            
            # Validar selección
            if not selected_nums:
                print("Error: Debe seleccionar al menos un algoritmo.")
                continue
            
            # Procesar "todos" (opción 7)
            if '7' in selected_nums:
                return [algo for algo, _ in algorithms.values()]
            
            # Validar cada número
            valid_keys = algorithms.keys()
            if any(num not in valid_keys for num in selected_nums):
                print(f"Error: Los números deben estar entre 1 y {len(algorithms)+1}.")
                continue
            
            # Obtener algoritmos seleccionados
            return [algorithms[num][0] for num in selected_nums]
            
        except ValueError:
            print("Error: Ingrese números válidos separados por comas.")

def main():
    """Función principal para la herramienta de línea de comandos."""
    print("=" * 70)
    print("  ANALIZADOR DE SIMILITUD TEXTUAL PARA ABSTRACTS DE ARTÍCULOS CIENTÍFICOS")
    print("=" * 70)
    
    parser = argparse.ArgumentParser(description='Analiza la similitud entre abstracts de artículos científicos.')
    
    parser.add_argument('--csv', dest='csv_path', type=str,
                        help='Ruta al archivo CSV con los artículos a analizar')
    
    parser.add_argument('--output', dest='output_dir', type=str, default='similarity_results',
                        help='Directorio donde guardar los resultados (predeterminado: similarity_results)')
    
    args = parser.parse_args()
    
    # Si no se proporciona un archivo CSV, usar el de entradas únicas del pipeline principal
    if args.csv_path is None:
        default_csv = 'data/processed/unique_entries.csv'
        if os.path.exists(default_csv):
            args.csv_path = default_csv
            print(f"Utilizando archivo CSV por defecto: {default_csv}")
        else:
            print("Error: No se especificó un archivo CSV y no se encontró el archivo por defecto.")
            print("Ejecute primero el pipeline principal o proporcione un CSV con --csv")
            sys.exit(1)
    
    # Cargar artículos
    print(f"\nCargando artículos desde: {args.csv_path}")
    df = load_articles(args.csv_path)
    print(f"Se cargaron {len(df)} artículos con abstracts válidos.")
    
    # Seleccionar artículos
    selected_indices = select_articles_interactive(df)
    selected_df = df.iloc[selected_indices].copy()
    print(f"\nSeleccionados {len(selected_df)} artículos para comparación.")
    
    # Seleccionar algoritmos
    selected_algorithms = select_algorithms_interactive()
    print(f"\nAlgoritmos seleccionados: {', '.join(selected_algorithms)}")
    
    # Crear e inicializar el analizador de similitud
    print("\nInicializando analizador de similitud...")
    analyzer = SimilarityAnalyzer()
    
    # Realizar análisis de similitud
    print("\nAnalizando similitud entre los abstracts seleccionados...")
    analysis_results = analyzer.analyze_abstracts_from_dataframe(
        df=df, 
        abstract_col='abstract',
        ids=selected_indices,
        algorithms=selected_algorithms
    )
    
    # Crear directorio de salida si no existe
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
    
    # Guardar resultados
    print("\nGuardando resultados del análisis...")
    output_path = analyzer.save_analysis(analysis_results, args.output_dir)
    
    # Crear visualizaciones
    print("\nGenerando visualizaciones...")
    visualizer = SimilarityVisualizer()
    
    # Obtener títulos de artículos para etiquetas
    article_titles = [article['title'] for article in analysis_results['articles']]
    
    # Generar gráficos
    visualizer.plot_similarity_heatmaps(
        similarity_matrices=analysis_results['similarity_matrices'],
        article_titles=article_titles,
        output_dir=output_path
    )
    
    visualizer.plot_similarity_comparison(
        comparisons=analysis_results['comparisons'],
        output_dir=output_path
    )
    
    visualizer.plot_algorithm_distribution(
        similarity_matrices=analysis_results['similarity_matrices'],
        output_dir=output_path
    )
    
    print(f"\n¡Análisis completado! Los resultados se guardaron en: {output_path}")
    print("Se generaron los siguientes archivos:")
    print(f"  - CSV con información de artículos: {os.path.join(output_path, 'articles.csv')}")
    print(f"  - Matrices de similitud en formato CSV")
    print(f"  - Análisis completo en formato JSON: {os.path.join(output_path, 'full_analysis.json')}")
    print(f"  - Visualizaciones en formato PNG")
    print("\nPara interpretar los resultados:")
    print("1. Los valores de similitud van de 0 (sin similitud) a 1 (idénticos)")
    print("2. Compare las distribuciones de similitud entre diferentes algoritmos")
    print("3. Revise la explicación de cada algoritmo en el archivo JSON")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nOperación cancelada por el usuario.")
        sys.exit(0)
    except Exception as e:
        print(f"\nError inesperado: {e}")
        sys.exit(1)
