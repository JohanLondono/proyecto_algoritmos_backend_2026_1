"""
Módulo para visualizar los resultados del análisis de similitud.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from typing import Dict, List, Any
import os

class SimilarityVisualizer:
    """
    Clase para visualizar resultados de análisis de similitud textual.
    """
    
    @staticmethod
    def plot_similarity_heatmaps(similarity_matrices: Dict[str, List[List[float]]], 
                               article_titles: List[str], output_dir: str = None):
        """
        Crea mapas de calor para visualizar las matrices de similitud.
        
        Args:
            similarity_matrices: Diccionario con matrices de similitud por algoritmo
            article_titles: Títulos de los artículos (para etiquetas)
            output_dir: Directorio donde guardar las imágenes (opcional)
        """
        # Acortar títulos largos para las etiquetas
        short_titles = []
        for title in article_titles:
            if len(title) > 30:
                short_titles.append(title[:27] + "...")
            else:
                short_titles.append(title)
        
        # Crear un mapa de calor para cada algoritmo
        for algo_name, matrix in similarity_matrices.items():
            plt.figure(figsize=(10, 8))
            
            # Crear el mapa de calor
            sns.heatmap(matrix, annot=True, fmt=".2f", cmap="YlGnBu",
                        xticklabels=short_titles, yticklabels=short_titles,
                        vmin=0, vmax=1)
            
            # Configurar título y etiquetas
            plt.title(f"Matriz de Similitud - {algo_name.replace('_', ' ').title()}")
            plt.tight_layout()
            
            # Guardar la imagen o mostrarla
            if output_dir:
                plt.savefig(os.path.join(output_dir, f"heatmap_{algo_name}.png"), dpi=300, bbox_inches="tight")
                plt.close()
            else:
                plt.show()
    
    @staticmethod
    def plot_similarity_comparison(comparisons: List[Dict[str, Any]], output_dir: str = None):
        """
        Crea un gráfico de barras comparando los resultados de diferentes algoritmos.
        
        Args:
            comparisons: Lista de resultados de comparación
            output_dir: Directorio donde guardar la imagen (opcional)
        """
        n_comparisons = len(comparisons)
        if n_comparisons == 0:
            return
        
        # Extraer algoritmos y valores
        algorithms = list(comparisons[0]['summary'].keys())
        n_algorithms = len(algorithms)
        
        # Preparar datos para el gráfico
        data = []
        labels = []
        
        for i, comparison in enumerate(comparisons):
            # Crear etiqueta para esta comparación
            label = f"Comp. {i+1}: {comparison['article1']['title'][:20]}... vs {comparison['article2']['title'][:20]}..."
            labels.append(label)
            
            # Obtener valores de similitud
            values = [comparison['summary'][algo] for algo in algorithms]
            data.append(values)
        
        # Crear figura
        plt.figure(figsize=(12, 6 + 0.5 * n_comparisons))
        
        # Posiciones de las barras
        positions = np.arange(n_comparisons)
        bar_width = 0.8 / n_algorithms
        
        # Crear barras para cada algoritmo
        for i, algo in enumerate(algorithms):
            offset = bar_width * i - 0.4 + bar_width/2
            plt.barh([p + offset for p in positions], 
                    [d[i] for d in data], 
                    height=bar_width, 
                    label=algo.replace('_', ' ').title())
        
        # Configurar gráfico
        plt.yticks(positions, labels)
        plt.xlabel('Valor de Similitud')
        plt.title('Comparación de Algoritmos de Similitud')
        plt.legend()
        plt.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        
        # Guardar la imagen o mostrarla
        if output_dir:
            plt.savefig(os.path.join(output_dir, "similarity_comparison.png"), dpi=300, bbox_inches="tight")
            plt.close()
        else:
            plt.show()
    
    @staticmethod
    def plot_algorithm_distribution(similarity_matrices: Dict[str, List[List[float]]], 
                                  output_dir: str = None):
        """
        Crea un gráfico de violín mostrando la distribución de valores de similitud por algoritmo.
        
        Args:
            similarity_matrices: Diccionario con matrices de similitud por algoritmo
            output_dir: Directorio donde guardar la imagen (opcional)
        """
        # Preparar datos para el gráfico
        algorithm_names = []
        similarity_values = []
        
        for algo_name, matrix in similarity_matrices.items():
            # Extraer valores de similitud (solo mitad triangular superior para evitar duplicados)
            n = len(matrix)
            for i in range(n):
                for j in range(i+1, n):  # Solo mitad triangular superior
                    algorithm_names.append(algo_name.replace('_', ' ').title())
                    similarity_values.append(matrix[i][j])
        
        # Crear DataFrame
        data = pd.DataFrame({
            'Algoritmo': algorithm_names,
            'Similitud': similarity_values
        })
        
        # Crear gráfico
        plt.figure(figsize=(10, 6))
        
        # Crear gráfico de violín
        sns.violinplot(x='Algoritmo', y='Similitud', data=data)
        sns.stripplot(x='Algoritmo', y='Similitud', data=data, size=4, color=".3")
        
        plt.grid(axis='y', alpha=0.3)
        plt.title('Distribución de Valores de Similitud por Algoritmo')
        plt.tight_layout()
        
        # Guardar la imagen o mostrarla
        if output_dir:
            plt.savefig(os.path.join(output_dir, "algorithm_distribution.png"), dpi=300, bbox_inches="tight")
            plt.close()
        else:
            plt.show()
