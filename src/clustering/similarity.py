"""
Funciones para calcular la similitud entre abstracts científicos.
Incluye diferentes métricas de similitud: coseno, euclidiana, manhattan y jaccard.
"""

import numpy as np
from typing import List

# Importamos las utilidades comunes
from .utils import check_dependency_status, get_dependency_messages

# Obtener mensajes para dependencias
DEPENDENCY_MESSAGES = get_dependency_messages()

# Comprobar dependencias
dependency_status = check_dependency_status()
scipy_available = dependency_status["scipy_available"]
sklearn_available = dependency_status["sklearn_available"]

# Importación condicional de scipy y sklearn
if scipy_available:
    try:
        from scipy.spatial.distance import pdist, squareform
    except ImportError:
        scipy_available = False
        print("\n⚠️ No se pudo importar los módulos necesarios de scipy.")

if sklearn_available:
    try:
        from sklearn.metrics.pairwise import cosine_similarity
    except ImportError:
        sklearn_available = False
        print("\n⚠️ No se pudo importar los módulos necesarios de scikit-learn.")

def calculate_similarity_matrix(vectors: np.ndarray, metric: str = 'cosine') -> np.ndarray:
    """
    Calcula la matriz de similitud entre los vectores de abstracts.
    
    Args:
        vectors: Matriz de vectores TF-IDF de los abstracts
        metric: Métrica de similitud a utilizar ('cosine', 'euclidean', 'manhattan', 'jaccard')
        
    Returns:
        Matriz de similitud entre los abstracts
    """
    if len(vectors) == 0:
        return np.array([[]])
    
    # Si faltan dependencias, usar un método alternativo simple
    if not scipy_available and not sklearn_available:
        print("⚠️ scipy y scikit-learn no están disponibles. Usando un cálculo de similitud simple.")
        
        # Calcular similitud simple (producto punto normalizado)
        n = len(vectors)
        similarity_matrix = np.zeros((n, n))
        
        for i in range(n):
            for j in range(n):
                # Normalizar vectores
                norm_i = np.linalg.norm(vectors[i])
                norm_j = np.linalg.norm(vectors[j])
                
                # Evitar división por cero
                if norm_i > 0 and norm_j > 0:
                    # Similitud = producto punto normalizado
                    similarity_matrix[i, j] = np.dot(vectors[i], vectors[j]) / (norm_i * norm_j)
                else:
                    similarity_matrix[i, j] = 0
        
        return similarity_matrix
        
    # Si tenemos sklearn pero metric es 'cosine'
    if metric == 'cosine':
        if sklearn_available:
            # Para similitud del coseno, valores más altos = más similares
            similarity_matrix = cosine_similarity(vectors)
            return similarity_matrix
        else:
            # Si no tenemos sklearn, cambiar a métrica euclidiana
            print("⚠️ scikit-learn no está disponible, usando distancia euclidiana en lugar de similitud del coseno.")
            metric = 'euclidean'
    
    # Para las otras métricas necesitamos scipy
    if not scipy_available:
        print(f"⚠️ scipy no está disponible. No se puede calcular la métrica '{metric}'.")
        print("   Usando un cálculo de similitud simple.")
        
        # Utilizar el mismo código de arriba para similitud simple
        n = len(vectors)
        similarity_matrix = np.zeros((n, n))
        
        for i in range(n):
            for j in range(n):
                # Normalizar vectores
                norm_i = np.linalg.norm(vectors[i])
                norm_j = np.linalg.norm(vectors[j])
                
                # Evitar división por cero
                if norm_i > 0 and norm_j > 0:
                    # Similitud = producto punto normalizado
                    similarity_matrix[i, j] = np.dot(vectors[i], vectors[j]) / (norm_i * norm_j)
                else:
                    similarity_matrix[i, j] = 0
        
        return similarity_matrix
    
    # Si llegamos aquí, tenemos scipy disponible
    # Para distancias (euclidiana, manhattan, jaccard), valores más bajos = más similares
    # Convertimos a similitud: similitud = 1 / (1 + distancia)
    scipy_metric = 'cityblock' if metric == 'manhattan' else metric
    distance_matrix = squareform(pdist(vectors, metric=scipy_metric))
    similarity_matrix = 1 / (1 + distance_matrix)
    return similarity_matrix