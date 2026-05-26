"""
Implementación de algoritmos de clustering jerárquico.
Incluye tres algoritmos principales: Single Linkage, Complete Linkage y Average Linkage.
"""

import numpy as np
from typing import Dict, List, Any

# Constantes
COMPLEXITY_QUADRATIC = "O(n²)"

# Importamos las utilidades comunes
from .utils import check_dependency_status, get_dependency_messages

# Obtener mensajes para dependencias
DEPENDENCY_MESSAGES = get_dependency_messages()
SCIPY_ERROR_MSG = DEPENDENCY_MESSAGES["scipy"]

# Comprobar dependencias
dependency_status = check_dependency_status()
scipy_available = dependency_status["scipy_available"]

# Importación condicional de scipy
if scipy_available:
    try:
        from scipy.cluster.hierarchy import linkage
    except ImportError:
        scipy_available = False
        print("\n⚠️ No se pudo importar el módulo scipy.cluster.hierarchy.")
        print("   Es posible que necesites actualizar la versión de scipy.")

def single_linkage(similarity_matrix: np.ndarray) -> np.ndarray:
    """
    Implementa el algoritmo de clustering jerárquico Single Linkage (vecino más cercano).
    
    En este algoritmo, la distancia entre dos clusters es la distancia mínima entre
    cualquier par de elementos, cada uno de un cluster diferente.
    
    Args:
        similarity_matrix: Matriz de similitud entre documentos.
        
    Returns:
        Matriz Z que describe la agrupación jerárquica.
    """
    if not scipy_available:
        raise ImportError(SCIPY_ERROR_MSG)
        
    # Convertir matriz de similitud a matriz de distancia si es necesario
    # (si la matriz es de similitud, donde valores más altos = más similares)
    max_val = np.max(similarity_matrix)
    distance_matrix = max_val - similarity_matrix
    
    # Asegurarse de que la diagonal sea 0
    np.fill_diagonal(distance_matrix, 0)
    
    # Obtener dimensiones de la matriz de distancia
    n_samples = distance_matrix.shape[0]
    
    # Si hay demasiadas muestras, tomar un subconjunto para evitar problemas de recursión
    if n_samples > 1000:
        print(f"\n⚠️ El conjunto de datos es muy grande ({n_samples} muestras).")
        print("   Se utilizará un subconjunto aleatorio de 1000 muestras para evitar errores de recursión.")
        
        # Seleccionar índices aleatorios usando el nuevo generador de numpy
        rng = np.random.default_rng(42)  # Para reproducibilidad
        selected_indices = rng.choice(n_samples, size=1000, replace=False)
        
        # Obtener submatriz
        distance_matrix = distance_matrix[np.ix_(selected_indices, selected_indices)]
        
        # Retornar también los índices seleccionados para referencia
        return linkage(distance_matrix, method='single'), selected_indices
    
    # Aplicar Single Linkage (método 'single' en scipy)
    return linkage(distance_matrix, method='single')


def complete_linkage(similarity_matrix: np.ndarray) -> np.ndarray:
    """
    Implementa el algoritmo de clustering jerárquico Complete Linkage (vecino más lejano).
    
    En este algoritmo, la distancia entre dos clusters es la distancia máxima entre
    cualquier par de elementos, cada uno de un cluster diferente.
    
    Args:
        similarity_matrix: Matriz de similitud entre documentos.
        
    Returns:
        Matriz Z que describe la agrupación jerárquica.
    """
    if not scipy_available:
        raise ImportError(SCIPY_ERROR_MSG)
        
    # Convertir matriz de similitud a matriz de distancia
    max_val = np.max(similarity_matrix)
    distance_matrix = max_val - similarity_matrix
    
    # Asegurarse de que la diagonal sea 0
    np.fill_diagonal(distance_matrix, 0)
    
    # Obtener dimensiones de la matriz de distancia
    n_samples = distance_matrix.shape[0]
    
    # Si hay demasiadas muestras, tomar un subconjunto para evitar problemas de recursión
    if n_samples > 1000:
        print(f"\n⚠️ El conjunto de datos es muy grande ({n_samples} muestras).")
        print("   Se utilizará un subconjunto aleatorio de 1000 muestras para evitar errores de recursión.")
        
        # Seleccionar índices aleatorios usando el nuevo generador de numpy
        rng = np.random.default_rng(42)  # Para reproducibilidad
        selected_indices = rng.choice(n_samples, size=1000, replace=False)
        
        # Obtener submatriz
        distance_matrix = distance_matrix[np.ix_(selected_indices, selected_indices)]
        
        # Retornar también los índices seleccionados para referencia
        return linkage(distance_matrix, method='complete'), selected_indices
    
    # Aplicar Complete Linkage (método 'complete' en scipy)
    return linkage(distance_matrix, method='complete')


def average_linkage(similarity_matrix: np.ndarray) -> np.ndarray:
    """
    Implementa el algoritmo de clustering jerárquico Average Linkage (UPGMA).
    
    En este algoritmo, la distancia entre dos clusters es el promedio de las distancias
    entre todos los pares de elementos, cada uno de un cluster diferente.
    
    Args:
        similarity_matrix: Matriz de similitud entre documentos.
        
    Returns:
        Matriz Z que describe la agrupación jerárquica.
    """
    if not scipy_available:
        raise ImportError(SCIPY_ERROR_MSG)
        
    # Convertir matriz de similitud a matriz de distancia
    max_val = np.max(similarity_matrix)
    distance_matrix = max_val - similarity_matrix
    
    # Asegurarse de que la diagonal sea 0
    np.fill_diagonal(distance_matrix, 0)
    
    # Obtener dimensiones de la matriz de distancia
    n_samples = distance_matrix.shape[0]
    
    # Si hay demasiadas muestras, tomar un subconjunto para evitar problemas de recursión
    if n_samples > 1000:
        print(f"\n⚠️ El conjunto de datos es muy grande ({n_samples} muestras).")
        print("   Se utilizará un subconjunto aleatorio de 1000 muestras para evitar errores de recursión.")
        
        # Seleccionar índices aleatorios usando el nuevo generador de numpy
        rng = np.random.default_rng(42)  # Para reproducibilidad
        selected_indices = rng.choice(n_samples, size=1000, replace=False)
        
        # Obtener submatriz
        distance_matrix = distance_matrix[np.ix_(selected_indices, selected_indices)]
        
        # Retornar también los índices seleccionados para referencia
        return linkage(distance_matrix, method='average'), selected_indices
    
    # Aplicar Average Linkage (método 'average' en scipy)
    return linkage(distance_matrix, method='average')


# Diccionario con los algoritmos disponibles y sus características
CLUSTERING_ALGORITHMS = {
    "single_linkage": {
        "function": single_linkage,
        "description": "Agrupa basándose en la distancia mínima entre clusters (vecino más cercano)",
        "complexity": COMPLEXITY_QUADRATIC
    },
    "complete_linkage": {
        "function": complete_linkage,
        "description": "Agrupa basándose en la distancia máxima entre clusters (vecino más lejano)",
        "complexity": COMPLEXITY_QUADRATIC
    },
    "average_linkage": {
        "function": average_linkage,
        "description": "Agrupa basándose en la distancia promedio entre todos los pares de elementos de clusters distintos",
        "complexity": COMPLEXITY_QUADRATIC
    }
}