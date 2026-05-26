"""
Funciones para evaluar la calidad de los resultados del clustering jerárquico.
Incluye métricas como la correlación cofenética, el índice de Silhouette y el índice Davies-Bouldin.
"""

import numpy as np
from typing import Dict, Optional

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
        from scipy.cluster.hierarchy import cophenet
        from scipy.spatial.distance import pdist
    except ImportError:
        scipy_available = False
        print("\n⚠️ No se pudieron importar los módulos necesarios de scipy.")
        print("   Las funciones de evaluación no estarán disponibles.")

def evaluate_clustering(similarity_matrix: np.ndarray, z_matrix: np.ndarray) -> Dict[str, float]:
    """
    Evalúa la calidad del clustering jerárquico utilizando diferentes métricas.
    
    Args:
        similarity_matrix: Matriz de similitud original
        z_matrix: Matriz de linkage (salida del algoritmo de clustering)
        
    Returns:
        Diccionario con las métricas de evaluación
    """
    if not scipy_available:
        raise ImportError(SCIPY_ERROR_MSG)
        
    metrics = {}
    
    # Convertir matriz de similitud a matriz de distancia
    max_val = np.max(similarity_matrix)
    distance_matrix = max_val - similarity_matrix
    np.fill_diagonal(distance_matrix, 0)
    
    # Calcular distancias originales (condensed form)
    original_distances = pdist(distance_matrix)
    
    # Calcular correlación cofenética
    # Este coeficiente mide cómo de bien el dendrograma preserva las distancias originales
    c, _ = cophenet(z_matrix, original_distances)
    metrics['cophenetic_correlation'] = c
    
    # Otras posibles métricas de evaluación:
    # - Índice de Silhouette: requiere conocer las etiquetas de cluster específicas
    # - Índice Davies-Bouldin: requiere conocer las etiquetas de cluster específicas
    # - Índice de Calinski-Harabasz: requiere conocer las etiquetas de cluster específicas
    
    # Para implementar estas métricas adicionales, necesitaríamos cortar el dendrograma a un nivel específico
    # y obtener las etiquetas de cluster para cada documento, lo cual podría ser una extensión futura.
    
    return metrics