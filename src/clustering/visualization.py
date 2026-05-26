"""
Funciones para visualizar los resultados del clustering jerárquico
mediante dendrogramas.
"""

import numpy as np
from typing import List, Optional

# Importamos las utilidades comunes
from .utils import check_dependency_status, get_dependency_messages

# Obtener mensajes para dependencias
DEPENDENCY_MESSAGES = get_dependency_messages()
MPL_ERROR_MSG = DEPENDENCY_MESSAGES["matplotlib"]
SCIPY_ERROR_MSG = DEPENDENCY_MESSAGES["scipy"]

# Comprobar dependencias
dependency_status = check_dependency_status()
mpl_available = dependency_status["matplotlib_available"]
scipy_available = dependency_status["scipy_available"]

# Importación condicional de matplotlib
if mpl_available:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        mpl_available = False
        print("\n⚠️ No se pudo importar matplotlib correctamente.")

# Importación condicional de scipy
if scipy_available:
    try:
        from scipy.cluster.hierarchy import dendrogram
    except ImportError:
        scipy_available = False
        print("\n⚠️ No se pudo importar el módulo scipy.cluster.hierarchy.")

def plot_dendrogram(z_matrix: np.ndarray, labels: List[str], title: str = "Dendrograma", 
                    filename: Optional[str] = None) -> None:
    """
    Genera un dendrograma a partir de los resultados del clustering jerárquico.
    
    Args:
        z_matrix: Matriz de linkage (salida del algoritmo de clustering)
        labels: Lista de etiquetas para los nodos hoja
        title: Título del gráfico
        filename: Nombre del archivo para guardar el gráfico (opcional)
    """
    if not mpl_available:
        raise ImportError(MPL_ERROR_MSG)
    if not scipy_available:
        raise ImportError(SCIPY_ERROR_MSG)
    
    plt.figure(figsize=(12, 8))
    
    # Crear dendrograma
    dendrogram(
        z_matrix,
        orientation='right',  # Orientación vertical, de izquierda a derecha
        labels=labels,
        distance_sort='descending',
        show_leaf_counts=True,
        leaf_font_size=10,
    )
    
    plt.title(title)
    plt.xlabel('Distancia')
    plt.tight_layout()
    
    # Guardar o mostrar el gráfico
    if filename:
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()