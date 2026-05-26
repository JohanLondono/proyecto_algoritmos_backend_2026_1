"""
Módulo de clustering jerárquico para el proyecto de análisis de algoritmos.
Implementa diferentes algoritmos de agrupamiento jerárquico para analizar
la similitud entre abstracts de artículos científicos.
"""

# Importación diferida para evitar importaciones circulares
def run_clustering_activity():
    """
    Ejecuta la actividad de clustering jerárquico.
    Importa la función principal desde el módulo de manera diferida
    para evitar problemas de importación circular.
    """
    from src.clustering.main import main
    return main()
    return main()