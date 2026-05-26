"""
Función para seleccionar artículos específicos para análisis de clustering.
"""

from typing import List
import pandas as pd

def select_articles_interactive(df: pd.DataFrame) -> List[int]:
    """
    Permite al usuario seleccionar artículos específicos para el análisis de clustering.
    
    Args:
        df: DataFrame con los datos de los artículos
        
    Returns:
        Lista de índices de los artículos seleccionados
    """
    print("\n=== SELECCIÓN DE ARTÍCULOS PARA CLUSTERING ===")
    print(f"Hay {len(df)} artículos disponibles para analizar.")
    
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
    print("\nSeleccione los artículos para clustering (mínimo 2).")
    print("Para seleccionar todos los artículos, deje en blanco y presione Enter.")
    print("O ingrese los números separados por comas (ejemplo: 1,3,5,10)")
    
    while True:
        selection_input = input("\nSelección: ").strip()
        
        # Si no hay selección, usar todos los artículos
        if not selection_input:
            print(f"✅ Seleccionados todos los {len(df)} artículos para clustering.")
            return list(range(len(df)))
        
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
            
            print(f"✅ Seleccionados {len(selected_indices)} artículos para clustering.")
            return selected_indices
            
        except ValueError:
            print("Error: Ingrese números válidos separados por comas o deje en blanco para seleccionar todos.")