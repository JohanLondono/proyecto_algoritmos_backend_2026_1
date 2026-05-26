"""
Script para ejecutar el analizador de similitud textual.
"""

import os
import sys

# Asegurar que los módulos del proyecto sean accesibles
# Agregar el directorio raíz del proyecto al path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Importar el módulo principal
from src.similarity_analyzer import main

if __name__ == "__main__":
    # Ejecutar la aplicación
    main()
