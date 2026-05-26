"""
Script para ejecutar el analizador de frecuencia de palabras.
"""

import os
import sys

# Asegurar que los módulos del proyecto sean accesibles
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Importar el módulo principal
from src.word_frequency_analyzer import main

if __name__ == "__main__":
    # Ejecutar la aplicación
    main()
