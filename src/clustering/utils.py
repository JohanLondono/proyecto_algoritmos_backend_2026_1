"""
Utilidades comunes para el módulo de clustering.
Contiene funciones auxiliares para verificación de dependencias y recursos.
"""

import importlib
import subprocess
import sys
from typing import Dict, Optional, Any

def ensure_package(package_name: str) -> bool:
    """
    Verifica si un paquete está instalado e intenta instalarlo si no lo está.
    
    Args:
        package_name: Nombre del paquete a verificar/instalar
        
    Returns:
        bool: True si el paquete está disponible, False en caso contrario
    """
    try:
        importlib.import_module(package_name)
        return True
    except ImportError:
        print(f"⚠️ {package_name} no está instalado. Intentando instalar...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", package_name], 
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print(f"✓ {package_name} instalado correctamente")
            return True
        except Exception as e:
            print(f"❌ Error al instalar {package_name}: {e}")
            print(f"   Por favor, instálelo manualmente: pip install {package_name}")
            return False

def check_dependency_status() -> Dict[str, bool]:
    """
    Verifica el estado de las dependencias necesarias para el módulo de clustering.
    
    Returns:
        Dict: Diccionario con el estado de las dependencias
    """
    status = {
        "scipy_available": False,
        "sklearn_available": False,
        "matplotlib_available": False,
        "nltk_available": False,
        "pandas_available": False,
        "numpy_available": False
    }
    
    # Verificar scipy
    try:
        import scipy
        status["scipy_available"] = True
    except ImportError:
        print("\n⚠️ scipy no está instalado. Algunas funciones de clustering no estarán disponibles.")
        print("   Instala la dependencia con: pip install scipy\n")
    
    # Verificar scikit-learn
    try:
        import sklearn
        status["sklearn_available"] = True
    except ImportError:
        print("\n⚠️ scikit-learn no está instalado. La vectorización de texto será limitada.")
        print("   Instala la dependencia con: pip install scikit-learn\n")
    
    # Verificar matplotlib
    try:
        import matplotlib
        status["matplotlib_available"] = True
    except ImportError:
        print("\n⚠️ matplotlib no está instalado. La visualización no estará disponible.")
        print("   Instala la dependencia con: pip install matplotlib\n")
    
    # Verificar nltk
    try:
        import nltk
        status["nltk_available"] = True
    except ImportError:
        print("\n⚠️ NLTK no está instalado. El preprocesamiento de texto será limitado.")
        print("   Instala la dependencia con: pip install nltk\n")
    
    # Verificar pandas
    try:
        import pandas
        status["pandas_available"] = True
    except ImportError:
        print("\n⚠️ pandas no está instalado. La manipulación de datos será limitada.")
        print("   Instala la dependencia con: pip install pandas\n")
    
    # Verificar numpy (siempre debería estar disponible)
    try:
        import numpy
        status["numpy_available"] = True
    except ImportError:
        print("\n⚠️ numpy no está instalado. La mayoría de funciones no estarán disponibles.")
        print("   Instala la dependencia con: pip install numpy\n")
    
    return status

def get_dependency_messages() -> Dict[str, str]:
    """
    Obtiene los mensajes de error para las dependencias faltantes.
    
    Returns:
        Dict: Diccionario con mensajes de error para cada dependencia
    """
    return {
        "scipy": "La librería scipy no está instalada. Instale con: pip install scipy",
        "sklearn": "La librería scikit-learn no está instalada. Instale con: pip install scikit-learn",
        "matplotlib": "La librería matplotlib no está instalada. Instale con: pip install matplotlib",
        "nltk": "La librería nltk no está instalada. Instale con: pip install nltk",
        "pandas": "La librería pandas no está instalada. Instale con: pip install pandas",
        "numpy": "La librería numpy no está instalada. Instale con: pip install numpy"
    }