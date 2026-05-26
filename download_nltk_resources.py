"""
Script para descargar los recursos de NLTK necesarios para el análisis de texto.
Este script garantiza que todos los recursos requeridos por los diferentes módulos 
(similitud, clustering, análisis de frecuencia) estén disponibles.
"""

import nltk
import sys
import os
import importlib
import subprocess

def check_and_install_nltk():
    """Verifica si NLTK está instalado y lo instala si no lo está."""
    try:
        import nltk
        return True
    except ImportError:
        print("NLTK no está instalado. Intentando instalarlo...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "nltk"])
            print("✓ NLTK instalado correctamente")
            return True
        except Exception as e:
            print(f"❌ Error al instalar NLTK: {e}")
            print("Por favor, instale NLTK manualmente usando: pip install nltk")
            return False

def download_nltk_resources():
    """Descarga todos los recursos de NLTK necesarios para la aplicación."""
    resources = [
        'punkt',      # Necesario para tokenización de palabras y frases
        'stopwords',  # Palabras comunes para filtrar
        'wordnet',    # Base de datos léxica para lematización
        'averaged_perceptron_tagger',  # Para etiquetado POS
        'omw-1.4',    # Open Multilingual Wordnet
        'words',      # Diccionario de palabras
        'vader_lexicon'  # Para análisis de sentimientos
    ]
    
    print("=== Descargando recursos de NLTK ===")
    
    # Crear directorio para datos de NLTK si no existe
    nltk_data_dir = os.path.expanduser("~/nltk_data")
    if not os.path.exists(nltk_data_dir):
        try:
            os.makedirs(nltk_data_dir)
            print(f"Directorio creado: {nltk_data_dir}")
        except Exception as e:
            print(f"⚠️ No se pudo crear el directorio {nltk_data_dir}: {e}")
    
    successful = True
    for resource in resources:
        print(f"Descargando '{resource}'...")
        try:
            # Intentamos verificar si el recurso ya está disponible
            try:
                nltk.data.find(f"{resource}")
                print(f"✓ '{resource}' ya está descargado")
                continue
            except LookupError:
                pass
            
            # Si no está disponible, lo descargamos
            nltk.download(resource, quiet=False)
            print(f"✓ '{resource}' descargado correctamente")
        except Exception as e:
            print(f"❌ Error al descargar '{resource}': {e}")
            successful = False
    
    if successful:
        print("\n✅ ¡Todos los recursos de NLTK han sido descargados correctamente!")
        print("Ahora puede ejecutar los análisis de texto sin problemas.")
    else:
        print("\n⚠️ Algunos recursos no pudieron ser descargados.")
        print("Los análisis podrían no funcionar correctamente.")
    
    return successful

def check_additional_dependencies():
    """Verifica si otras dependencias importantes están instaladas."""
    dependencies = {
        'scipy': 'scipy',
        'numpy': 'numpy',
        'sklearn': 'scikit-learn',
        'matplotlib': 'matplotlib',
        'pandas': 'pandas'
    }
    
    print("\n=== Verificando dependencias adicionales ===")
    all_installed = True
    
    for module, pip_package in dependencies.items():
        try:
            importlib.import_module(module)
            print(f"✓ {pip_package} está instalado")
        except ImportError:
            print(f"❌ {pip_package} no está instalado")
            all_installed = False
            try:
                print(f"   Intentando instalar {pip_package}...")
                subprocess.check_call([sys.executable, "-m", "pip", "install", pip_package])
                print(f"✓ {pip_package} instalado correctamente")
            except Exception as e:
                print(f"❌ Error al instalar {pip_package}: {e}")
                print(f"   Por favor, instale manualmente usando: pip install {pip_package}")
    
    return all_installed

if __name__ == "__main__":
    print("Este script descargará los recursos de NLTK y verificará dependencias necesarias.")
    
    try:
        # Verificar si NLTK está instalado
        if not check_and_install_nltk():
            sys.exit(1)
        
        # Descargar recursos NLTK
        nltk_success = download_nltk_resources()
        
        # Verificar dependencias adicionales
        dep_success = check_additional_dependencies()
        
        if nltk_success and dep_success:
            print("\n✅ Todas las configuraciones se completaron con éxito.")
            print("Ahora puede ejecutar los análisis sin problemas.")
            sys.exit(0)
        else:
            print("\n⚠️ Algunas configuraciones no se completaron correctamente.")
            print("Es posible que algunos análisis no funcionen bien.")
            print("Revise los mensajes de error e inténtelo de nuevo o instale las dependencias manualmente.")
            sys.exit(1)
    except KeyboardInterrupt:
        print("\n\nOperación cancelada por el usuario.")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error inesperado: {e}")
        sys.exit(1)
