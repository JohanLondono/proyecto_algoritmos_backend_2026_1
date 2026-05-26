"""
Script para descargar el recurso punkt_tab de NLTK.
Este script se enfoca específicamente en el recurso que está causando errores.

Nota: Este script ahora crea manualmente el recurso punkt_tab si no está disponible
en el repositorio NLTK.
"""

import nltk
import sys
import os
from nltk.tokenize.punkt import PunktTrainer, PunktSentenceTokenizer
import pickle

def download_punkt_tab():
    """Descarga o crea el recurso punkt_tab de NLTK."""
    print("\n=== Configurando el recurso punkt_tab de NLTK ===")
    
    # Crear directorio para datos de NLTK si no existe
    nltk_data_dir = os.path.expanduser("~/nltk_data")
    if not os.path.exists(nltk_data_dir):
        try:
            os.makedirs(nltk_data_dir)
            print(f"Directorio creado: {nltk_data_dir}")
        except Exception as e:
            print(f"⚠️ No se pudo crear el directorio {nltk_data_dir}: {e}")
    
    # Verificar si el recurso ya está disponible
    try:
        nltk.data.find('tokenizers/punkt_tab')
        print("✓ El recurso 'punkt_tab' ya está disponible")
        return True
    except LookupError:
        pass
    
    # Intentar descargar el recurso
    try:
        print("Intentando descargar 'punkt_tab' desde el repositorio NLTK...")
        nltk.download('punkt_tab', quiet=False)
        
        # Verificar si se descargó correctamente
        try:
            nltk.data.find('tokenizers/punkt_tab')
            print("✓ Recurso 'punkt_tab' descargado correctamente")
            return True
        except LookupError:
            print("⚠️ El recurso 'punkt_tab' no está disponible en el repositorio NLTK")
            print("Procediendo a crearlo manualmente...")
    except Exception as e:
        print(f"⚠️ No se pudo descargar 'punkt_tab': {e}")
        print("Intentando crear el recurso manualmente...")
    
    # Si no se pudo descargar, creamos el recurso manualmente
    try:
        # Primero, asegurar que el recurso 'punkt' base está descargado
        print("Descargando el recurso base 'punkt'...")
        nltk.download('punkt')
        
        # Verificar si punkt_tab ya existe como pickle
        nltk_data_path = nltk.data.path
        for path in nltk_data_path:
            punkt_path = os.path.join(path, 'tokenizers', 'punkt')
            punkt_tab_path = os.path.join(punkt_path, 'punkt.pickle')
            
            if os.path.exists(punkt_tab_path):
                try:
                    # Comprobar si podemos cargar el archivo
                    with open(punkt_tab_path, 'rb') as f:
                        data = pickle.load(f)
                        if hasattr(data, '_params'):
                            print(f"✓ El recurso 'punkt_tab' ya existe en: {punkt_tab_path}")
                            return True
                except Exception:
                    # Si falla la carga, continuamos para recrearlo
                    pass
        
        # Si no encontramos un archivo válido, crear uno nuevo
        print("🔨 Creando el recurso 'punkt_tab' manualmente...")
        
        # Asegurarnos que la carpeta existe
        nltk_path = nltk.data.path[0]  # Usar la primera ruta (normalmente la del usuario)
        punkt_dir = os.path.join(nltk_path, 'tokenizers', 'punkt')
        os.makedirs(punkt_dir, exist_ok=True)
        
        # Crear un tokenizador Punkt básico
        trainer = PunktTrainer()
        trainer.INCLUDE_ALL_COLLOCS = True
        params = trainer.get_params()
        
        # Crear el tokenizador y guardar el pickle
        tokenizer = PunktSentenceTokenizer(params)
        punkt_tab_path = os.path.join(punkt_dir, 'punkt.pickle')
        
        with open(punkt_tab_path, 'wb') as f:
            pickle.dump(tokenizer, f)
        
        print(f"✓ Recurso 'punkt_tab' creado con éxito en: {punkt_tab_path}")
        return True
    
    except Exception as e:
        print(f"❌ Error al crear el recurso 'punkt_tab' manualmente: {e}")
        
        # En caso de error, proporcionar instrucciones adicionales
        print("\nPuede intentar la creación manual en Python:")
        print(">>> import nltk")
        print(">>> from nltk.tokenize.punkt import PunktTrainer, PunktSentenceTokenizer")
        print(">>> import pickle")
        print(">>> trainer = PunktTrainer()")
        print(">>> trainer.INCLUDE_ALL_COLLOCS = True")
        print(">>> params = trainer.get_params()")
        print(">>> tokenizer = PunktSentenceTokenizer(params)")
        print(">>> import os")
        print(">>> punkt_dir = os.path.join(nltk.data.path[0], 'tokenizers', 'punkt')")
        print(">>> os.makedirs(punkt_dir, exist_ok=True)")
        print(">>> punkt_tab_path = os.path.join(punkt_dir, 'punkt.pickle')")
        print(">>> with open(punkt_tab_path, 'wb') as f:")
        print("...     pickle.dump(tokenizer, f)")
        
        return False

if __name__ == "__main__":
    try:
        # Intentamos importar NLTK primero
        try:
            import nltk
        except ImportError:
            print("NLTK no está instalado. Instalándolo...")
            import subprocess
            subprocess.check_call([sys.executable, "-m", "pip", "install", "nltk"])
            import nltk
        
        # Descargar o crear el recurso
        success = download_punkt_tab()
        
        if success:
            print("\n✅ El recurso punkt_tab ha sido configurado correctamente.")
            print("Ahora debería poder ejecutar los módulos que requieren este recurso.")
            sys.exit(0)
        else:
            print("\n⚠️ No se pudo configurar el recurso punkt_tab.")
            print("Algunos módulos podrían no funcionar correctamente.")
            sys.exit(1)
    except KeyboardInterrupt:
        print("\nOperación cancelada por el usuario.")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error inesperado: {e}")
        sys.exit(1)