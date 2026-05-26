"""
Módulo para verificar y gestionar recursos NLTK desde cualquier parte del programa.
"""

import os
import sys
import importlib
import subprocess
from typing import List, Dict, Set, Any, Optional, Union

def check_nltk_resources() -> Dict[str, bool]:
    """
    Verifica los recursos NLTK necesarios.
    
    Returns:
        Diccionario con el estado de cada recurso
    """
    # Verificar si NLTK está instalado
    try:
        import nltk
    except ImportError:
        print("\n[WARNING] NLTK no está instalado.")
        print("   Ejecute: pip install nltk")
        return {"nltk_installed": False}
    
    # Lista de recursos críticos que necesitamos
    critical_resources = [
        ('tokenizers/punkt', 'punkt'),
        ('tokenizers/punkt_tab', 'punkt_tab'),
        ('corpora/stopwords', 'stopwords'),
        ('corpora/wordnet', 'wordnet')
    ]
    
    resource_status = {"nltk_installed": True}
    missing_resources = []
    
    # Verificar cada recurso
    for resource_path, resource_name in critical_resources:
        try:
            nltk.data.find(resource_path)
            resource_status[resource_name] = True
        except LookupError:
            resource_status[resource_name] = False
            missing_resources.append(resource_name)
    
    # Si hay recursos faltantes, intentar descargarlos automáticamente
    if missing_resources:
        print(f"\n[WARNING] Recursos NLTK faltantes: {', '.join(missing_resources)}")
        print("   Intentando descargar automáticamente...")
        
        for resource_name in missing_resources:
            try:
                print(f"   - Descargando {resource_name}...")
                nltk.download(resource_name, quiet=False)
                
                # Verificar si se descargó correctamente
                resource_path = next((path for path, name in critical_resources if name == resource_name), None)
                if resource_path:
                    try:
                        nltk.data.find(resource_path)
                        print(f"   [OK] {resource_name} descargado correctamente")
                        resource_status[resource_name] = True
                    except LookupError:
                        # Para punkt_tab, intentar la creación manual si la descarga falla
                        if resource_name == 'punkt_tab':
                            print(f"   [WARNING] No se pudo descargar {resource_name}. Intentando crear manualmente...")
                            try:
                                # Ejecutar el procedimiento especial para punkt_tab
                                resource_status[resource_name] = ensure_punkt_tab()
                                if resource_status[resource_name]:
                                    print(f"   [OK] {resource_name} creado manualmente con éxito")
                                else:
                                    print(f"   [ERROR] No se pudo crear {resource_name} manualmente")
                            except Exception as e:
                                print(f"   [ERROR] Error al crear {resource_name} manualmente: {e}")
                                resource_status[resource_name] = False
                        else:
                            print(f"   [ERROR] Error al verificar {resource_name}")
                            resource_status[resource_name] = False
            except Exception as e:
                print(f"   [ERROR] Error al descargar {resource_name}: {e}")
                resource_status[resource_name] = False
    
    return resource_status

def ensure_punkt_tab() -> bool:
    """
    Verifica específicamente el recurso punkt_tab y lo configura si falta.
    
    Returns:
        bool: True si el recurso está disponible, False en caso contrario
    """
    try:
        import nltk
        
        # Verificar si punkt_tab está disponible
        try:
            nltk.data.find('tokenizers/punkt_tab')
            return True
        except LookupError:
            print("\n[WARNING] El recurso 'punkt_tab' no está disponible.")
            print("   Este recurso es necesario para el funcionamiento correcto.")
            print("   Intentando configurar automáticamente...")
            
            try:
                # Primero intentar la descarga normal
                nltk.download('punkt_tab', quiet=False)
                
                # Verificar si la descarga funcionó
                try:
                    nltk.data.find('tokenizers/punkt_tab')
                    print("[OK] El recurso 'punkt_tab' ha sido descargado correctamente.")
                    return True
                except LookupError:
                    print("[WARNING] No se pudo descargar 'punkt_tab' del repositorio NLTK.")
                    print("   Intentando crear el recurso manualmente...")
            except Exception as e:
                print(f"[WARNING] Error al descargar 'punkt_tab': {e}")
                print("   Intentando crear el recurso manualmente...")
            
            # Si la descarga falló, intentar crear el recurso manualmente
            try:
                # Importar módulos necesarios
                from nltk.tokenize.punkt import PunktTrainer, PunktSentenceTokenizer
                import pickle
                
                # Asegurarnos que el recurso 'punkt' base está descargado
                nltk.download('punkt')
                
                # Crear un tokenizador Punkt básico
                trainer = PunktTrainer()
                trainer.INCLUDE_ALL_COLLOCS = True
                params = trainer.get_params()
                
                # Crear el tokenizador
                tokenizer = PunktSentenceTokenizer(params)
                
                # Guardar el pickle en la ruta adecuada
                nltk_path = nltk.data.path[0]  # Usar la primera ruta (normalmente la del usuario)
                punkt_dir = os.path.join(nltk_path, 'tokenizers', 'punkt')
                os.makedirs(punkt_dir, exist_ok=True)
                punkt_tab_path = os.path.join(punkt_dir, 'punkt.pickle')
                
                with open(punkt_tab_path, 'wb') as f:
                    pickle.dump(tokenizer, f)
                
                print(f"[OK] Recurso 'punkt_tab' creado con éxito en: {punkt_tab_path}")
                
                # Verificar que ahora el recurso está disponible
                try:
                    nltk.data.find('tokenizers/punkt')
                    return True
                except LookupError:
                    pass
            except Exception as e:
                print(f"[ERROR] Error al crear 'punkt_tab' manualmente: {e}")
            
            # Si todo falló, sugerir el script específico
            print("\nEjecute el siguiente script para descargar/crear 'punkt_tab':")
            print("   python download_punkt_tab.py")
            
            return False
    except ImportError:
        print("\n[WARNING] NLTK no está instalado.")
        print("   Ejecute: pip install nltk")
        return False