"""
Funciones para el preprocesamiento de abstracts científicos.
Incluye tokenización, eliminación de stopwords, stemming y vectorización.
"""

import re
import os
import numpy as np
from typing import List, Tuple, Dict, Optional, Union, Any

# Importamos las utilidades comunes
from .utils import check_dependency_status, get_dependency_messages, ensure_package

# Obtener mensajes para dependencias
DEPENDENCY_MESSAGES = get_dependency_messages()
NLTK_INSTALL_MSG = DEPENDENCY_MESSAGES["nltk"]
SKLEARN_INSTALL_MSG = DEPENDENCY_MESSAGES["sklearn"]
NLTK_RESOURCES_MSG = "\n⚠️ Recursos de NLTK faltantes. Ejecute el script download_nltk_resources.py:"

# Comprobar dependencias generales
dependency_status = check_dependency_status()

# Estado específico para los recursos de NLTK
nltk_resources_available = False

# Importar NLTK y verificar recursos
if dependency_status["nltk_available"]:
    try:
        import nltk
        
        # Verificar recursos de NLTK
        resources_needed = {
            'tokenizers/punkt': 'punkt',
            'tokenizers/punkt_tab': 'punkt_tab',
            'corpora/stopwords': 'stopwords',
            'corpora/wordnet': 'wordnet'
        }
        
        missing_resources = []
        
        # Verificar cada recurso
        for resource_path, resource_name in resources_needed.items():
            try:
                nltk.data.find(resource_path)
            except LookupError:
                missing_resources.append(resource_name)
        
        if missing_resources:
            print(f"{NLTK_RESOURCES_MSG}")
            print("   python download_nltk_resources.py")
            print(f"   Recursos faltantes: {', '.join(missing_resources)}")
            
            # Intentar descargar automáticamente los recursos faltantes
            for resource in missing_resources:
                try:
                    print(f"   Intentando descargar '{resource}'...")
                    nltk.download(resource, quiet=True)
                    print(f"   ✓ '{resource}' descargado")
                except Exception:
                    print(f"   ❌ Error al descargar '{resource}'")
        
        # Verificar de nuevo si ahora tenemos los recursos
        try:
            from nltk.corpus import stopwords
            from nltk.tokenize import word_tokenize
            from nltk.stem import PorterStemmer
            nltk_resources_available = True
        except (ImportError, LookupError):
            print("   ❌ No se pudieron cargar todos los recursos de NLTK")
            nltk_resources_available = False
    except Exception as e:
        print(f"Error al inicializar NLTK: {e}")
        dependency_status["nltk_available"] = False

# Importar scikit-learn
if dependency_status["sklearn_available"]:
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
    except ImportError:
        dependency_status["sklearn_available"] = False
        print("Error al importar TfidfVectorizer de scikit-learn")

def basic_preprocess(text: str) -> str:
    """
    Realiza un preprocesamiento básico del texto sin dependencias externas.
    
    Args:
        text: Texto a preprocesar
        
    Returns:
        Texto preprocesado básicamente
    """
    text = text.lower()
    text = re.sub(REGEX_PUNCTUATION, '', text)  # Eliminar puntuación
    text = re.sub(REGEX_SPACES, ' ', text).strip()  # Normalizar espacios
    return text

def advanced_preprocess(text: str) -> str:
    """
    Realiza un preprocesamiento avanzado con NLTK (tokenización, stopwords, stemming).
    
    Args:
        text: Texto preprocesado básicamente
        
    Returns:
        Texto con preprocesamiento avanzado
    """
    try:
        # Tokenizar
        tokens = word_tokenize(text)
        
        # Eliminar stopwords
        stop_words = set(stopwords.words('english'))
        tokens = [w for w in tokens if w not in stop_words]
        
        # Stemming
        stemmer = PorterStemmer()
        tokens = [stemmer.stem(w) for w in tokens]
        
        # Reconstruir el texto
        return ' '.join(tokens)
    except Exception as e:
        print(f"⚠️ Error en el preprocesamiento avanzado: {e}")
        return text  # Devolver el texto original si falla

def preprocess_text(text: str) -> str:
    """
    Preprocesa un texto: normaliza, tokeniza, elimina stopwords y aplica stemming.
    
    Args:
        text: Texto a preprocesar
        
    Returns:
        Texto preprocesado
    """
    # Siempre aplicamos el preprocesamiento básico
    processed_text = basic_preprocess(text)
    
    # Si tenemos recursos NLTK, aplicamos el preprocesamiento avanzado
    if nltk_resources_available:
        # Eliminar números
        processed_text = re.sub(REGEX_NUMBERS, '', processed_text)
        
        # Aplicar preprocesamiento avanzado
        processed_text = advanced_preprocess(processed_text)
    
    return processed_text


# Constantes para expresiones regulares
REGEX_PUNCTUATION = r'[^\w\s]'
REGEX_NUMBERS = r'\d+'
REGEX_SPACES = r'\s+'

def create_simple_bow_vectors(preprocessed_texts: List[str]) -> np.ndarray:
    """
    Crea una representación simple de Bag-of-Words para los textos procesados.
    
    Args:
        preprocessed_texts: Lista de textos preprocesados
        
    Returns:
        Matriz de vectores BoW
    """
    # Crear vocabulario
    words = set()
    for text in preprocessed_texts:
        words.update(text.split())
    
    # Crear mapeo palabra -> índice
    word_to_idx = {word: i for i, word in enumerate(words)}
    
    # Crear matriz de características
    vectorized = np.zeros((len(preprocessed_texts), len(words)))
    
    # Rellenar matriz
    for i, text in enumerate(preprocessed_texts):
        for word in text.split():
            if word in word_to_idx:
                vectorized[i, word_to_idx[word]] += 1
    
    return vectorized

def create_tfidf_vectors(preprocessed_texts: List[str]) -> np.ndarray:
    """
    Crea vectores TF-IDF para los textos preprocesados.
    
    Args:
        preprocessed_texts: Lista de textos preprocesados
        
    Returns:
        Matriz de vectores TF-IDF
    """
    try:
        vectorizer = TfidfVectorizer(max_features=1000)
        vectorized = vectorizer.fit_transform(preprocessed_texts)
        return vectorized.toarray()
    except Exception as e:
        print(f"⚠️ Error al vectorizar con TF-IDF: {e}")
        return create_simple_bow_vectors(preprocessed_texts)

"""
Funciones para el preprocesamiento de abstracts científicos.
Incluye tokenización, eliminación de stopwords, stemming y vectorización.
"""

import re
import os
import numpy as np
from typing import List, Tuple, Dict, Optional, Union, Any

# Importamos las utilidades comunes
from .utils import check_dependency_status, get_dependency_messages, ensure_package

# Obtener mensajes para dependencias
DEPENDENCY_MESSAGES = get_dependency_messages()
NLTK_INSTALL_MSG = DEPENDENCY_MESSAGES["nltk"]
SKLEARN_INSTALL_MSG = DEPENDENCY_MESSAGES["sklearn"]
NLTK_RESOURCES_MSG = "\n⚠️ Recursos de NLTK faltantes. Ejecute el script download_nltk_resources.py:"

# Comprobar dependencias generales
dependency_status = check_dependency_status()

# Estado específico para los recursos de NLTK
nltk_resources_available = False

# Importar NLTK y verificar recursos
if dependency_status["nltk_available"]:
    try:
        import nltk
        
        # Verificar recursos de NLTK
        resources_needed = {
            'tokenizers/punkt': 'punkt',
            'tokenizers/punkt_tab': 'punkt_tab',
            'corpora/stopwords': 'stopwords',
            'corpora/wordnet': 'wordnet'
        }
        
        missing_resources = []
        
        # Verificar cada recurso
        for resource_path, resource_name in resources_needed.items():
            try:
                nltk.data.find(resource_path)
            except LookupError:
                missing_resources.append(resource_name)
        
        if missing_resources:
            print(f"{NLTK_RESOURCES_MSG}")
            print("   python download_nltk_resources.py")
            print(f"   Recursos faltantes: {', '.join(missing_resources)}")
            
            # Intentar descargar automáticamente los recursos faltantes
            for resource in missing_resources:
                try:
                    print(f"   Intentando descargar '{resource}'...")
                    nltk.download(resource, quiet=True)
                    print(f"   ✓ '{resource}' descargado")
                except Exception:
                    print(f"   ❌ Error al descargar '{resource}'")
        
        # Verificar de nuevo si ahora tenemos los recursos
        try:
            from nltk.corpus import stopwords
            from nltk.tokenize import word_tokenize
            from nltk.stem import PorterStemmer
            nltk_resources_available = True
        except (ImportError, LookupError):
            print("   ❌ No se pudieron cargar todos los recursos de NLTK")
            nltk_resources_available = False
    except Exception as e:
        print(f"Error al inicializar NLTK: {e}")
        dependency_status["nltk_available"] = False

# Importar scikit-learn
if dependency_status["sklearn_available"]:
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
    except ImportError:
        dependency_status["sklearn_available"] = False
        print("Error al importar TfidfVectorizer de scikit-learn")

def basic_preprocess(text: str) -> str:
    """
    Realiza un preprocesamiento básico del texto sin dependencias externas.
    
    Args:
        text: Texto a preprocesar
        
    Returns:
        Texto preprocesado básicamente
    """
    text = text.lower()
    text = re.sub(REGEX_PUNCTUATION, '', text)  # Eliminar puntuación
    text = re.sub(REGEX_SPACES, ' ', text).strip()  # Normalizar espacios
    return text

def advanced_preprocess(text: str) -> str:
    """
    Realiza un preprocesamiento avanzado con NLTK (tokenización, stopwords, stemming).
    
    Args:
        text: Texto preprocesado básicamente
        
    Returns:
        Texto con preprocesamiento avanzado
    """
    try:
        # Tokenizar
        tokens = word_tokenize(text)
        
        # Eliminar stopwords
        stop_words = set(stopwords.words('english'))
        tokens = [w for w in tokens if w not in stop_words]
        
        # Stemming
        stemmer = PorterStemmer()
        tokens = [stemmer.stem(w) for w in tokens]
        
        # Reconstruir el texto
        return ' '.join(tokens)
    except Exception as e:
        print(f"⚠️ Error en el preprocesamiento avanzado: {e}")
        return text  # Devolver el texto original si falla

def preprocess_text(text: str) -> str:
    """
    Preprocesa un texto: normaliza, tokeniza, elimina stopwords y aplica stemming.
    
    Args:
        text: Texto a preprocesar
        
    Returns:
        Texto preprocesado
    """
    # Siempre aplicamos el preprocesamiento básico
    processed_text = basic_preprocess(text)
    
    # Si tenemos recursos NLTK, aplicamos el preprocesamiento avanzado
    if nltk_resources_available:
        # Eliminar números
        processed_text = re.sub(REGEX_NUMBERS, '', processed_text)
        
        # Aplicar preprocesamiento avanzado
        processed_text = advanced_preprocess(processed_text)
    
    return processed_text


# Constantes para expresiones regulares
REGEX_PUNCTUATION = r'[^\w\s]'
REGEX_NUMBERS = r'\d+'
REGEX_SPACES = r'\s+'

def create_simple_bow_vectors(preprocessed_texts: List[str]) -> np.ndarray:
    """
    Crea una representación simple de Bag-of-Words para los textos procesados.
    
    Args:
        preprocessed_texts: Lista de textos preprocesados
        
    Returns:
        Matriz de vectores BoW
    """
    # Crear vocabulario
    words = set()
    for text in preprocessed_texts:
        words.update(text.split())
    
    # Crear mapeo palabra -> índice
    word_to_idx = {word: i for i, word in enumerate(words)}
    
    # Crear matriz de características
    vectorized = np.zeros((len(preprocessed_texts), len(words)))
    
    # Rellenar matriz
    for i, text in enumerate(preprocessed_texts):
        for word in text.split():
            if word in word_to_idx:
                vectorized[i, word_to_idx[word]] += 1
    
    return vectorized

def create_tfidf_vectors(preprocessed_texts: List[str]) -> np.ndarray:
    """
    Crea vectores TF-IDF para los textos preprocesados.
    
    Args:
        preprocessed_texts: Lista de textos preprocesados
        
    Returns:
        Matriz de vectores TF-IDF
    """
    try:
        vectorizer = TfidfVectorizer(max_features=1000)
        vectorized = vectorizer.fit_transform(preprocessed_texts)
        return vectorized.toarray()
    except Exception as e:
        print(f"⚠️ Error al vectorizar con TF-IDF: {e}")
        return create_simple_bow_vectors(preprocessed_texts)

def preprocess_abstracts(abstracts: List[str]) -> Tuple[List[str], np.ndarray]:
    """
    Preprocesa una lista de abstracts y los convierte a vectores TF-IDF.
    
    Args:
        abstracts: Lista de abstracts a preprocesar
        
    Returns:
        Tuple con la lista de abstracts preprocesados y la matriz de vectores TF-IDF
    """
    print("Preprocesando abstracts...")
    
    # Preprocesar cada abstract
    preprocessed = [preprocess_text(abstract) for abstract in abstracts]
    
    # Vectorizar según la disponibilidad de scikit-learn
    if not dependency_status["sklearn_available"]:
        print("⚠️ scikit-learn no está disponible. Usando vectorización simple.")
        vectorized = create_simple_bow_vectors(preprocessed)
    else:
        print("Vectorizando con TF-IDF...")
        vectorized = create_tfidf_vectors(preprocessed)
    
    return preprocessed, vectorized