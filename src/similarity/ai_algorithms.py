"""
Implementación de algoritmos de similitud textual basados en IA:
1. Similitud con Word Embeddings (Word2Vec)
2. Similitud con Sentence Transformers (BERT)

Cada algoritmo incluye explicación detallada de su funcionamiento.
"""

import numpy as np
from typing import List, Dict, Tuple
import os
import time
from sklearn.metrics.pairwise import cosine_similarity

# Para manejo de dependencias
import subprocess
import sys
import importlib

# Función auxiliar para instalar dependencias
def ensure_package(package_name):
    try:
        importlib.import_module(package_name)
    except ImportError:
        print(f"Instalando dependencia: {package_name}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package_name])

# Instalar dependencias necesarias
ensure_package('gensim')
ensure_package('sentence_transformers')

# Importar después de asegurar que están instaladas
from gensim.models import Word2Vec, KeyedVectors
import gensim.downloader as gensim_downloader
from sentence_transformers import SentenceTransformer

# Normalización y tokenización
from .classic_algorithms import normalize_text, tokenize_text

# 1. SIMILITUD CON WORD EMBEDDINGS (WORD2VEC)
class Word2VecSimilarity:
    """
    Clase para calcular similitud textual usando Word2Vec.
    """
    def __init__(self):
        """
        Inicializa el modelo Word2Vec.
        Descarga un modelo pre-entrenado si no está disponible.
        """
        self.model_name = 'glove-wiki-gigaword-300'
        self.model = None
        self.model_loaded = False
        
    def load_model(self):
        """Carga el modelo de Word2Vec."""
        if not self.model_loaded:
            print(f"Cargando modelo de embeddings: {self.model_name}")
            print("Este proceso puede tardar unos minutos la primera vez...")
            
            try:
                # Intentar cargar el modelo pre-entrenado
                self.model = gensim_downloader.load(self.model_name)
                self.model_loaded = True
                print("Modelo cargado correctamente.")
            except Exception as e:
                print(f"Error al cargar el modelo: {e}")
    
    def get_text_vector(self, text: str) -> np.ndarray:
        """
        Obtiene el vector de representación para un texto.
        
        El vector se calcula como el promedio de los vectores de cada palabra
        en el texto que existe en el modelo.
        
        Args:
            text: Texto a vectorizar
            
        Returns:
            Vector de representación del texto (promedio de palabras)
        """
        if not self.model_loaded:
            self.load_model()
        
        # Tokenizar el texto
        tokens = tokenize_text(text)
        
        # Filtrar tokens que existen en el modelo
        valid_tokens = [word for word in tokens if word in self.model]
        
        if not valid_tokens:
            # Si no hay palabras válidas, devolver vector de ceros
            return np.zeros(self.model.vector_size)
        
        # Calcular el promedio de los vectores de palabras
        vectors = [self.model[word] for word in valid_tokens]
        return np.mean(vectors, axis=0)
    
    def calculate_similarity(self, text1: str, text2: str) -> Tuple[float, np.ndarray, np.ndarray, List[str]]:
        """
        Calcula la similitud entre dos textos usando Word2Vec.
        
        Proceso:
        1. Se obtiene el vector de representación para cada texto
        2. Se calcula la similitud del coseno entre ambos vectores
        
        Args:
            text1: Primer texto
            text2: Segundo texto
            
        Returns:
            Tuple con (similitud, vector_texto1, vector_texto2, palabras_reconocidas)
        """
        # Obtener vectores de representación
        vector1 = self.get_text_vector(text1)
        vector2 = self.get_text_vector(text2)
        
        # Palabras reconocidas por el modelo
        tokens1 = tokenize_text(text1)
        tokens2 = tokenize_text(text2)
        
        recognized_words = {
            'text1': [word for word in tokens1 if word in self.model],
            'text2': [word for word in tokens2 if word in self.model]
        }
        
        # Calcular similitud del coseno
        similarity = cosine_similarity([vector1], [vector2])[0][0]
        
        return similarity, vector1, vector2, recognized_words
    
    def explain_similarity(self, text1: str, text2: str) -> dict:
        """
        Genera una explicación detallada de la similitud con Word2Vec para los textos dados.
        
        Returns:
            Diccionario con la explicación, vectores, valores y pasos.
        """
        # Calcular similitud
        similarity, vector1, vector2, recognized_words = self.calculate_similarity(text1, text2)
        
        # Calcular producto escalar y magnitudes
        dot_product = np.dot(vector1, vector2)
        magnitude1 = np.linalg.norm(vector1)
        magnitude2 = np.linalg.norm(vector2)
        
        # Muestra las primeras dimensiones de los vectores (son muy grandes)
        vector_preview_size = 10
        
        explanation = {
            'algorithm': 'Similitud con Word Embeddings (Word2Vec/GloVe)',
            'description': """
            Este método utiliza embeddings de palabras (Word2Vec/GloVe) para representar cada palabra
            como un vector denso en un espacio semántico de alta dimensionalidad (300 dimensiones).
            
            El proceso consiste en:
            1. Tokenizar cada texto en palabras individuales
            2. Obtener el vector de embedding para cada palabra reconocida por el modelo
            3. Calcular el vector promedio para cada texto (centroide)
            4. Calcular la similitud del coseno entre los dos vectores resultantes
            
            Los embeddings capturan relaciones semánticas entre palabras, de modo que
            palabras con significados similares tendrán vectores similares.
            """,
            'model': {
                'name': self.model_name,
                'type': 'Word Embeddings (GloVe)',
                'dimensions': len(vector1),
                'vocabulary_size': len(self.model.key_to_index) if self.model_loaded else "Modelo no cargado"
            },
            'text1': text1,
            'text2': text2,
            'recognized_words': recognized_words,
            'vector1_preview': vector1[:vector_preview_size].tolist(),
            'vector2_preview': vector2[:vector_preview_size].tolist(),
            'dot_product': dot_product,
            'magnitude1': magnitude1,
            'magnitude2': magnitude2,
            'similarity': similarity,
            'computation': f"Similitud del coseno = {dot_product:.4f} / ({magnitude1:.4f} * {magnitude2:.4f}) = {similarity:.4f}"
        }
        
        return explanation

# 2. SIMILITUD CON SENTENCE TRANSFORMERS (BERT)
class SentenceTransformerSimilarity:
    """
    Clase para calcular similitud textual usando modelos de Sentence Transformers (BERT).
    """
    def __init__(self):
        """
        Inicializa el modelo de Sentence Transformers.
        """
        self.model_name = 'paraphrase-MiniLM-L6-v2'  # Modelo más ligero y rápido
        self.model = None
        self.model_loaded = False
    
    def load_model(self):
        """Carga el modelo de Sentence Transformers."""
        if not self.model_loaded:
            print(f"Cargando modelo Sentence Transformer: {self.model_name}")
            print("Este proceso puede tardar unos minutos la primera vez...")
            
            try:
                # Cargar el modelo
                self.model = SentenceTransformer(self.model_name)
                self.model_loaded = True
                print("Modelo cargado correctamente.")
            except Exception as e:
                print(f"Error al cargar el modelo: {e}")
    
    def get_sentence_embedding(self, text: str) -> np.ndarray:
        """
        Obtiene el embedding para una frase completa.
        
        Args:
            text: Texto a convertir en embedding
            
        Returns:
            Vector de embedding de la frase
        """
        if not self.model_loaded:
            self.load_model()
        
        # Normalizar texto para consistencia
        text = normalize_text(text)
        
        # Obtener embedding
        embedding = self.model.encode([text])[0]
        
        return embedding
    
    def calculate_similarity(self, text1: str, text2: str) -> Tuple[float, np.ndarray, np.ndarray]:
        """
        Calcula la similitud entre dos textos usando Sentence Transformers.
        
        Proceso:
        1. Se obtiene el embedding para cada texto completo
        2. Se calcula la similitud del coseno entre ambos embeddings
        
        Args:
            text1: Primer texto
            text2: Segundo texto
            
        Returns:
            Tuple con (similitud, embedding_texto1, embedding_texto2)
        """
        # Obtener embeddings
        embedding1 = self.get_sentence_embedding(text1)
        embedding2 = self.get_sentence_embedding(text2)
        
        # Calcular similitud del coseno
        similarity = cosine_similarity([embedding1], [embedding2])[0][0]
        
        return similarity, embedding1, embedding2
    
    def explain_similarity(self, text1: str, text2: str) -> dict:
        """
        Genera una explicación detallada de la similitud con Sentence Transformers para los textos dados.
        
        Returns:
            Diccionario con la explicación, embeddings, valores y pasos.
        """
        # Calcular similitud
        similarity, embedding1, embedding2 = self.calculate_similarity(text1, text2)
        
        # Calcular producto escalar y magnitudes
        dot_product = np.dot(embedding1, embedding2)
        magnitude1 = np.linalg.norm(embedding1)
        magnitude2 = np.linalg.norm(embedding2)
        
        # Muestra las primeras dimensiones de los embeddings (son muy grandes)
        embedding_preview_size = 10
        
        explanation = {
            'algorithm': 'Similitud con Transformers (BERT)',
            'description': """
            Este método utiliza modelos de lenguaje basados en transformers (como BERT) para generar
            representaciones vectoriales contextuales de textos completos.
            
            A diferencia de Word2Vec, que genera vectores estáticos para cada palabra:
            1. Los modelos transformer consideran el contexto completo de cada palabra en la frase
            2. Capturan mejor la semántica y el significado a nivel de frase o documento
            3. Son capaces de entender matices, polisemia y relaciones más complejas
            
            El proceso consiste en:
            1. Pasar el texto completo a través del modelo transformer pre-entrenado
            2. Obtener un vector de embedding de alta dimensionalidad para cada texto
            3. Calcular la similitud del coseno entre los dos vectores
            """,
            'model': {
                'name': self.model_name,
                'type': 'Sentence Transformer (basado en BERT)',
                'dimensions': len(embedding1)
            },
            'text1': text1,
            'text2': text2,
            'embedding1_preview': embedding1[:embedding_preview_size].tolist(),
            'embedding2_preview': embedding2[:embedding_preview_size].tolist(),
            'dot_product': dot_product,
            'magnitude1': magnitude1,
            'magnitude2': magnitude2,
            'similarity': similarity,
            'computation': f"Similitud del coseno = {dot_product:.4f} / ({magnitude1:.4f} * {magnitude2:.4f}) = {similarity:.4f}"
        }
        
        return explanation
