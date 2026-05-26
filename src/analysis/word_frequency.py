"""
Módulo para análisis de frecuencia de palabras en abstracts.
"""

import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.collocations import BigramAssocMeasures, BigramCollocationFinder
from collections import Counter
from typing import List, Dict, Tuple, Set, Any
import matplotlib.pyplot as plt
import seaborn as sns

# Asegurar que los recursos de NLTK estén disponibles
print("Verificando recursos de NLTK necesarios...")

# Intentar cargar stopwords (usualmente esto funciona bien)
try:
    nltk.data.find('corpora/stopwords')
    print("[OK] Recurso NLTK 'stopwords' disponible")
except LookupError:
    print("Descargando recurso 'stopwords'...")
    nltk.download('stopwords', quiet=True)

# Intentar cargar wordnet para lematización
try:
    nltk.data.find('corpora/wordnet')
    print("[OK] Recurso NLTK 'wordnet' disponible")
except LookupError:
    print("Descargando recurso 'wordnet'...")
    nltk.download('wordnet', quiet=True)

# Preparar stopwords en inglés
try:
    english_stopwords = set(stopwords.words('english'))
    print("[OK] Stopwords en inglés cargadas correctamente")
except:
    print("[WARNING] No se pudieron cargar las stopwords. Usando un conjunto predefinido.")
    # Lista predefinida de stopwords comunes en inglés como respaldo
    english_stopwords = {
        'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', 'your', 
        'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', 
        'her', 'hers', 'herself', 'it', 'its', 'itself', 'they', 'them', 'their', 
        'theirs', 'themselves', 'what', 'which', 'who', 'whom', 'this', 'that', 
        'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 
        'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing', 'a', 'an', 
        'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until', 'while', 'of', 
        'at', 'by', 'for', 'with', 'about', 'against', 'between', 'into', 'through', 
        'during', 'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down', 
        'in', 'out', 'on', 'off', 'over', 'under', 'again', 'further', 'then', 
        'once', 'here', 'there', 'when', 'where', 'why', 'how', 'all', 'any', 
        'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 
        'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 
        't', 'can', 'will', 'just', 'don', 'should', 'now'
    }

class WordFrequencyAnalyzer:
    """
    Clase para analizar la frecuencia de palabras en abstracts de artículos.
    """
    
    def __init__(self):
        """Inicializa el analizador de frecuencia de palabras."""
        try:
            self.lemmatizer = WordNetLemmatizer()
        except:
            self.lemmatizer = None
            print("⚠️ No se pudo inicializar el lematizador.")
            
        self.stop_words = english_stopwords
        # Añadir palabras adicionales que queremos filtrar
        self.stop_words.update(['using', 'used', 'use', 'also', 'may', 'however', 'paper', 'research', 'study'])
    
    def simple_tokenize(self, text: str) -> List[str]:
        """
        Tokeniza el texto de manera simple usando expresiones regulares.
        Esta es una alternativa al word_tokenize de NLTK que no requiere recursos adicionales.
        """
        # Primero, normalizar espacios y puntuación
        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Dividir por espacios para obtener tokens
        tokens = text.split(' ')
        
        # Eliminar tokens vacíos
        tokens = [token for token in tokens if token]
        
        return tokens
        
    def preprocess_text(self, text: str) -> List[str]:
        """
        Preprocesa el texto para análisis: normaliza, tokeniza, elimina stopwords y lematiza.
        
        Args:
            text: El texto a preprocesar (abstract)
            
        Returns:
            Lista de tokens procesados
        """
        if not isinstance(text, str):
            return []
            
        # Convertir a minúsculas
        text = text.lower()
        
        # Tokenizar usando el método simple en lugar de nltk.word_tokenize
        tokens = self.simple_tokenize(text)
        
        # Eliminar stopwords y palabras cortas (menos de 3 caracteres)
        filtered_tokens = [word for word in tokens 
                          if word not in self.stop_words and len(word) > 2]
        
        # Lematizar si es posible
        if self.lemmatizer:
            lemmatized = [self.lemmatizer.lemmatize(word) for word in filtered_tokens]
            return lemmatized
        else:
            return filtered_tokens
    
    def calculate_word_frequencies(self, abstracts: List[str]) -> Dict[str, int]:
        """
        Calcula la frecuencia de palabras en una lista de abstracts.
        
        Args:
            abstracts: Lista de abstracts
            
        Returns:
            Diccionario con palabras y sus frecuencias
        """
        all_tokens = []
        
        for abstract in abstracts:
            tokens = self.preprocess_text(abstract)
            all_tokens.extend(tokens)
        
        # Contar frecuencias
        word_freq = Counter(all_tokens)
        
        return dict(word_freq)
    
    def find_frequency_for_category(self, abstracts: List[str], 
                                   category_words: List[str]) -> Dict[str, int]:
        """
        Busca la frecuencia de aparición de palabras de una categoría en abstracts.
        
        Args:
            abstracts: Lista de abstracts
            category_words: Lista de palabras de la categoría
            
        Returns:
            Diccionario con palabras de la categoría y sus frecuencias
        """
        # Preprocesar palabras de la categoría
        processed_category_words = []
        for word in category_words:
            # Si la palabra tiene espacios, es una frase
            if ' ' in word:
                # Convertir a minúsculas y filtrar stopwords
                phrase_tokens = [token.lower() for token in word.split() 
                               if token.lower() not in self.stop_words]
                if phrase_tokens:  # Si quedan tokens después de filtrar
                    processed_category_words.append(' '.join(phrase_tokens))
            else:
                # Para palabras simples, solo lematizar
                lemma = self.lemmatizer.lemmatize(word.lower())
                processed_category_words.append(lemma)
        
        # Crear un conjunto para búsqueda más eficiente
        category_set = set(processed_category_words)
        
        # Preparar diccionario para contar frecuencias
        word_frequencies = {word: 0 for word in category_words}
        
        # Procesar cada abstract
        for abstract in abstracts:
            if not isinstance(abstract, str):
                continue
                
            abstract_lower = abstract.lower()
            
            # Buscar palabras simples
            for original_word, processed_word in zip(category_words, processed_category_words):
                # Si es una palabra simple
                if ' ' not in processed_word:
                    # Buscar la palabra como token independiente
                    pattern = r'\b' + re.escape(processed_word) + r'\b'
                    matches = re.findall(pattern, abstract_lower)
                    word_frequencies[original_word] += len(matches)
                else:
                    # Para frases, buscar la frase completa
                    if processed_word in abstract_lower:
                        word_frequencies[original_word] += abstract_lower.count(processed_word)
        
        return word_frequencies
    
    def extract_associated_words(self, abstracts: List[str], 
                               category_words: List[str], 
                               top_n: int = 15,
                               methods: List[str] = None) -> Dict[str, List[Tuple[str, float]]]:
        """
        Extrae palabras asociadas a una categoría mediante múltiples métodos.
        
        Args:
            abstracts: Lista de abstracts
            category_words: Lista de palabras de la categoría
            top_n: Número máximo de palabras asociadas a retornar
            methods: Lista de métodos a usar ('tfidf', 'bigram', 'word2vec')
            
        Returns:
            Diccionario con métodos y sus palabras asociadas junto con puntuaciones
        """
        if methods is None:
            methods = ['tfidf', 'bigram', 'word2vec']
            
        results = {}
        
        # Pre-procesar todos los abstracts
        processed_abstracts = []
        for abstract in abstracts:
            if isinstance(abstract, str):
                processed_abstracts.append(self.preprocess_text(abstract))
            else:
                processed_abstracts.append([])
        
        # Conjunto de palabras de categoría preprocesadas
        processed_category_words = set()
        for word in category_words:
            if ' ' in word:  # Es una frase
                for part in word.lower().split():
                    if part not in self.stop_words:
                        processed_category_words.add(self.lemmatizer.lemmatize(part))
            else:
                processed_category_words.add(self.lemmatizer.lemmatize(word.lower()))
        
        # 1. TF-IDF para encontrar palabras relevantes
        if 'tfidf' in methods:
            from sklearn.feature_extraction.text import TfidfVectorizer
            
            # Reconstruir textos para TF-IDF
            processed_texts = [' '.join(tokens) for tokens in processed_abstracts]
            
            # Crear vectorizador TF-IDF
            vectorizer = TfidfVectorizer(max_features=100)
            tfidf_matrix = vectorizer.fit_transform(processed_texts)
            
            # Obtener palabras con mayor puntuación TF-IDF
            feature_names = vectorizer.get_feature_names_out()
            tfidf_scores = []
            
            # Calcular suma de puntuaciones TF-IDF para cada palabra
            tfidf_sums = tfidf_matrix.sum(axis=0).A1
            
            # Asociar palabras con sus puntuaciones
            word_scores = [(word, score) for word, score in zip(feature_names, tfidf_sums)
                         if word not in processed_category_words]
            
            # Ordenar por puntuación y tomar las top_n
            word_scores.sort(key=lambda x: x[1], reverse=True)
            results['tfidf'] = word_scores[:top_n]
        
        # 2. Análisis de bigramas para encontrar asociaciones
        if 'bigram' in methods:
            # Juntar todos los tokens
            all_tokens = [token for abstract_tokens in processed_abstracts for token in abstract_tokens]
            
            # Encontrar bigramas significativos
            bigram_measures = BigramAssocMeasures()
            finder = BigramCollocationFinder.from_words(all_tokens)
            
            # Filtrar bigramas raros
            finder.apply_freq_filter(3)
            
            # Obtener mejores bigramas según puntuación PMI
            bigrams = finder.score_ngrams(bigram_measures.pmi)
            
            # Filtrar bigramas que contienen palabras de la categoría
            associated_bigrams = []
            for bigram, score in bigrams:
                w1, w2 = bigram
                # Si una palabra del bigrama está en la categoría y la otra no
                if (w1 in processed_category_words and w2 not in processed_category_words):
                    associated_bigrams.append((w2, score))
                elif (w2 in processed_category_words and w1 not in processed_category_words):
                    associated_bigrams.append((w1, score))
            
            # Ordenar y tomar los top_n
            associated_bigrams.sort(key=lambda x: x[1], reverse=True)
            results['bigram'] = associated_bigrams[:top_n]
        
        # 3. Word embeddings (Word2Vec) para similitud semántica
        if 'word2vec' in methods:
            try:
                from gensim.models import KeyedVectors
                import gensim.downloader as gensim_downloader
                
                print("Cargando modelo de Word2Vec (puede tardar unos minutos la primera vez)...")
                
                try:
                    # Intentar cargar un modelo pre-entrenado más pequeño
                    model = gensim_downloader.load('glove-wiki-gigaword-100')
                    
                    # Crear conjunto de todas las palabras en los abstracts
                    abstract_vocab = set()
                    for tokens in processed_abstracts:
                        abstract_vocab.update(tokens)
                    
                    # Filtrar palabras que no están en el vocabulario del modelo
                    model_vocab = set(model.key_to_index.keys())
                    common_vocab = abstract_vocab.intersection(model_vocab)
                    
                    # Palabras de categoría que están en el modelo
                    category_in_model = processed_category_words.intersection(model_vocab)
                    
                    if category_in_model:
                        # Calcular similitud promedio con palabras de la categoría
                        word_similarities = []
                        
                        for word in common_vocab:
                            if word not in processed_category_words:
                                # Calcular similitud promedio con cada palabra de la categoría
                                similarities = []
                                for cat_word in category_in_model:
                                    try:
                                        sim = model.similarity(word, cat_word)
                                        similarities.append(sim)
                                    except:
                                        pass
                                
                                if similarities:
                                    # Usar la similitud promedio
                                    avg_sim = sum(similarities) / len(similarities)
                                    word_similarities.append((word, avg_sim))
                        
                        # Ordenar por similitud y tomar top_n
                        word_similarities.sort(key=lambda x: x[1], reverse=True)
                        results['word2vec'] = word_similarities[:top_n]
                    else:
                        print("No hay palabras de categoría en el vocabulario del modelo.")
                        results['word2vec'] = []
                        
                except Exception as e:
                    print(f"Error al cargar o usar el modelo Word2Vec: {e}")
                    results['word2vec'] = []
            except ImportError:
                print("Gensim no está instalado. Saltando análisis Word2Vec.")
                results['word2vec'] = []
        
        return results
    
    def evaluate_precision(self, associated_words: List[str], 
                          category_words: List[str],
                          evaluation_method: str = 'word2vec') -> float:
        """
        Evalúa la precisión de las palabras asociadas encontradas.
        
        Args:
            associated_words: Lista de palabras asociadas encontradas
            category_words: Lista de palabras de la categoría original
            evaluation_method: Método para evaluar la precisión ('word2vec' o 'jaccard')
            
        Returns:
            Puntuación de precisión entre 0 y 1
        """
        if evaluation_method == 'word2vec':
            try:
                from gensim.models import KeyedVectors
                import gensim.downloader as gensim_downloader
                
                # Intentar cargar un modelo pre-entrenado
                try:
                    model = gensim_downloader.load('glove-wiki-gigaword-100')
                    
                    # Preprocesar palabras
                    processed_category = []
                    for word in category_words:
                        if ' ' in word:  # Es una frase
                            for part in word.lower().split():
                                if part not in self.stop_words:
                                    processed_category.append(self.lemmatizer.lemmatize(part))
                        else:
                            processed_category.append(self.lemmatizer.lemmatize(word.lower()))
                    
                    processed_associated = [self.lemmatizer.lemmatize(word.lower()) 
                                          for word in associated_words]
                    
                    # Filtrar palabras que no están en el modelo
                    model_vocab = set(model.key_to_index.keys())
                    category_in_model = [w for w in processed_category if w in model_vocab]
                    associated_in_model = [w for w in processed_associated if w in model_vocab]
                    
                    if not category_in_model or not associated_in_model:
                        print("No hay suficientes palabras en el vocabulario del modelo.")
                        return 0.0
                    
                    # Calcular similitud promedio
                    total_sim = 0.0
                    count = 0
                    
                    for assoc_word in associated_in_model:
                        for cat_word in category_in_model:
                            try:
                                sim = model.similarity(assoc_word, cat_word)
                                total_sim += sim
                                count += 1
                            except:
                                pass
                    
                    if count > 0:
                        return total_sim / count
                    else:
                        return 0.0
                        
                except Exception as e:
                    print(f"Error al evaluar con Word2Vec: {e}")
                    return 0.0
                    
            except ImportError:
                print("Gensim no está instalado. Usando Jaccard en su lugar.")
                evaluation_method = 'jaccard'
        
        if evaluation_method == 'jaccard':
            # Método alternativo: índice de Jaccard basado en caracteres compartidos
            category_chars = set(''.join(category_words))
            associated_chars = set(''.join(associated_words))
            
            intersection = len(category_chars.intersection(associated_chars))
            union = len(category_chars.union(associated_chars))
            
            if union > 0:
                return intersection / union
            else:
                return 0.0
    
    def plot_category_frequencies(self, frequencies: Dict[str, int], 
                                 title: str = "Frecuencia de palabras por categoría",
                                 output_file: str = None):
        """
        Genera un gráfico de barras para visualizar frecuencias de palabras.
        
        Args:
            frequencies: Diccionario de palabras y sus frecuencias
            title: Título del gráfico
            output_file: Ruta donde guardar el gráfico (opcional)
        """
        # Ordenar por frecuencia
        sorted_items = sorted(frequencies.items(), key=lambda x: x[1], reverse=True)
        words, counts = zip(*sorted_items)
        
        # Crear figura con tamaño proporcional al número de palabras
        plt.figure(figsize=(10, max(6, len(words) * 0.3)))
        
        # Crear gráfico de barras horizontal
        bars = plt.barh(words, counts, color='skyblue')
        
        # Añadir etiquetas y título
        plt.xlabel('Frecuencia')
        plt.ylabel('Palabras')
        plt.title(title)
        
        # Añadir valores en las barras
        for i, v in enumerate(counts):
            plt.text(v + 0.1, i, str(v), va='center')
        
        plt.tight_layout()
        
        # Guardar o mostrar el gráfico
        if output_file:
            plt.savefig(output_file)
            plt.close()
        else:
            plt.show()
    
    def plot_associated_words(self, associated_words: Dict[str, List[Tuple[str, float]]],
                            title: str = "Palabras asociadas por método",
                            output_file: str = None):
        """
        Genera gráficos para visualizar palabras asociadas y sus puntuaciones.
        
        Args:
            associated_words: Diccionario con métodos y sus palabras asociadas
            title: Título base para los gráficos
            output_file: Patrón de ruta para guardar los gráficos
        """
        for method, words in associated_words.items():
            if not words:
                continue
                
            # Desempaquetar palabras y puntuaciones
            words_list, scores = zip(*words)
            
            # Crear figura
            plt.figure(figsize=(10, max(6, len(words_list) * 0.3)))
            
            # Crear gráfico de barras horizontal
            bars = plt.barh(words_list, scores, color='lightgreen')
            
            # Añadir etiquetas y título
            plt.xlabel('Puntuación')
            plt.ylabel('Palabras asociadas')
            plt.title(f"{title} - Método: {method}")
            
            # Añadir valores en las barras
            for i, v in enumerate(scores):
                plt.text(v + 0.01, i, f"{v:.3f}", va='center')
            
            plt.tight_layout()
            
            # Guardar o mostrar el gráfico
            if output_file:
                method_file = output_file.replace('.png', f'_{method}.png')
                plt.savefig(method_file)
                plt.close()
            else:
                plt.show()
