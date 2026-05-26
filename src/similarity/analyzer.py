"""
Módulo para comparar textos utilizando múltiples algoritmos de similitud.
"""

from typing import List, Dict, Any
import pandas as pd
import os
import time
import json

from .classic_algorithms import (
    levenshtein_distance, jaccard_similarity, cosine_similarity_tfidf, jaro_winkler_similarity,
    explain_levenshtein, explain_jaccard, explain_cosine_tfidf, explain_jaro_winkler
)
from .ai_algorithms import Word2VecSimilarity, SentenceTransformerSimilarity

class SimilarityAnalyzer:
    """
    Clase para analizar la similitud entre textos utilizando múltiples algoritmos.
    """
    def __init__(self):
        """Inicializa el analizador de similitud."""
        # Inicializar modelos de IA (carga lenta)
        self.word2vec = None
        self.sentence_transformer = None
    
    def _load_word2vec(self):
        """Carga el modelo Word2Vec solo cuando es necesario."""
        if self.word2vec is None:
            self.word2vec = Word2VecSimilarity()
            self.word2vec.load_model()
    
    def _load_sentence_transformer(self):
        """Carga el modelo Sentence Transformer solo cuando es necesario."""
        if self.sentence_transformer is None:
            self.sentence_transformer = SentenceTransformerSimilarity()
            self.sentence_transformer.load_model()
    
    def analyze_pair(self, text1: str, text2: str, algorithms: List[str] = None) -> Dict[str, Any]:
        """
        Analiza la similitud entre dos textos utilizando los algoritmos especificados.
        
        Args:
            text1: Primer texto
            text2: Segundo texto
            algorithms: Lista de algoritmos a utilizar. Si es None, usa todos.
                        Opciones: 'levenshtein', 'jaccard', 'cosine_tfidf', 
                                 'jaro_winkler', 'word2vec', 'transformer'
        
        Returns:
            Diccionario con los resultados y explicaciones de cada algoritmo.
        """
        # Si no se especifican algoritmos, usar todos
        if algorithms is None:
            algorithms = ['levenshtein', 'jaccard', 'cosine_tfidf', 'jaro_winkler', 'word2vec', 'transformer']
        
        results = {
            'text1': text1,
            'text2': text2,
            'algorithms': {}
        }
        
        # Algoritmos clásicos
        if 'levenshtein' in algorithms:
            results['algorithms']['levenshtein'] = explain_levenshtein(text1, text2)
        
        if 'jaccard' in algorithms:
            results['algorithms']['jaccard'] = explain_jaccard(text1, text2)
        
        if 'cosine_tfidf' in algorithms:
            results['algorithms']['cosine_tfidf'] = explain_cosine_tfidf(text1, text2)
        
        if 'jaro_winkler' in algorithms:
            results['algorithms']['jaro_winkler'] = explain_jaro_winkler(text1, text2)
        
        # Algoritmos de IA
        if 'word2vec' in algorithms:
            self._load_word2vec()
            results['algorithms']['word2vec'] = self.word2vec.explain_similarity(text1, text2)
        
        if 'transformer' in algorithms:
            self._load_sentence_transformer()
            results['algorithms']['transformer'] = self.sentence_transformer.explain_similarity(text1, text2)
        
        # Resumen de similitudes
        summary = {algo: results['algorithms'][algo]['similarity'] for algo in results['algorithms']}
        results['summary'] = summary
        
        return results
    
    def analyze_abstracts_from_dataframe(self, df: pd.DataFrame, abstract_col: str = 'abstract', 
                                       ids: List[int] = None, algorithms: List[str] = None) -> Dict[str, Any]:
        """
        Analiza la similitud entre abstracts seleccionados de un DataFrame.
        
        Args:
            df: DataFrame con los artículos
            abstract_col: Nombre de la columna que contiene los abstracts
            ids: Lista de índices de los artículos a comparar. Si es None, muestra un error.
            algorithms: Lista de algoritmos a utilizar
        
        Returns:
            Diccionario con los resultados del análisis
        """
        if ids is None or len(ids) < 2:
            raise ValueError("Se deben proporcionar al menos 2 IDs para comparar")
        
        # Filtrar el DataFrame para obtener solo los artículos seleccionados
        selected_df = df.iloc[ids].copy()
        
        if abstract_col not in selected_df.columns:
            raise ValueError(f"La columna '{abstract_col}' no existe en el DataFrame")
        
        # Verificar que los abstracts no sean nulos
        selected_df = selected_df.dropna(subset=[abstract_col])
        
        if len(selected_df) < 2:
            raise ValueError("No hay suficientes abstracts válidos para comparar")
        
        # Extraer información relevante
        articles = []
        for idx, row in selected_df.iterrows():
            article = {
                'id': idx,
                'title': row.get('title', f"Article {idx}"),
                'abstract': row[abstract_col],
                'authors': row.get('authors', "Unknown")
            }
            articles.append(article)
        
        # Realizar todas las comparaciones posibles entre los abstracts
        comparisons = []
        for i in range(len(articles)):
            for j in range(i+1, len(articles)):
                article1 = articles[i]
                article2 = articles[j]
                
                print(f"Comparando abstract {i+1}/{len(articles)} con {j+1}/{len(articles)}...")
                comparison = self.analyze_pair(article1['abstract'], article2['abstract'], algorithms)
                
                # Agregar metadatos de los artículos
                comparison['article1'] = {
                    'id': article1['id'],
                    'title': article1['title'],
                    'authors': article1['authors']
                }
                comparison['article2'] = {
                    'id': article2['id'],
                    'title': article2['title'],
                    'authors': article2['authors']
                }
                
                comparisons.append(comparison)
        
        # Crear matriz de similitud para cada algoritmo
        similarity_matrices = {}
        
        if comparisons:
            algorithms_used = list(comparisons[0]['summary'].keys())
            
            for algo in algorithms_used:
                # Crear matriz vacía
                n = len(articles)
                matrix = [[0.0 for _ in range(n)] for _ in range(n)]
                
                # Diagonal (comparación consigo mismo es 1.0)
                for i in range(n):
                    matrix[i][i] = 1.0
                
                # Llenar la matriz con los valores de similitud
                comparison_idx = 0
                for i in range(n):
                    for j in range(i+1, n):
                        similarity = comparisons[comparison_idx]['summary'][algo]
                        matrix[i][j] = similarity
                        matrix[j][i] = similarity  # La matriz es simétrica
                        comparison_idx += 1
                
                similarity_matrices[algo] = matrix
        
        result = {
            'articles': articles,
            'comparisons': comparisons,
            'similarity_matrices': similarity_matrices
        }
        
        return result
    
    def save_analysis(self, analysis_result: Dict[str, Any], output_dir: str) -> str:
        """
        Guarda los resultados del análisis en archivos JSON y CSV.
        
        Args:
            analysis_result: Resultado del análisis
            output_dir: Directorio donde guardar los archivos
        
        Returns:
            Ruta del directorio donde se guardaron los archivos
        """
        # Crear directorio si no existe
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        # Crear un subdirectorio con timestamp para este análisis
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        analysis_dir = os.path.join(output_dir, f"similarity_analysis_{timestamp}")
        os.makedirs(analysis_dir)
        
        # Guardar metadatos de artículos
        articles_df = pd.DataFrame([{
            'id': a['id'],
            'title': a['title'],
            'authors': a['authors']
        } for a in analysis_result['articles']])
        
        articles_df.to_csv(os.path.join(analysis_dir, "articles.csv"), index=False)
        
        # Guardar matrices de similitud como CSV
        for algo, matrix in analysis_result['similarity_matrices'].items():
            matrix_df = pd.DataFrame(matrix)
            matrix_df.columns = [f"Article_{i}" for i in range(len(matrix_df))]
            matrix_df.index = [f"Article_{i}" for i in range(len(matrix_df))]
            matrix_df.to_csv(os.path.join(analysis_dir, f"similarity_matrix_{algo}.csv"))
        
        # Guardar resultados completos como JSON
        # Convertir arrays de NumPy a listas para que sean serializables
        def convert_numpy(obj):
            import numpy as np
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_numpy(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy(i) for i in obj]
            elif isinstance(obj, np.number):
                return float(obj)
            else:
                return obj
        
        serializable_result = convert_numpy(analysis_result)
        
        with open(os.path.join(analysis_dir, "full_analysis.json"), 'w', encoding='utf-8') as f:
            json.dump(serializable_result, f, ensure_ascii=False, indent=2)
        
        return analysis_dir
