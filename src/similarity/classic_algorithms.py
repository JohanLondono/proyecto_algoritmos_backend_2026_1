"""
Implementación de algoritmos clásicos de similitud textual:
1. Distancia de Levenshtein (distancia de edición)
2. Similitud de Jaccard (basado en conjuntos)
3. Similitud del Coseno con TF-IDF (vectorización estadística)
4. Similitud de Jaro-Winkler (distancia de edición con ponderación)

Cada algoritmo incluye explicación detallada de su funcionamiento matemático y algorítmico.
"""

import numpy as np
from typing import List, Set, Dict, Tuple
import re
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def normalize_text(text: str) -> str:
    """Normaliza el texto para el procesamiento (elimina puntuación, convierte a minúsculas)."""
    # Convertir a minúsculas
    text = text.lower()
    # Eliminar puntuación excepto espacio
    text = re.sub(r'[^\w\s]', '', text)
    # Eliminar espacios múltiples
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def tokenize_text(text: str) -> List[str]:
    """Convierte el texto en una lista de tokens (palabras)."""
    return normalize_text(text).split()

def tokenize_to_set(text: str) -> Set[str]:
    """Convierte el texto en un conjunto de tokens únicos."""
    return set(tokenize_text(text))

# 1. DISTANCIA DE LEVENSHTEIN
def levenshtein_distance(text1: str, text2: str) -> Tuple[int, float, List[List[int]]]:
    """
    Calcula la distancia de Levenshtein entre dos textos y la similitud normalizada.
    
    Funcionamiento matemático:
    - La distancia de Levenshtein es el número mínimo de operaciones de edición simples
      (inserciones, eliminaciones o sustituciones) requeridas para cambiar un texto en otro.
    - Se construye una matriz donde la posición (i,j) representa la distancia entre
      los primeros i caracteres de text1 y los primeros j caracteres de text2.
    - La fórmula para rellenar la matriz es:
      d[i,j] = min(d[i-1,j] + 1,           # eliminación
                  d[i,j-1] + 1,            # inserción
                  d[i-1,j-1] + costo)      # sustitución (costo = 0 si caracteres son iguales, 1 si son diferentes)
    - La normalización a similitud se calcula como: 1 - (distancia / max(len(text1), len(text2)))
    
    Args:
        text1: Primer texto para comparar
        text2: Segundo texto para comparar
        
    Returns:
        Tuple con (distancia, similitud normalizada, matriz de cálculo)
    """
    # Normalizar textos
    text1 = normalize_text(text1)
    text2 = normalize_text(text2)
    
    # Obtener longitudes
    len1, len2 = len(text1), len(text2)
    
    # Crear matriz para programación dinámica
    # dp[i][j] representará la distancia entre los primeros i caracteres de text1
    # y los primeros j caracteres de text2
    dp = [[0 for _ in range(len2 + 1)] for _ in range(len1 + 1)]
    
    # Inicializar primera fila y columna
    for i in range(len1 + 1):
        dp[i][0] = i  # Costo de eliminar i caracteres
        
    for j in range(len2 + 1):
        dp[0][j] = j  # Costo de insertar j caracteres
    
    # Rellenar la matriz
    for i in range(1, len1 + 1):
        for j in range(1, len2 + 1):
            # Si los caracteres coinciden, no hay costo adicional
            if text1[i-1] == text2[j-1]:
                cost = 0
            else:
                cost = 1
            
            # Calculamos el mínimo entre eliminar, insertar o sustituir
            dp[i][j] = min(
                dp[i-1][j] + 1,      # Eliminación
                dp[i][j-1] + 1,      # Inserción
                dp[i-1][j-1] + cost  # Sustitución
            )
    
    # La distancia final está en la esquina inferior derecha de la matriz
    distance = dp[len1][len2]
    
    # Calcular similitud normalizada (0 a 1, donde 1 es idéntico)
    max_len = max(len1, len2)
    if max_len == 0:  # Evitar división por cero si ambos textos están vacíos
        similarity = 1.0
    else:
        similarity = 1.0 - (distance / max_len)
    
    return distance, similarity, dp

# 2. SIMILITUD DE JACCARD
def jaccard_similarity(text1: str, text2: str) -> Tuple[float, Set[str], Set[str], Set[str], Set[str]]:
    """
    Calcula la similitud de Jaccard entre dos textos.
    
    Funcionamiento matemático:
    - La similitud de Jaccard mide la similitud entre conjuntos finitos y se define como
      el tamaño de la intersección dividido por el tamaño de la unión de los conjuntos.
    - Fórmula: J(A,B) = |A ∩ B| / |A ∪ B|
    - En el contexto textual, convertimos cada texto en un conjunto de palabras únicas.
    
    Args:
        text1: Primer texto para comparar
        text2: Segundo texto para comparar
        
    Returns:
        Tuple con (similitud de Jaccard, conjunto A, conjunto B, intersección, unión)
    """
    # Convertir textos a conjuntos de palabras
    set1 = tokenize_to_set(text1)
    set2 = tokenize_to_set(text2)
    
    # Calcular intersección y unión
    intersection = set1.intersection(set2)
    union = set1.union(set2)
    
    # Calcular similitud de Jaccard
    if len(union) == 0:  # Evitar división por cero
        similarity = 1.0
    else:
        similarity = len(intersection) / len(union)
    
    return similarity, set1, set2, intersection, union

# 3. SIMILITUD DEL COSENO CON TF-IDF
def cosine_similarity_tfidf(text1: str, text2: str) -> Tuple[float, np.ndarray, np.ndarray, List[str]]:
    """
    Calcula la similitud del coseno entre dos textos usando vectorización TF-IDF.
    
    Funcionamiento matemático:
    - TF-IDF (Term Frequency-Inverse Document Frequency) es una estadística numérica que refleja
      la importancia de una palabra en un documento dentro de una colección.
    - TF (Term Frequency): frecuencia de término = (número de veces que aparece el término) / (número total de términos)
    - IDF (Inverse Document Frequency): frecuencia inversa de documento = log(número total de documentos / número de documentos con el término)
    - TF-IDF = TF * IDF
    - La similitud del coseno mide el coseno del ángulo entre dos vectores:
      cos(θ) = (A·B)/(||A||·||B||)
      donde A·B es el producto escalar y ||A||, ||B|| son las normas de los vectores.
    
    Args:
        text1: Primer texto para comparar
        text2: Segundo texto para comparar
        
    Returns:
        Tuple con (similitud del coseno, vector TF-IDF del texto1, vector TF-IDF del texto2, características)
    """
    # Preparar los textos
    corpus = [normalize_text(text1), normalize_text(text2)]
    
    # Crear vectorizador TF-IDF
    vectorizer = TfidfVectorizer()
    
    # Transformar textos en vectores TF-IDF
    tfidf_matrix = vectorizer.fit_transform(corpus)
    
    # Obtener los nombres de las características (palabras)
    feature_names = vectorizer.get_feature_names_out()
    
    # Convertir a arreglos
    tfidf_array = tfidf_matrix.toarray()
    
    # Calcular similitud del coseno
    cos_sim = cosine_similarity([tfidf_array[0]], [tfidf_array[1]])[0][0]
    
    return cos_sim, tfidf_array[0], tfidf_array[1], feature_names

# 4. SIMILITUD DE JARO-WINKLER
def jaro_winkler_similarity(text1: str, text2: str) -> Tuple[float, float, float]:
    """
    Calcula la similitud de Jaro-Winkler entre dos textos.
    
    Funcionamiento matemático:
    - La similitud de Jaro mide la similitud entre dos cadenas basándose en el número
      y orden de caracteres comunes.
    - Fórmula Jaro: sim_j = 1/3 * (m/|s1| + m/|s2| + (m-t)/m), donde:
      - m es el número de caracteres coincidentes
      - |s1| y |s2| son las longitudes de las cadenas
      - t es el número de transposiciones necesarias
    - Jaro-Winkler mejora Jaro dando más peso a los prefijos comunes:
      sim_jw = sim_j + l*p*(1-sim_j), donde:
      - l es la longitud del prefijo común (hasta 4 caracteres)
      - p es un factor de escala (típicamente 0.1)
    
    Args:
        text1: Primer texto para comparar
        text2: Segundo texto para comparar
        
    Returns:
        Tuple con (similitud de Jaro-Winkler, similitud de Jaro, longitud del prefijo común)
    """
    # Normalizar textos
    s1 = normalize_text(text1)
    s2 = normalize_text(text2)
    
    # Longitudes de las cadenas
    len1 = len(s1)
    len2 = len(s2)
    
    # Si alguna cadena está vacía
    if len1 == 0 or len2 == 0:
        return 0.0, 0.0, 0
    
    # La distancia máxima a la que se considera una coincidencia
    match_distance = max(len1, len2) // 2 - 1
    match_distance = max(0, match_distance)  # Asegurar que es al menos 0
    
    # Arrays para rastrear las coincidencias
    s1_matches = [False] * len1
    s2_matches = [False] * len2
    
    # Contar coincidencias
    matches = 0
    for i in range(len1):
        # Calcular el rango de búsqueda
        start = max(0, i - match_distance)
        end = min(i + match_distance + 1, len2)
        
        for j in range(start, end):
            # Si ya coincidió o los caracteres no coinciden, continuar
            if s2_matches[j] or s1[i] != s2[j]:
                continue
            
            # Marca como coincidencia
            s1_matches[i] = True
            s2_matches[j] = True
            matches += 1
            break
    
    # Si no hay coincidencias
    if matches == 0:
        return 0.0, 0.0, 0
    
    # Contar transposiciones
    transpositions = 0
    j = 0
    for i in range(len1):
        if not s1_matches[i]:
            continue
        
        # Buscar la siguiente coincidencia en s2
        while not s2_matches[j]:
            j += 1
        
        # Si los caracteres no son iguales, es una transposición
        if s1[i] != s2[j]:
            transpositions += 1
        
        j += 1
    
    # Las transposiciones son pares de caracteres
    transpositions = transpositions // 2
    
    # Calcular similitud Jaro
    jaro = (matches / len1 + matches / len2 + (matches - transpositions) / matches) / 3.0
    
    # Calcular longitud del prefijo común (hasta 4 caracteres)
    prefix_len = 0
    max_prefix_len = min(4, min(len1, len2))
    for i in range(max_prefix_len):
        if s1[i] == s2[i]:
            prefix_len += 1
        else:
            break
    
    # Factor de escala para Jaro-Winkler
    p = 0.1
    
    # Calcular similitud Jaro-Winkler
    jaro_winkler = jaro + prefix_len * p * (1 - jaro)
    
    return jaro_winkler, jaro, prefix_len

def explain_levenshtein(text1: str, text2: str) -> dict:
    """
    Genera una explicación detallada del algoritmo de Levenshtein con los textos dados.
    
    Returns:
        Diccionario con la explicación, matriz, valores y pasos.
    """
    distance, similarity, matrix = levenshtein_distance(text1, text2)
    text1_norm = normalize_text(text1)
    text2_norm = normalize_text(text2)
    
    explanation = {
        'algorithm': 'Distancia de Levenshtein',
        'description': """
        La distancia de Levenshtein mide el número mínimo de operaciones de edición simples
        (inserciones, eliminaciones o sustituciones) necesarias para transformar un texto en otro.
        
        Este algoritmo utiliza programación dinámica para construir una matriz donde cada celda (i,j)
        representa la distancia entre los primeros i caracteres del texto 1 y los primeros j caracteres
        del texto 2.
        """,
        'formula': """
        Se construye una matriz dp donde:
        - dp[i][0] = i (costo de eliminar i caracteres)
        - dp[0][j] = j (costo de insertar j caracteres)
        - Para i>0, j>0:
          dp[i][j] = min(
              dp[i-1][j] + 1,            # Eliminación
              dp[i][j-1] + 1,            # Inserción
              dp[i-1][j-1] + costo       # Sustitución (costo = 0 si caracteres iguales, 1 si diferentes)
          )
        
        La similitud normalizada se calcula como: 1 - (distancia / max(len(text1), len(text2)))
        """,
        'text1': text1,
        'text2': text2,
        'text1_normalized': text1_norm,
        'text2_normalized': text2_norm,
        'matrix': matrix,
        'distance': distance,
        'similarity': similarity,
        'max_length': max(len(text1_norm), len(text2_norm)),
        'computation': f"Similitud = 1 - ({distance} / {max(len(text1_norm), len(text2_norm))}) = {similarity:.4f}"
    }
    
    return explanation

def explain_jaccard(text1: str, text2: str) -> dict:
    """
    Genera una explicación detallada del algoritmo de similitud de Jaccard con los textos dados.
    
    Returns:
        Diccionario con la explicación, conjuntos, valores y pasos.
    """
    similarity, set1, set2, intersection, union = jaccard_similarity(text1, text2)
    
    explanation = {
        'algorithm': 'Similitud de Jaccard',
        'description': """
        La similitud de Jaccard mide la similitud entre dos conjuntos dividiendo el tamaño de la
        intersección por el tamaño de la unión. En el contexto textual, cada texto se convierte en un 
        conjunto de palabras únicas.
        
        Este coeficiente mide qué proporción de palabras únicas son compartidas entre ambos textos.
        """,
        'formula': """
        J(A,B) = |A ∩ B| / |A ∪ B|
        
        donde:
        - A y B son conjuntos (de palabras en este caso)
        - |A ∩ B| es el tamaño de la intersección (palabras comunes)
        - |A ∪ B| es el tamaño de la unión (todas las palabras únicas)
        """,
        'text1': text1,
        'text2': text2,
        'set1': sorted(list(set1)),
        'set2': sorted(list(set2)),
        'intersection': sorted(list(intersection)),
        'union': sorted(list(union)),
        'set1_size': len(set1),
        'set2_size': len(set2),
        'intersection_size': len(intersection),
        'union_size': len(union),
        'similarity': similarity,
        'computation': f"Similitud = {len(intersection)} / {len(union)} = {similarity:.4f}"
    }
    
    return explanation

def explain_cosine_tfidf(text1: str, text2: str) -> dict:
    """
    Genera una explicación detallada del algoritmo de similitud del coseno con TF-IDF.
    
    Returns:
        Diccionario con la explicación, vectores, valores y pasos.
    """
    similarity, vector1, vector2, feature_names = cosine_similarity_tfidf(text1, text2)
    
    # Crear representación vectorial para cada palabra
    vector_repr = []
    for i, feature in enumerate(feature_names):
        vector_repr.append({
            'term': feature,
            'text1_tfidf': vector1[i],
            'text2_tfidf': vector2[i]
        })
    
    # Ordenar por importancia (suma de valores TF-IDF)
    vector_repr.sort(key=lambda x: x['text1_tfidf'] + x['text2_tfidf'], reverse=True)
    
    # Calcular producto escalar y magnitudes
    dot_product = np.dot(vector1, vector2)
    magnitude1 = np.linalg.norm(vector1)
    magnitude2 = np.linalg.norm(vector2)
    
    explanation = {
        'algorithm': 'Similitud del Coseno con TF-IDF',
        'description': """
        Este método combina la vectorización TF-IDF (Term Frequency-Inverse Document Frequency)
        con la similitud del coseno para comparar textos.
        
        1. TF-IDF convierte cada texto en un vector donde cada dimensión corresponde a una palabra,
           y el valor representa la importancia de esa palabra en el texto relativo a todo el corpus.
           
        2. La similitud del coseno mide el coseno del ángulo entre los dos vectores resultantes,
           lo que equivale a medir qué tan "alineados" están, independientemente de su magnitud.
        """,
        'formula': """
        TF(t,d) = (número de veces que t aparece en d) / (número total de términos en d)
        IDF(t) = log(N / df(t)), donde:
            - N es el número total de documentos
            - df(t) es el número de documentos que contienen el término t
        
        TF-IDF(t,d) = TF(t,d) * IDF(t)
        
        Similitud del coseno = cos(θ) = (A·B) / (||A|| * ||B||), donde:
            - A·B es el producto escalar de los vectores
            - ||A|| y ||B|| son las normas (magnitudes) de los vectores
        """,
        'text1': text1,
        'text2': text2,
        'feature_names': feature_names.tolist(),
        'vector1': vector1.tolist(),
        'vector2': vector2.tolist(),
        'vector_representation': vector_repr[:20],  # Limitamos a 20 para la visualización
        'dot_product': dot_product,
        'magnitude1': magnitude1,
        'magnitude2': magnitude2,
        'similarity': similarity,
        'computation': f"Similitud = {dot_product:.4f} / ({magnitude1:.4f} * {magnitude2:.4f}) = {similarity:.4f}"
    }
    
    return explanation

def explain_jaro_winkler(text1: str, text2: str) -> dict:
    """
    Genera una explicación detallada del algoritmo de similitud de Jaro-Winkler.
    
    Returns:
        Diccionario con la explicación, valores y pasos.
    """
    jaro_winkler, jaro, prefix_len = jaro_winkler_similarity(text1, text2)
    text1_norm = normalize_text(text1)
    text2_norm = normalize_text(text2)
    
    # Simplificar la explicación de coincidencias para textos largos
    if len(text1_norm) > 20 or len(text2_norm) > 20:
        match_details = "Los textos son demasiado largos para mostrar detalles de coincidencia"
    else:
        match_details = []
        for i, char1 in enumerate(text1_norm):
            matches = []
            for j, char2 in enumerate(text2_norm):
                if char1 == char2:
                    matches.append(j)
            if matches:
                match_details.append(f"'{char1}' en posición {i} coincide con posiciones {matches}")
    
    explanation = {
        'algorithm': 'Similitud de Jaro-Winkler',
        'description': """
        La similitud de Jaro-Winkler es una variante de la similitud de Jaro que da más peso a las
        coincidencias en el prefijo de las cadenas (principio del texto).
        
        Es especialmente útil para comparar nombres o términos cortos donde las coincidencias
        al inicio son más significativas que las coincidencias al final.
        """,
        'formula': """
        1. Similitud de Jaro:
           sim_j = 1/3 * (m/|s1| + m/|s2| + (m-t)/m), donde:
           - m es el número de caracteres coincidentes
           - |s1| y |s2| son las longitudes de las cadenas
           - t es el número de transposiciones necesarias
        
        2. Similitud de Jaro-Winkler:
           sim_jw = sim_j + l*p*(1-sim_j), donde:
           - l es la longitud del prefijo común (hasta 4 caracteres)
           - p es un factor de escala (típicamente 0.1)
        """,
        'text1': text1,
        'text2': text2,
        'text1_normalized': text1_norm,
        'text2_normalized': text2_norm,
        'jaro_similarity': jaro,
        'prefix_length': prefix_len,
        'scale_factor': 0.1,  # Factor estándar
        'jaro_winkler_similarity': jaro_winkler,
        'similarity': jaro_winkler,
        'match_details': match_details,
        'computation': f"Jaro-Winkler = {jaro:.4f} + {prefix_len} * 0.1 * (1 - {jaro:.4f}) = {jaro_winkler:.4f}"
    }
    
    return explanation
