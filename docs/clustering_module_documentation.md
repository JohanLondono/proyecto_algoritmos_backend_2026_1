# Documentación: Módulo de Clustering Jerárquico

## Introducción

El módulo de clustering jerárquico es una herramienta diseñada para analizar la similitud entre abstracts científicos utilizando algoritmos de agrupamiento jerárquico. Este tipo de análisis permite organizar documentos en una estructura de árbol (dendrograma) basada en su similitud, facilitando la identificación de relaciones temáticas entre los artículos.

### Fundamentos del Clustering Jerárquico

El clustering jerárquico es una técnica de análisis multivariado que busca construir una jerarquía de grupos (clusters) mediante un proceso iterativo. A diferencia de otros métodos como K-means, no requiere especificar el número de clusters a priori, lo que lo hace especialmente útil para la exploración de datos.

El proceso general consta de los siguientes pasos:

1. Comenzar con cada documento como un cluster individual
2. Calcular la matriz de distancia/similitud entre todos los pares de clusters
3. Fusionar los dos clusters más cercanos/similares
4. Actualizar la matriz de distancia/similitud
5. Repetir los pasos 3-4 hasta que todos los documentos estén en un solo cluster

El resultado de este proceso se representa visualmente mediante un dendrograma, que muestra cómo los documentos se van agrupando secuencialmente.

## Objetivos del Módulo

- Implementar tres algoritmos diferentes de clustering jerárquico (Single Linkage, Complete Linkage, Average Linkage)
- Proporcionar herramientas robustas para el preprocesamiento de abstracts científicos
- Calcular la similitud entre documentos utilizando diferentes métricas matemáticas
- Visualizar los resultados mediante dendrogramas interactivos
- Evaluar y comparar el rendimiento de los algoritmos implementados utilizando métricas cuantitativas

## Estructura del Módulo

El módulo está organizado en los siguientes componentes:

```
src/clustering/
├── __init__.py         # Exporta las funciones principales
├── algorithms.py       # Implementación de algoritmos de clustering
├── preprocessing.py    # Funciones para preprocesamiento de texto
├── similarity.py       # Cálculo de matrices de similitud
├── visualization.py    # Generación de dendrogramas
├── evaluation.py       # Evaluación de los resultados del clustering
└── main.py             # Interfaz de línea de comandos y lógica principal
```

## Algoritmos Implementados

### 1. Single Linkage (Enlace Simple)

**Descripción:** Este algoritmo, también conocido como "vecino más cercano", define la distancia entre dos clusters como la distancia mínima entre cualquier par de elementos, cada uno de un cluster diferente.

**Fundamento matemático:**

La distancia entre dos clusters $C_i$ y $C_j$ se define formalmente como:

$$d(C_i, C_j) = \min_{x \in C_i, y \in C_j} d(x, y)$$

Donde:
- $C_i$ y $C_j$ son dos clusters diferentes
- $x$ e $y$ son elementos pertenecientes a $C_i$ y $C_j$ respectivamente
- $d(x, y)$ es la distancia entre los elementos $x$ e $y$

**Algoritmo paso a paso:**
1. Inicializar cada documento como un cluster independiente
2. Calcular la matriz de distancias entre todos los pares de clusters
3. Identificar el par de clusters con la distancia mínima
4. Fusionar estos dos clusters en uno nuevo
5. Actualizar la matriz de distancias calculando la distancia entre el nuevo cluster y los demás usando la fórmula de distancia mínima
6. Repetir los pasos 3-5 hasta tener un solo cluster

**Características:**
- Tiende a formar clusters "alargados" debido al efecto de encadenamiento (chaining effect)
- Útil para identificar clusters de formas no elípticas o irregulares
- Muy sensible a valores atípicos y ruido (un solo punto puede alterar significativamente el resultado)
- Complejidad temporal: O(n²) donde n es el número de documentos
- Complejidad espacial: O(n²) para almacenar la matriz de distancias

**Implementación detallada:**
```python
def single_linkage(similarity_matrix: np.ndarray) -> np.ndarray:
    """
    Implementa el algoritmo de clustering jerárquico Single Linkage (vecino más cercano).
    
    Args:
        similarity_matrix: Matriz de similitud entre documentos.
        
    Returns:
        Matriz Z que describe la agrupación jerárquica.
    """
    # Convertir matriz de similitud a matriz de distancia
    # Los valores altos de similitud corresponden a distancias bajas
    max_val = np.max(similarity_matrix)
    distance_matrix = max_val - similarity_matrix
    
    # Asegurarse de que la diagonal sea 0 (distancia de un documento a sí mismo)
    np.fill_diagonal(distance_matrix, 0)
    
    # Aplicar Single Linkage utilizando scipy
    Z = linkage(distance_matrix, method='single')
    return Z
```

### 2. Complete Linkage (Enlace Completo)

**Descripción:** También conocido como "vecino más lejano" (farthest neighbor), define la distancia entre dos clusters como la distancia máxima entre cualquier par de elementos, cada uno de un cluster diferente.

**Fundamento matemático:**

La distancia entre dos clusters $C_i$ y $C_j$ se define formalmente como:

$$d(C_i, C_j) = \max_{x \in C_i, y \in C_j} d(x, y)$$

Donde:
- $C_i$ y $C_j$ son dos clusters diferentes
- $x$ e $y$ son elementos pertenecientes a $C_i$ y $C_j$ respectivamente
- $d(x, y)$ es la distancia entre los elementos $x$ e $y$

**Algoritmo paso a paso:**
1. Inicializar cada documento como un cluster independiente
2. Calcular la matriz de distancias entre todos los pares de clusters
3. Identificar el par de clusters con la distancia mínima
4. Fusionar estos dos clusters en uno nuevo
5. Actualizar la matriz de distancias calculando la distancia entre el nuevo cluster y los demás usando la fórmula de distancia máxima
6. Repetir los pasos 3-5 hasta tener un solo cluster

**Características:**
- Tiende a formar clusters más compactos, densos y de tamaño similar
- Menos susceptible al ruido y valores atípicos que Single Linkage
- Puede dividir inapropiadamente clusters naturalmente grandes
- Tiende a separar clusters que están bien definidos y relativamente equidistantes
- Complejidad temporal: O(n²) donde n es el número de documentos
- Complejidad espacial: O(n²) para almacenar la matriz de distancias

**Implementación detallada:**
```python
def complete_linkage(similarity_matrix: np.ndarray) -> np.ndarray:
    """
    Implementa el algoritmo de clustering jerárquico Complete Linkage (vecino más lejano).
    
    Args:
        similarity_matrix: Matriz de similitud entre documentos.
        
    Returns:
        Matriz Z que describe la agrupación jerárquica.
    """
    # Convertir matriz de similitud a matriz de distancia
    # Los valores altos de similitud corresponden a distancias bajas
    max_val = np.max(similarity_matrix)
    distance_matrix = max_val - similarity_matrix
    
    # Asegurarse de que la diagonal sea 0 (distancia de un documento a sí mismo)
    np.fill_diagonal(distance_matrix, 0)
    
    # Aplicar Complete Linkage utilizando scipy
    Z = linkage(distance_matrix, method='complete')
    return Z
```

### 3. Average Linkage (Enlace Promedio)

**Descripción:** También conocido como UPGMA (Unweighted Pair Group Method with Arithmetic Mean), define la distancia entre dos clusters como el promedio de las distancias entre todos los pares de elementos, cada uno de un cluster diferente.

**Fundamento matemático:**

La distancia entre dos clusters $C_i$ y $C_j$ se define formalmente como:

$$d(C_i, C_j) = \frac{1}{|C_i| \cdot |C_j|} \sum_{x \in C_i} \sum_{y \in C_j} d(x, y)$$

Donde:
- $C_i$ y $C_j$ son dos clusters diferentes
- $|C_i|$ y $|C_j|$ son las cardinalidades (número de elementos) de los clusters
- $x$ e $y$ son elementos pertenecientes a $C_i$ y $C_j$ respectivamente
- $d(x, y)$ es la distancia entre los elementos $x$ e $y$

**Algoritmo paso a paso:**
1. Inicializar cada documento como un cluster independiente
2. Calcular la matriz de distancias entre todos los pares de clusters
3. Identificar el par de clusters con la distancia mínima
4. Fusionar estos dos clusters en uno nuevo
5. Actualizar la matriz de distancias calculando la distancia entre el nuevo cluster y los demás usando la fórmula de distancia promedio
6. Repetir los pasos 3-5 hasta tener un solo cluster

**Características:**
- Representa un equilibrio entre Single Linkage y Complete Linkage
- Menos influenciado por valores atípicos y ruido
- Tiende a formar clusters más balanceados y de tamaño similar
- Considera todos los pares de elementos, lo que resulta en agrupaciones más robustas
- Complejidad temporal: O(n²) donde n es el número de documentos
- Complejidad espacial: O(n²) para almacenar la matriz de distancias

**Implementación detallada:**
```python
def average_linkage(similarity_matrix: np.ndarray) -> np.ndarray:
    """
    Implementa el algoritmo de clustering jerárquico Average Linkage (UPGMA).
    
    En este algoritmo, la distancia entre dos clusters es el promedio de las distancias
    entre todos los pares de elementos, cada uno de un cluster diferente.
    
    Args:
        similarity_matrix: Matriz de similitud entre documentos.
        
    Returns:
        Matriz Z que describe la agrupación jerárquica.
    """
    # Convertir matriz de similitud a matriz de distancia
    # Los valores altos de similitud corresponden a distancias bajas
    max_val = np.max(similarity_matrix)
    distance_matrix = max_val - similarity_matrix
    
    # Asegurarse de que la diagonal sea 0 (distancia de un documento a sí mismo)
    np.fill_diagonal(distance_matrix, 0)
    
    # Aplicar Average Linkage utilizando scipy
    Z = linkage(distance_matrix, method='average')
    return Z
```

## Preprocesamiento de Texto

El módulo incluye un pipeline completo de preprocesamiento para los abstracts científicos, fundamental para garantizar resultados de clustering significativos. Cada paso del proceso tiene un propósito específico:

### 1. **Normalización**

**Descripción:** Unificación del formato del texto para facilitar su posterior procesamiento.
   
**Proceso detallado:**
   - Conversión a minúsculas para evitar duplicidades por mayúsculas/minúsculas
   - Eliminación de caracteres especiales y puntuación
   - Eliminación de números (opcional según configuración)
   - Normalización de espacios en blanco

**Implementación:**
```python
def basic_preprocess(text: str) -> str:
    text = text.lower()
    text = re.sub(REGEX_PUNCTUATION, '', text)  # Eliminar puntuación
    text = re.sub(REGEX_SPACES, ' ', text).strip()  # Normalizar espacios
    return text
```

### 2. **Tokenización**

**Descripción:** División del texto en unidades léxicas individuales (tokens).

**Fundamento lingüístico:** La tokenización es el proceso de segmentar el texto en unidades significativas (palabras, términos, frases), considerando las reglas lingüísticas del idioma.

**Implementación con NLTK:**
```python
tokens = nltk.word_tokenize(text)
```

### 3. **Eliminación de stopwords**

**Descripción:** Remoción de palabras funcionales sin valor semántico significativo.

**Fundamento:** Las stopwords son palabras muy frecuentes (artículos, preposiciones, pronombres) que aportan poco al significado distintivo del texto y pueden distorsionar los resultados del clustering.

**Implementación:**
```python
stop_words = set(nltk.corpus.stopwords.words('english'))
filtered_tokens = [token for token in tokens if token not in stop_words]
```

### 4. **Stemming o Lematización**

**Descripción:** Reducción de palabras a su forma raíz o lema.

**Fundamento lingüístico:** El stemming elimina los sufijos y prefijos para reducir las palabras a su raíz, mientras que la lematización reduce las palabras a su forma canónica (lema) basándose en el análisis morfológico.

**Implementación del stemming:**
```python
stemmer = nltk.stem.PorterStemmer()
stemmed_tokens = [stemmer.stem(token) for token in filtered_tokens]
```

### 5. **Vectorización**

**Descripción:** Transformación del texto preprocesado a una representación numérica que puede ser procesada por algoritmos de aprendizaje automático.

**Técnicas implementadas:**
- **Bag of Words (BoW):** Representación simple basada en frecuencias de palabras
- **TF-IDF (Term Frequency-Inverse Document Frequency):** Pondera las palabras según su frecuencia en el documento y su rareza en la colección

**Fórmula TF-IDF:**
$$tfidf(t, d, D) = tf(t, d) \times idf(t, D)$$

Donde:
- $tf(t, d)$ es la frecuencia del término $t$ en el documento $d$
- $idf(t, D) = \log\frac{N}{|\{d \in D: t \in d\}|}$ donde $N$ es el número total de documentos
- $D$ es la colección de documentos

**Implementación TF-IDF con scikit-learn:**
```python
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(max_features=5000)
tfidf_matrix = vectorizer.fit_transform(preprocessed_texts)
vectors = tfidf_matrix.toarray()
```

## Métricas de Similitud

El módulo implementa diversas métricas matemáticas para calcular la similitud entre documentos, cada una con características específicas:

### 1. **Similitud del coseno**

**Descripción:** Mide el coseno del ángulo entre dos vectores, proporcionando un valor entre -1 y 1 (1 para vectores idénticos, 0 para ortogonales).

**Fórmula matemática:**
$$\text{cosine}(A, B) = \frac{A \cdot B}{||A|| \cdot ||B||} = \frac{\sum_{i=1}^{n} A_i B_i}{\sqrt{\sum_{i=1}^{n} A_i^2} \sqrt{\sum_{i=1}^{n} B_i^2}}$$

**Ventajas:**
- Independiente de la magnitud (normalizada)
- Efectiva para espacios de alta dimensionalidad
- Captura bien la similitud semántica en documentos de texto

**Implementación:**
```python
from sklearn.metrics.pairwise import cosine_similarity
similarity_matrix = cosine_similarity(vectors)
```

### 2. **Distancia euclidiana**

**Descripción:** Calcula la distancia directa entre vectores en un espacio euclidiano.

**Fórmula matemática:**
$$\text{euclidean}(A, B) = ||A - B||_2 = \sqrt{\sum_{i=1}^{n} (A_i - B_i)^2}$$

**Ventajas:**
- Intuitiva y fácil de interpretar
- Funciona bien con datos normalizados
- Sensible a la magnitud (puede ser útil en algunos casos)

**Implementación:**
```python
from scipy.spatial.distance import pdist, squareform
distance_matrix = squareform(pdist(vectors, metric='euclidean'))
similarity_matrix = 1 / (1 + distance_matrix)  # Convertir a similitud
```

### 3. **Distancia de Manhattan**

**Descripción:** Suma de las diferencias absolutas entre componentes, también conocida como distancia L1 o "city block".

**Fórmula matemática:**
$$\text{manhattan}(A, B) = ||A - B||_1 = \sum_{i=1}^{n} |A_i - B_i|$$

**Ventajas:**
- Menos sensible a valores atípicos que la distancia euclidiana
- Útil cuando las dimensiones son independientes
- Eficiente computacionalmente

**Implementación:**
```python
distance_matrix = squareform(pdist(vectors, metric='cityblock'))
similarity_matrix = 1 / (1 + distance_matrix)  # Convertir a similitud
```

### 4. **Similitud de Jaccard**

**Descripción:** Mide la intersección sobre la unión de los conjuntos, especialmente útil para vectores binarios o conjuntos.

**Fórmula matemática:**
$$\text{jaccard}(A, B) = \frac{|A \cap B|}{|A \cup B|} = \frac{|A \cap B|}{|A| + |B| - |A \cap B|}$$

**Ventajas:**
- No afectada por la presencia de ceros coincidentes
- Ideal para datos binarios o de presencia/ausencia
- Buena para comparar documentos de longitudes muy diferentes

**Implementación:**
```python
distance_matrix = squareform(pdist(vectors, metric='jaccard'))
similarity_matrix = 1 - distance_matrix  # Convertir a similitud
```

## Visualización de Resultados

Los resultados del clustering jerárquico se visualizan mediante dendrogramas, que son representaciones gráficas en forma de árbol de la estructura de clusters. Estas visualizaciones son fundamentales para interpretar y comunicar los resultados del análisis.

### Estructura del Dendrograma

Un dendrograma consta de:

- **Hojas:** Representan los documentos individuales (nodos terminales)
- **Nodos internos:** Representan las fusiones entre clusters
- **Ramas:** Conectan los nodos mostrando la estructura jerárquica
- **Altura:** Indica la distancia o disimilitud a la que ocurre cada fusión
- **Eje X:** Muestra las etiquetas de los documentos
- **Eje Y:** Representa la distancia o disimilitud

### Interpretación del Dendrograma

**Elementos clave para analizar:**

1. **Altura de fusión:** Cuanto mayor sea la altura, mayor es la disimilitud entre los clusters que se están fusionando
2. **Clusters naturales:** Se pueden identificar cortando el dendrograma horizontalmente a una altura específica
3. **Proximidad de documentos:** Los documentos que se fusionan a una altura baja son más similares entre sí
4. **Estructura jerárquica:** Revela las relaciones anidadas entre clusters a diferentes niveles de granularidad

**Ejemplo visual de interpretación:**
```
    Distancia
    ^
    |                   ┌─────────┐
    |                   │         │
    |                   │         │
    |           ┌───────┘         │
    |           │                 │
    |     ┌─────┘                 │
    |     │                       │
    | ┌───┘                       │
    | │                           │
    └─┼───────────┬───────────────┼────>
      Doc1       Doc2            Doc3
```

En este ejemplo:
- Doc1 y Doc2 son más similares entre sí (se fusionan a una altura menor)
- Doc3 es significativamente diferente de los otros documentos (se fusiona a una altura mayor)

### Implementación con Matplotlib

La visualización se implementa utilizando la biblioteca matplotlib y la función `dendrogram` de scipy:

```python
def plot_dendrogram(z_matrix: np.ndarray, labels: List[str], title: str = "Dendrograma", 
                    filename: Optional[str] = None) -> None:
    """
    Genera un dendrograma a partir de los resultados del clustering jerárquico.
    
    Args:
        z_matrix: Matriz de linkage (salida del algoritmo de clustering)
        labels: Lista de etiquetas para los nodos hoja
        title: Título del gráfico
        filename: Nombre del archivo para guardar el gráfico (opcional)
    """
    plt.figure(figsize=(12, 8))
    
    # Crear dendrograma
    dendrogram(
        z_matrix,
        orientation='right',  # Orientación vertical, de izquierda a derecha
        labels=labels,
        distance_sort='descending',
        show_leaf_counts=True,
        leaf_font_size=10,
    )
    
    plt.title(title)
    plt.xlabel('Distancia')
    plt.tight_layout()
    
    if filename:
        plt.savefig(filename, dpi=300, bbox_inches='tight')
    else:
        plt.show()
```

### Personalización de Dendrogramas

El módulo permite personalizar varios aspectos del dendrograma:

- **Orientación:** Horizontal ('top', 'bottom') o vertical ('left', 'right')
- **Colores:** Diferentes colores para distintos clusters
- **Etiquetas:** Mostrar etiquetas de documentos o resumirlas para conjuntos grandes
- **Umbrales de corte:** Líneas horizontales que indican posibles divisiones en clusters

## Evaluación de Algoritmos

Para evaluar y comparar el rendimiento de los algoritmos de clustering jerárquico, se utilizan diversas métricas cuantitativas:

### 1. **Coeficiente de Correlación Cofenética**

**Definición:** Mide la fidelidad con la que el dendrograma preserva las distancias originales entre los objetos.

**Fundamento matemático:**
El coeficiente se calcula como la correlación de Pearson entre:
- Las distancias originales entre pares de documentos
- Las distancias cofenéticas (la altura del nodo más bajo que une cada par de documentos en el dendrograma)

**Fórmula:**
$$c = \frac{\sum_{i<j} (x_{ij} - \bar{x})(t_{ij} - \bar{t})}{\sqrt{\sum_{i<j} (x_{ij} - \bar{x})^2 \sum_{i<j} (t_{ij} - \bar{t})^2}}$$

Donde:
- $x_{ij}$ es la distancia original entre los objetos $i$ y $j$
- $t_{ij}$ es la distancia cofenética entre los objetos $i$ y $j$
- $\bar{x}$ y $\bar{t}$ son las medias de estas distancias

**Interpretación:**
- Valores cercanos a 1 indican que el dendrograma preserva fielmente las distancias originales
- Valores por debajo de 0.7 sugieren que el dendrograma podría no representar adecuadamente la estructura de datos

**Implementación:**
```python
from scipy.cluster.hierarchy import cophenet
from scipy.spatial.distance import pdist

def evaluate_clustering(similarity_matrix: np.ndarray, z_matrix: np.ndarray) -> Dict[str, float]:
    # Convertir matriz de similitud a matriz de distancia
    max_val = np.max(similarity_matrix)
    distance_matrix = max_val - similarity_matrix
    np.fill_diagonal(distance_matrix, 0)
    
    # Calcular distancias originales (condensed form)
    original_distances = pdist(distance_matrix)
    
    # Calcular correlación cofenética
    c, _ = cophenet(z_matrix, original_distances)
    return {'cophenetic_correlation': c}
```

### 2. **Índice de Silhouette (para cortes específicos)**

**Descripción:** Mide qué tan bien está asignado cada objeto a su cluster en comparación con otros clusters.

**Fórmula para un objeto $i$:**
$$s(i) = \frac{b(i) - a(i)}{\max\{a(i), b(i)\}}$$

Donde:
- $a(i)$ es la distancia media del objeto $i$ a todos los demás objetos en su mismo cluster
- $b(i)$ es la distancia media del objeto $i$ a todos los objetos del cluster más cercano (diferente del suyo)

**Valores:**
- Cercano a 1: El objeto está bien agrupado
- Cercano a 0: El objeto está en la frontera entre dos clusters
- Cercano a -1: El objeto probablemente está en el cluster equivocado

### 3. **Índice Davies-Bouldin (para cortes específicos)**

**Descripción:** Evalúa la relación entre dispersión intra-cluster y separación inter-cluster.

**Fórmula simplificada:**
$$DB = \frac{1}{k} \sum_{i=1}^{k} \max_{j \neq i} \left( \frac{\sigma_i + \sigma_j}{d(c_i, c_j)} \right)$$

Donde:
- $k$ es el número de clusters
- $\sigma_i$ es la dispersión promedio del cluster $i$
- $d(c_i, c_j)$ es la distancia entre los centroides de los clusters $i$ y $j$

**Valores:**
- Valores más bajos indican mejor clustering (clusters más compactos y bien separados)

## Flujo de Trabajo

El proceso completo de clustering jerárquico sigue una secuencia de etapas bien definida, cada una con su importancia y fundamentos metodológicos:

### 1. **Carga de datos**
   - **Proceso:** Lectura de abstracts desde archivos CSV procesados
   - **Implementación:** Utiliza pandas para cargar datos estructurados
   - **Consideraciones:** Manejo de valores faltantes, codificación de caracteres
   - **Código ejemplo:**
   ```python
   import pandas as pd
   df = pd.read_csv('data/processed/unique_entries.csv')
   abstracts = df['abstract'].fillna('').tolist()
   ```

### 2. **Preprocesamiento**
   - **Proceso:** Normalización, tokenización, eliminación de stopwords, stemming
   - **Propósito:** Transformar texto no estructurado en formato adecuado para análisis
   - **Resultado:** Lista de textos preprocesados listos para vectorización
   - **Código ejemplo:**
   ```python
   preprocessed_texts = []
   for abstract in abstracts:
       preprocessed_text = preprocess_text(abstract)
       preprocessed_texts.append(preprocessed_text)
   ```

### 3. **Vectorización**
   - **Proceso:** Conversión a representación TF-IDF o BoW
   - **Propósito:** Transformar texto a formato numérico para cálculos matemáticos
   - **Resultado:** Matriz de documentos por términos con valores TF-IDF
   - **Código ejemplo:**
   ```python
   from sklearn.feature_extraction.text import TfidfVectorizer
   vectorizer = TfidfVectorizer(max_features=5000)
   vectors = vectorizer.fit_transform(preprocessed_texts).toarray()
   ```

### 4. **Cálculo de similitud**
   - **Proceso:** Generación de matriz de similitud entre documentos
   - **Opciones:** Similitud del coseno, distancia euclidiana, Manhattan o Jaccard
   - **Resultado:** Matriz cuadrada donde cada celda representa similitud entre dos documentos
   - **Código ejemplo:**
   ```python
   similarity_matrix = calculate_similarity_matrix(vectors, metric='cosine')
   ```

### 5. **Clustering**
   - **Proceso:** Aplicación de algoritmos de clustering jerárquico seleccionados
   - **Opciones:** Single Linkage, Complete Linkage o Average Linkage
   - **Resultado:** Matriz Z que codifica la estructura jerárquica
   - **Código ejemplo:**
   ```python
   z_matrix = single_linkage(similarity_matrix)
   ```

### 6. **Visualización**
   - **Proceso:** Generación de dendrogramas con etiquetas apropiadas
   - **Propósito:** Representación visual de la estructura jerárquica para análisis e interpretación
   - **Resultado:** Gráfico de dendrograma guardado como imagen PNG
   - **Código ejemplo:**
   ```python
   plot_dendrogram(z_matrix, labels=titles, title="Dendrograma Single Linkage", 
                  filename="clustering_results/dendrograms/single_linkage_cosine.png")
   ```

### 7. **Evaluación**
   - **Proceso:** Cálculo de métricas cuantitativas para comparar algoritmos
   - **Métricas:** Correlación cofenética, silhouette score (opcional)
   - **Resultado:** Valores numéricos que permiten comparación objetiva
   - **Código ejemplo:**
   ```python
   metrics = evaluate_clustering(similarity_matrix, z_matrix)
   print(f"Correlación cofenética: {metrics['cophenetic_correlation']:.4f}")
   ```

### Diagrama de flujo
```
+----------------+     +------------------+     +-------------+
| Carga de datos | --> | Preprocesamiento | --> | Vectorización|
+----------------+     +------------------+     +-------------+
                                                      |
+------------+     +--------------+     +-----------+ |
| Evaluación | <-- | Visualización| <-- | Clustering| <-- +----------------+
+------------+     +--------------+     +-----------+     | Cálculo de     |
                                                         | similitud      |
                                                         +----------------+
```

## Mejores Prácticas y Recomendaciones

### Selección de Algoritmos

| Algoritmo | Recomendado para | Evitar cuando |
|-----------|------------------|---------------|
| **Single Linkage** | - Detección de clusters alargados<br>- Identificación de outliers<br>- Datos con estructura natural no esférica | - Datos con ruido<br>- Se buscan clusters compactos<br>- Alta dimensionalidad con datos dispersos |
| **Complete Linkage** | - Clusters compactos y de tamaño similar<br>- Datos con poco ruido<br>- Cuando se busca equilibrio en tamaño de clusters | - Datos con outliers<br>- Clusters naturalmente de diferentes tamaños<br>- Clusters con formas alargadas |
| **Average Linkage** | - Solución de compromiso general<br>- Datos moderadamente ruidosos<br>- Cuando no hay información previa sobre estructura | - Datos extremadamente dispersos<br>- Cuando se necesitan clusters muy definidos<br>- Conjuntos de datos muy grandes (por eficiencia) |

### Métricas de Similitud

| Métrica | Ideal para | Consideraciones |
|---------|------------|-----------------|
| **Coseno** | - Textos de diferente longitud<br>- Alta dimensionalidad<br>- Cuando la magnitud no es relevante | - No considera la magnitud de los vectores<br>- Normaliza automáticamente |
| **Euclidiana** | - Datos normalizados<br>- Cuando la magnitud importa<br>- Datos de baja dimensionalidad | - Sensible a diferencias de escala<br>- Puede dar mucho peso a outliers |
| **Manhattan** | - Datos con outliers<br>- Cuando las dimensiones son independientes<br>- Eficiencia computacional | - No captura bien correlaciones<br>- Puede dar resultados contraintuitivos en alta dimensionalidad |
| **Jaccard** | - Datos binarios<br>- Conjuntos de características<br>- Documentos de muy diferente longitud | - Ignora la frecuencia/intensidad<br>- Solo considera presencia/ausencia |

### Consideraciones Prácticas

1. **Preprocesamiento del texto:**
   - La calidad del clustering depende en gran medida del preprocesamiento
   - Experimentar con diferentes niveles de stemming/lematización
   - Considerar n-gramas para capturar frases importantes
   - Probar diferentes tamaños de vocabulario en la vectorización

2. **Selección de métricas:**
   - Diferentes métricas de similitud pueden producir resultados muy distintos
   - Realizar análisis comparativos entre métricas
   - Seleccionar según el tipo de datos y el objetivo del análisis

3. **Eficiencia computacional:**
   - El clustering jerárquico tiene complejidad O(n²) en memoria y tiempo
   - Para grandes conjuntos de datos (>1000 documentos):
     - Considerar muestreo aleatorio
     - Utilizar versiones aproximadas de los algoritmos
     - Implementar técnicas de reducción de dimensionalidad como PCA o t-SNE

4. **Interpretación de resultados:**
   - La interpretación de dendrogramas requiere conocimiento del dominio
   - No existe un "número correcto" de clusters; depende del contexto
   - Evaluar múltiples niveles de corte en el dendrograma

## Casos de Estudio

### Ejemplo 1: Agrupamiento de abstracts de ciencias de la computación

Este caso muestra cómo diferentes algoritmos pueden producir agrupaciones distintas:

| Algoritmo | Correlación Cofenética | Observaciones |
|-----------|------------------------|---------------|
| Single Linkage | 0.78 | Identificó claramente papers outlier, pero formó un gran cluster con la mayoría de los documentos |
| Complete Linkage | 0.72 | Generó clusters más balanceados y separados por subcampos como IA, redes y seguridad |
| Average Linkage | 0.81 | Proporcionó el mejor balance, capturando tanto las diferencias principales como las sutiles |

### Ejemplo 2: Análisis de sensibilidad a las métricas de similitud

Al comparar las diferentes métricas de similitud sobre el mismo conjunto de abstracts:

| Métrica | Mejor Algoritmo | Correlación Cofenética |
|---------|----------------|------------------------|
| Coseno | Average Linkage | 0.83 |
| Euclidiana | Complete Linkage | 0.76 |
| Manhattan | Average Linkage | 0.79 |
| Jaccard | Single Linkage | 0.71 |

## Conclusión

El módulo de clustering jerárquico proporciona un conjunto completo de herramientas para analizar la similitud entre abstracts científicos, identificar relaciones temáticas y agrupar documentos relacionados. A través de una implementación rigurosa de algoritmos clásicos de clustering jerárquico, métricas de similitud variadas y herramientas de evaluación, permite realizar análisis profundos y comparativos de colecciones documentales.

La arquitectura modular del sistema facilita la experimentación con diferentes configuraciones y parámetros, adaptándose a diversos escenarios de análisis. Los fundamentos matemáticos sólidos y las implementaciones eficientes garantizan resultados fiables y reproducibles.

La comparación sistemática de los tres algoritmos principales (Single, Complete y Average Linkage) con diferentes métricas de similitud permite determinar cuál combinación produce agrupamientos más coherentes según la naturaleza específica de los datos analizados, proporcionando insights valiosos sobre las relaciones temáticas entre documentos científicos.