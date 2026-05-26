# Documentación: Módulo de Ordenamiento de Datos Bibliográficos

## Introducción

El módulo de ordenamiento es una parte fundamental del sistema de análisis de artículos científicos. Está diseñado para proporcionar herramientas de clasificación y análisis de datos bibliográficos utilizando diversos algoritmos de ordenamiento, cada uno con sus características particulares de eficiencia y comportamiento. 

Este documento detalla los fundamentos teóricos, la implementación técnica y las características de uso de este módulo.

## Objetivos del Módulo

- Implementar una variedad de algoritmos de ordenamiento con diferentes complejidades temporales
- Permitir la ordenación eficiente de datos bibliográficos por diferentes criterios
- Facilitar el análisis comparativo de la eficiencia de los algoritmos implementados
- Proporcionar herramientas para análisis estadísticos de los datos bibliográficos

## Estructura del Módulo

El módulo está organizado en los siguientes componentes principales:

```
src/sorting/
├── __init__.py         # Exporta las funciones principales
├── algorithms.py       # Implementación de algoritmos de ordenamiento
├── utils.py            # Funciones auxiliares y utilidades
├── main.py             # Interfaz de línea de comandos y lógica principal
└── analysis.py         # Herramientas de análisis comparativo
```

## Algoritmos Implementados

Se han implementado 12 algoritmos de ordenamiento, cada uno con diferentes complejidades y características:

### 1. TimSort - O(n log n)

**Fundamento matemático:**
TimSort es un algoritmo híbrido que combina Merge Sort y Insertion Sort, diseñado para ser eficiente en datos del mundo real.

**Implementación:**
```python
def tim_sort(arr: List[Dict], key_fn: Callable[[Dict], Any], reverse: bool = False) -> List[Dict]:
    """
    Implementación de TimSort, un algoritmo híbrido que combina Merge Sort y Insertion Sort.
    Complejidad: O(n log n) en el peor caso.
    """
    # Python usa TimSort internamente, así que solo llamamos a sorted
    return sorted(arr, key=key_fn, reverse=reverse)
```

**Características:**
- Mejor complejidad de caso: O(n)
- Peor complejidad de caso: O(n log n)
- Complejidad promedio: O(n log n)
- Estabilidad: Estable
- Método: Hibridación

### 2. Comb Sort - O(n log n) a O(n²)

**Fundamento matemático:**
Comb Sort mejora el Bubble Sort utilizando un factor de reducción para el espacio entre elementos comparados. El factor típico es 1.3, derivado empíricamente para ofrecer rendimiento óptimo.

**Implementación:**
```python
def comb_sort(arr: List[Dict], key_fn: Callable[[Dict], Any], reverse: bool = False) -> List[Dict]:
    """
    Implementación del algoritmo Comb Sort, una mejora del Bubble Sort.
    Complejidad: O(n log n) en el mejor caso, O(n²) en el peor caso.
    """
    result = arr.copy()
    n = len(result)
    gap = n
    shrink = 1.3  # Factor de reducción
    sorted = False
    
    while not sorted:
        # Actualizar el gap
        gap = int(gap / shrink)
        if gap <= 1:
            gap = 1
            sorted = True
        
        for i in range(n - gap):
            # Comparación adaptada según el orden (ascendente/descendente)
            if (key_fn(result[i]) > key_fn(result[i + gap])) != reverse:
                # Intercambiar elementos
                result[i], result[i + gap] = result[i + gap], result[i]
                sorted = False
    
    return result
```

**Características:**
- Mejor complejidad de caso: O(n log n)
- Peor complejidad de caso: O(n²)
- Complejidad promedio: O(n²)
- Estabilidad: No estable
- Método: Intercambio

### 3. Selection Sort - O(n²)

**Fundamento matemático:**
Selection Sort divide la lista en una parte ordenada y otra sin ordenar. En cada iteración, busca el elemento mínimo/máximo en la parte no ordenada y lo añade al final de la parte ordenada.

**Implementación:**
```python
def selection_sort(arr: List[Dict], key_fn: Callable[[Dict], Any], reverse: bool = False) -> List[Dict]:
    """
    Implementación del algoritmo Selection Sort.
    Complejidad: O(n²) en todos los casos.
    """
    result = arr.copy()
    n = len(result)
    
    for i in range(n):
        # Encontrar el índice del elemento mínimo/máximo restante
        idx_extreme = i
        for j in range(i + 1, n):
            # Comparación adaptada según el orden (ascendente/descendente)
            if (key_fn(result[j]) < key_fn(result[idx_extreme])) != reverse:
                idx_extreme = j
        
        # Intercambiar el elemento encontrado con el elemento en la posición i
        result[i], result[idx_extreme] = result[idx_extreme], result[i]
    
    return result
```

**Características:**
- Mejor complejidad de caso: O(n²)
- Peor complejidad de caso: O(n²)
- Complejidad promedio: O(n²)
- Estabilidad: No estable
- Método: Selección

### 4. Tree Sort - O(n log n) a O(n²)

**Fundamento matemático:**
Tree Sort utiliza un árbol binario de búsqueda (BST) para ordenar elementos. La complejidad depende del balance del árbol.

**Implementación:**
```python
def tree_sort(arr: List[Dict], key_fn: Callable[[Dict], Any], reverse: bool = False) -> List[Dict]:
    """
    Implementación de Tree Sort usando un Binary Search Tree (BST).
    Complejidad: O(n log n) en el caso promedio, O(n²) en el peor caso.
    """
    class Node:
        def __init__(self, data):
            self.data = data
            self.left = None
            self.right = None
    
    def insert(root, data):
        if root is None:
            return Node(data)
        
        if (key_fn(data) < key_fn(root.data)) != reverse:
            root.left = insert(root.left, data)
        else:
            root.right = insert(root.right, data)
        
        return root
    
    def in_order(root, result):
        if root:
            in_order(root.left, result)
            result.append(root.data)
            in_order(root.right, result)
    
    # Construir el BST
    root = None
    for item in arr:
        root = insert(root, item)
    
    # Recorrer el BST en orden para obtener la lista ordenada
    result = []
    in_order(root, result)
    
    return result
```

**Características:**
- Mejor complejidad de caso: O(n log n)
- Peor complejidad de caso: O(n²) (árbol desbalanceado)
- Complejidad promedio: O(n log n)
- Estabilidad: No estable
- Método: Inserción en árbol

### 5. Pigeonhole Sort - O(n + range)

**Fundamento matemático:**
Pigeonhole Sort utiliza la idea de asignar "casillas" para cada valor posible en el rango de datos y luego colocar cada elemento en su casilla correspondiente. Su eficiencia depende del rango de valores.

**Características:**
- Mejor complejidad de caso: O(n + range)
- Peor complejidad de caso: O(n + range)
- Complejidad promedio: O(n + range)
- Estabilidad: Estable
- Método: Distribución

### 6. Bucket Sort - O(n + k)

**Fundamento matemático:**
Bucket Sort distribuye los elementos en buckets (contenedores) según su valor, luego ordena cada bucket y finalmente concatena todos los buckets ordenados.

**Características:**
- Mejor complejidad de caso: O(n+k)
- Peor complejidad de caso: O(n²)
- Complejidad promedio: O(n+k)
- Estabilidad: Depende del algoritmo usado para ordenar los buckets
- Método: Distribución

### 7. QuickSort - O(n log n) a O(n²)

**Fundamento matemático:**
QuickSort utiliza la estrategia de "dividir y conquistar", seleccionando un elemento pivot y particionando el array alrededor del pivot.

**Características:**
- Mejor complejidad de caso: O(n log n)
- Peor complejidad de caso: O(n²)
- Complejidad promedio: O(n log n)
- Estabilidad: No estable
- Método: Particionamiento

### 8. HeapSort - O(n log n)

**Fundamento matemático:**
HeapSort utiliza una estructura de datos de heap (montículo) para ordenar elementos. Construye un max-heap (para orden ascendente) o min-heap (para orden descendente) y extrae repetidamente el elemento raíz.

**Características:**
- Mejor complejidad de caso: O(n log n)
- Peor complejidad de caso: O(n log n)
- Complejidad promedio: O(n log n)
- Estabilidad: No estable
- Método: Selección basada en heap

### 9. Bitonic Sort - O(n log² n)

**Fundamento matemático:**
Bitonic Sort está diseñado para trabajar en arquitecturas paralelas. Construye una secuencia bitónica (que primero aumenta y luego disminuye, o viceversa) y luego la ordena.

**Características:**
- Mejor complejidad de caso: O(n log² n)
- Peor complejidad de caso: O(n log² n)
- Complejidad promedio: O(n log² n)
- Estabilidad: No estable
- Método: Intercambios paralelos

### 10. Gnome Sort - O(n²)

**Fundamento matemático:**
Gnome Sort es similar a Insertion Sort pero mueve elementos a su posición correcta mediante una serie de intercambios. Su nombre viene de la analogía con un gnomo de jardín que reordena macetas.

**Características:**
- Mejor complejidad de caso: O(n)
- Peor complejidad de caso: O(n²)
- Complejidad promedio: O(n²)
- Estabilidad: Estable
- Método: Intercambios

### 11. Binary Insertion Sort - O(n²)

**Fundamento matemático:**
Binary Insertion Sort mejora el Insertion Sort utilizando búsqueda binaria para encontrar la posición correcta de inserción, reduciendo el número de comparaciones.

**Características:**
- Mejor complejidad de caso: O(n log n) para comparaciones
- Peor complejidad de caso: O(n²) para movimientos
- Complejidad promedio: O(n²)
- Estabilidad: Estable
- Método: Inserción con búsqueda binaria

### 12. Radix Sort - O(nk)

**Fundamento matemático:**
Radix Sort ordena los números procesando cada dígito por separado, de derecha a izquierda (LSD) o de izquierda a derecha (MSD). Su complejidad es O(nk), donde k es el número de dígitos.

**Características:**
- Mejor complejidad de caso: O(nk)
- Peor complejidad de caso: O(nk)
- Complejidad promedio: O(nk)
- Estabilidad: Estable
- Método: Distribución por dígitos

## Manejo de Datos Bibliográficos

### Modelo de Datos

El módulo trabaja con datos bibliográficos en formato de diccionarios con la siguiente estructura:
```python
{
    'year': 2020,  # Año de publicación (número o string)
    'title': 'Título del artículo',  # Título del artículo
    'author': 'Nombre del autor',    # Autores
    'booktitle': 'Título del libro', # Publicación o conferencia
    'publisher': 'Editorial'         # Editorial
    # Otros campos opcionales...
}
```

### Función de Clave

Para permitir flexibilidad en el criterio de ordenamiento, se utiliza una función de clave que extrae los valores relevantes de cada elemento:

```python
def get_key_function(primary_key='year', secondary_key='title'):
    """
    Crea una función para extraer la clave compuesta de ordenamiento.
    Prioriza el primary_key y en caso de empate, utiliza el secondary_key.
    """
    def key_function(item):
        # Obtener valor primario (con manejo de tipos)
        primary_val = item.get(primary_key, None)
        
        # Manejar valores None
        if primary_val is None:
            primary_val = '' if secondary_key == 'title' else 0
        
        # Intentar convertir a número si es posible
        if isinstance(primary_val, str) and primary_key == 'year':
            try:
                primary_val = float(primary_val)
            except (ValueError, TypeError):
                primary_val = 0
        
        # Obtener valor secundario
        secondary_val = item.get(secondary_key, '')
        if secondary_val is None:
            secondary_val = ''
            
        # Normalizar texto para ordenamiento consistente
        if isinstance(secondary_val, str):
            secondary_val = secondary_val.lower()
            
        return (primary_val, secondary_val)
    
    return key_function
```

## Análisis Comparativo de Algoritmos

### Metodología de Comparación

El módulo incluye una función `compare_sorting_algorithms()` que:

1. Ejecuta todos los algoritmos implementados sobre la misma muestra de datos
2. Mide el tiempo de ejecución de cada algoritmo
3. Genera un gráfico comparativo y un informe detallado

### Implementación Técnica

```python
def compare_sorting_algorithms(data: List[Dict], max_algorithms: int = None, use_all_data: bool = False) -> Tuple[str, str]:
    """
    Compara el tiempo de ejecución de todos los algoritmos de ordenamiento
    y genera un gráfico comparativo.
    
    Args:
        data: Lista de diccionarios con los datos a ordenar
        max_algorithms: Número máximo de algoritmos a comparar (opcional)
        use_all_data: Si es True, usa todos los registros sin importar la cantidad.
                      Si es False, limita a 1000 registros para mayor rapidez.
    """
    # Determinar si usar todos los datos o una muestra limitada
    if use_all_data:
        # Usar todos los registros disponibles
        sample_data = data.copy()
        sample_size = len(data)
    else:
        # Limitar a 1000 registros para mayor rapidez
        sample_size = min(1000, len(data))
        sample_data = data[:sample_size] if len(data) > sample_size else data.copy()
    
    # Lista para almacenar resultados
    results = []
    
    # Medir tiempo para cada algoritmo
    for name, info in algorithms:
        # Medir tiempo de ejecución
        execution_time, _ = measure_sorting_time(
            info['function'], sample_data, key_fn, reverse=False
        )
        
        # Almacenar resultados
        results.append({
            'algorithm': name.capitalize(),
            'complexity': info['complexity'],
            'time': execution_time,
            'data_size': sample_size
        })
    
    # Generar visualizaciones y reportes
    # ...
```

### Medición de Rendimiento

La medición del tiempo de ejecución se realiza mediante:

```python
def measure_sorting_time(sort_function, data, key_fn, reverse=False):
    """
    Mide el tiempo que tarda un algoritmo de ordenamiento en ejecutarse.
    """
    start_time = time.time()
    sorted_data = sort_function(data, key_fn, reverse)
    end_time = time.time()
    
    return end_time - start_time, sorted_data
```

### Visualización de Resultados

Los resultados se visualizan mediante un gráfico de barras que muestra:

- Nombre de cada algoritmo
- Tiempo de ejecución en segundos
- Complejidad algorítmica
- Eficiencia relativa respecto al algoritmo más rápido

```python
# Crear gráfico de barras
bars = plt.bar(algorithms, times, color=colors)
plt.xlabel('Algoritmo de ordenamiento')
plt.ylabel('Tiempo de ejecución (segundos)')
plt.title('Comparación de tiempos de ejecución entre algoritmos de ordenamiento')
```

## Análisis de Autores

### Metodología de Análisis

La función `analyze_top_authors()` realiza:

1. Extracción de nombres de autores de cada entrada bibliográfica
2. Normalización de los nombres para manejar diferentes formatos
3. Conteo de frecuencia de cada autor
4. Generación de visualización con los 15 autores más frecuentes

### Extracción de Autores

```python
def extract_authors(entry: Dict) -> List[str]:
    """
    Extrae y normaliza los nombres de los autores de una entrada bibliográfica.
    """
    authors = []
    
    # Obtener texto de autores
    author_text = entry.get('author', '')
    if not author_text or not isinstance(author_text, str):
        return []
    
    # Dividir por 'and' para separar autores
    author_list = author_text.split(' and ')
    
    for author in author_list:
        # Normalizar formato
        author = author.strip()
        if author:
            # Extraer apellido y primera inicial
            parts = author.split(', ')
            if len(parts) >= 2:
                last_name = parts[0].strip()
                first_name = parts[1].split()[0] if parts[1].split() else ""
                
                # Normalizar nombre
                normalized = f"{last_name}, {first_name[0]}." if first_name else last_name
                authors.append(normalized)
            else:
                # Si no tiene el formato apellido, nombre
                authors.append(author)
    
    return authors
```

### Análisis de Frecuencia

```python
def analyze_top_authors(data: List[Dict], num_authors: int = 15) -> Tuple[str, str]:
    """
    Analiza los autores con más publicaciones y genera un gráfico.
    """
    # Extraer todos los autores
    all_authors = []
    for entry in data:
        authors = extract_authors(entry)
        all_authors.extend(authors)
    
    # Contar frecuencia de cada autor
    author_counts = Counter(all_authors)
    
    # Obtener los N autores más frecuentes
    top_authors = author_counts.most_common(num_authors)
    
    # Generar visualización...
```

### Visualización de Resultados

La visualización se realiza mediante un gráfico de barras horizontales:

```python
# Crear gráfico
plt.figure(figsize=(12, 8))
bars = plt.barh(authors[::-1], counts[::-1], color='skyblue')  # Invertir para mostrar de mayor a menor

plt.xlabel('Número de publicaciones')
plt.ylabel('Autor')
plt.title(f'Top {num_authors} autores con más publicaciones')
```

## Interfaz de Usuario y Flujo de Trabajo

El módulo implementa una interfaz de línea de comandos con tres opciones principales:

1. **Ordenar datos con un algoritmo específico**
   - Permite seleccionar un algoritmo de ordenamiento
   - Configura el orden (ascendente/descendente)
   - Genera un informe de rendimiento y visualización

2. **Comparar tiempos de ejecución de algoritmos**
   - Permite elegir entre usar todos los datos o una muestra limitada
   - Ejecuta todos los algoritmos sobre el conjunto de datos seleccionado
   - Muestra comparativa de tiempos de ejecución
   - Genera gráfico de barras y reporte detallado

3. **Mostrar top 15 autores por número de publicaciones**
   - Analiza la frecuencia de aparición de autores
   - Muestra los 15 autores con más publicaciones
   - Genera gráfico de barras horizontales y reporte

### Opciones de Tamaño de Datos

Al comparar algoritmos, el usuario puede elegir entre:

1. **Muestra limitada (1000 registros)**
   - Más rápido, ideal para pruebas y demostraciones
   - Adecuado para algoritmos con complejidad O(n²)
   - Proporciona resultados comparativos en menos tiempo

2. **Conjunto completo de datos**
   - Más preciso, usa todos los registros disponibles
   - Permite medir el rendimiento real con el dataset completo
   - Puede tardar significativamente más tiempo en algoritmos de alta complejidad

### Flujo de Datos

```
Cargar datos CSV → Preprocesar datos → Seleccionar operación → Ejecutar algoritmos → Generar informes y visualizaciones
```

## Consideraciones Técnicas

1. **Manejo de Tipos**: El módulo incluye lógica robusta para manejar diferentes tipos de datos (números, strings, valores faltantes)

2. **Eficiencia**: Los algoritmos están implementados con consideraciones de rendimiento, como limitar el tamaño de la muestra para algoritmos de alta complejidad

3. **Estabilidad**: Se presta atención a la estabilidad de los algoritmos, asegurando que el orden relativo de elementos con el mismo valor de clave se mantenga cuando sea importante

4. **Visualización**: Se generan gráficos informativos con detalles relevantes como complejidad algorítmica y tiempos de ejecución

## Conclusión

El módulo de ordenamiento proporciona una plataforma sólida para el análisis de datos bibliográficos mediante diversos algoritmos de ordenamiento. La implementación permite no solo la clasificación eficiente de los datos, sino también el análisis comparativo del rendimiento algorítmico y el estudio estadístico de los patrones de autoría en el conjunto de datos.

La estructura modular facilita la extensión con nuevos algoritmos y métricas de rendimiento, así como la integración con otros componentes del sistema de análisis.

---

## Referencias

- Cormen, T. H., Leiserson, C. E., Rivest, R. L., & Stein, C. (2009). *Introduction to Algorithms*. MIT Press.
- Knuth, D. E. (1998). *The Art of Computer Programming, Volume 3: Sorting and Searching*. Addison-Wesley.
- Sedgewick, R., & Wayne, K. (2011). *Algorithms*. Addison-Wesley.