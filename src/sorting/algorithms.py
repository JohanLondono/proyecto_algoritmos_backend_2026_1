"""
Módulo de algoritmos de ordenamiento para el proyecto de análisis de algoritmos.
Implementa varios algoritmos de ordenamiento con sus complejidades algorítmicas.
"""

import math
import heapq
from typing import List, Dict, Any, Union, Tuple, Callable


# 1. TimSort O(n log n)
def tim_sort(arr: List[Dict], key_fn: Callable[[Dict], Any], reverse: bool = False) -> List[Dict]:
    """
    Implementación de TimSort, un algoritmo híbrido que combina Merge Sort y Insertion Sort.
    Complejidad: O(n log n) en el peor caso.
    
    Args:
        arr: Lista de diccionarios a ordenar
        key_fn: Función que extrae la clave por la que se ordenará
        reverse: Si es True, ordena en orden descendente
        
    Returns:
        Lista ordenada
    """
    # Python usa TimSort internamente, así que solo llamamos a sorted
    return sorted(arr, key=key_fn, reverse=reverse)


# 2. Comb Sort O(n log n) - O(n²)
def comb_sort(arr: List[Dict], key_fn: Callable[[Dict], Any], reverse: bool = False) -> List[Dict]:
    """
    Implementación del algoritmo Comb Sort, una mejora del Bubble Sort.
    Complejidad: Entre O(n log n) y O(n²) dependiendo de los datos.
    
    Args:
        arr: Lista de diccionarios a ordenar
        key_fn: Función que extrae la clave por la que se ordenará
        reverse: Si es True, ordena en orden descendente
        
    Returns:
        Lista ordenada
    """
    result = arr.copy()
    n = len(result)
    gap = n
    shrink = 1.3
    sorted_flag = False
    
    while not sorted_flag:
        # Actualizar el gap
        gap = int(gap / shrink)
        if gap <= 1:
            gap = 1
            sorted_flag = True
        
        i = 0
        while i + gap < n:
            if (key_fn(result[i]) > key_fn(result[i + gap])) != reverse:
                result[i], result[i + gap] = result[i + gap], result[i]
                sorted_flag = False
            i += 1
    
    return result


# 3. Selection Sort O(n²)
def selection_sort(arr: List[Dict], key_fn: Callable[[Dict], Any], reverse: bool = False) -> List[Dict]:
    """
    Implementación del algoritmo Selection Sort.
    Complejidad: O(n²) en todos los casos.
    
    Args:
        arr: Lista de diccionarios a ordenar
        key_fn: Función que extrae la clave por la que se ordenará
        reverse: Si es True, ordena en orden descendente
        
    Returns:
        Lista ordenada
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


# 4. Tree Sort O(n log n) - O(n²)
def tree_sort(arr: List[Dict], key_fn: Callable[[Dict], Any], reverse: bool = False) -> List[Dict]:
    """
    Implementación de Tree Sort usando un Binary Search Tree (BST).
    Complejidad: O(n log n) en el caso promedio, O(n²) en el peor caso.
    
    Args:
        arr: Lista de diccionarios a ordenar
        key_fn: Función que extrae la clave por la que se ordenará
        reverse: Si es True, ordena en orden descendente
        
    Returns:
        Lista ordenada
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


# 5. Pigeonhole Sort O(n + range)
def pigeonhole_sort(arr: List[Dict], key_fn: Callable[[Dict], Any], reverse: bool = False) -> List[Dict]:
    """
    Implementación de Pigeonhole Sort.
    Complejidad: O(n + range) donde range es la diferencia entre el valor máximo y mínimo.
    Funciona mejor cuando los valores de las claves son enteros en un rango pequeño.
    
    Args:
        arr: Lista de diccionarios a ordenar
        key_fn: Función que extrae la clave por la que se ordenará
        reverse: Si es True, ordena en orden descendente
        
    Returns:
        Lista ordenada
    """
    # Este algoritmo funciona mejor con enteros, así que manejamos casos especiales
    if not arr:
        return []
    
    try:
        # Filtrar elementos para asegurar que tenemos valores numéricos
        numeric_items = []
        non_numeric_items = []
        
        for item in arr:
            key_val = key_fn(item)
            if isinstance(key_val, (int, float)) and not isinstance(key_val, bool) and not math.isnan(key_val):
                numeric_items.append(item)
            else:
                non_numeric_items.append(item)
        
        # Si no hay elementos numéricos, usar TimSort
        if not numeric_items:
            return tim_sort(arr, key_fn, reverse)
        
        # Encontrar el valor máximo y mínimo
        min_val = key_fn(min(numeric_items, key=key_fn))
        max_val = key_fn(max(numeric_items, key=key_fn))
        
        # Si el rango es muy grande, usar otro algoritmo
        range_val = int(max_val - min_val + 1)
        if range_val > 10000:  # Umbral arbitrario
            return tim_sort(arr, key_fn, reverse)
        
        # Crear las "casillas" (pigeonholes)
        holes = [[] for _ in range(range_val)]
        
        # Colocar elementos en sus casillas
        for item in numeric_items:
            try:
                idx = int(key_fn(item) - min_val)
                if 0 <= idx < range_val:  # Verificar índice en rango
                    holes[idx].append(item)
                else:
                    non_numeric_items.append(item)  # Tratar como no numérico si hay problemas
            except (TypeError, ValueError):
                non_numeric_items.append(item)  # Tratar como no numérico si hay problemas
        
        # Recoger los elementos de las casillas
        result = []
        if reverse:
            for i in range(range_val - 1, -1, -1):
                result.extend(holes[i])
            # Añadir elementos no numéricos al principio si es descendente
            result = non_numeric_items + result
        else:
            for i in range(range_val):
                result.extend(holes[i])
            # Añadir elementos no numéricos al final si es ascendente
            result = result + non_numeric_items
        
        return result
    except Exception:
        # En caso de cualquier error, recurrir a TimSort
        return tim_sort(arr, key_fn, reverse)


# 6. Bucket Sort O(n + k)
def bucket_sort(arr: List[Dict], key_fn: Callable[[Dict], Any], reverse: bool = False, num_buckets: int = 10) -> List[Dict]:
    """
    Implementación de Bucket Sort.
    Complejidad: O(n + k) donde k es el número de buckets.
    
    Args:
        arr: Lista de diccionarios a ordenar
        key_fn: Función que extrae la clave por la que se ordenará
        reverse: Si es True, ordena en orden descendente
        num_buckets: Número de cubetas a usar
        
    Returns:
        Lista ordenada
    """
    if not arr:
        return []
    
    try:
        # Filtrar elementos para asegurar que tenemos valores numéricos
        numeric_items = []
        non_numeric_items = []
        
        for item in arr:
            try:
                key_val = key_fn(item)
                if isinstance(key_val, (int, float)) and not isinstance(key_val, bool) and not math.isnan(key_val):
                    numeric_items.append(item)
                else:
                    non_numeric_items.append(item)
            except (TypeError, ValueError, AttributeError):
                non_numeric_items.append(item)
        
        # Si no hay elementos numéricos, usar TimSort
        if not numeric_items:
            return tim_sort(arr, key_fn, reverse)
        
        # Encontrar el valor máximo y mínimo
        min_val = key_fn(min(numeric_items, key=key_fn))
        max_val = key_fn(max(numeric_items, key=key_fn))
        
        # Calcular el rango para cada cubeta
        range_val = max_val - min_val
        if range_val == 0:  # Todos los elementos son iguales
            # Si todos son iguales, simplemente combinamos con los no numéricos
            if reverse:
                return non_numeric_items + numeric_items
            else:
                return numeric_items + non_numeric_items
        
        # Crear las cubetas
        buckets = [[] for _ in range(num_buckets)]
        
        # Colocar elementos en sus cubetas
        for item in numeric_items:
            try:
                # Fórmula para determinar en qué cubeta va cada elemento
                bucket_idx = min(int((key_fn(item) - min_val) / range_val * (num_buckets - 1)), num_buckets - 1)
                if 0 <= bucket_idx < num_buckets:  # Verificar índice en rango
                    buckets[bucket_idx].append(item)
                else:
                    non_numeric_items.append(item)
            except (TypeError, ValueError):
                non_numeric_items.append(item)
        
        # Ordenar cada cubeta y combinarlas
        result = []
        if reverse:
            for i in range(num_buckets - 1, -1, -1):
                # Ordenar cada cubeta
                buckets[i] = sorted(buckets[i], key=key_fn, reverse=reverse)
                result.extend(buckets[i])
            # Añadir elementos no numéricos al principio si es descendente
            result = non_numeric_items + result
        else:
            for i in range(num_buckets):
                # Ordenar cada cubeta
                buckets[i] = sorted(buckets[i], key=key_fn, reverse=reverse)
                result.extend(buckets[i])
            # Añadir elementos no numéricos al final si es ascendente
            result = result + non_numeric_items
        
        return result
    except Exception:
        # En caso de cualquier error, recurrir a TimSort
        return tim_sort(arr, key_fn, reverse)


# 7. QuickSort O(n log n) - O(n²)
def quick_sort(arr: List[Dict], key_fn: Callable[[Dict], Any], reverse: bool = False) -> List[Dict]:
    """
    Implementación del algoritmo QuickSort.
    Complejidad: O(n log n) en el caso promedio, O(n²) en el peor caso.
    
    Args:
        arr: Lista de diccionarios a ordenar
        key_fn: Función que extrae la clave por la que se ordenará
        reverse: Si es True, ordena en orden descendente
        
    Returns:
        Lista ordenada
    """
    if len(arr) <= 1:
        return arr.copy()
    
    result = arr.copy()
    
    def _quick_sort(arr, low, high):
        if low < high:
            pi = _partition(arr, low, high)
            _quick_sort(arr, low, pi - 1)
            _quick_sort(arr, pi + 1, high)
    
    def _partition(arr, low, high):
        # Seleccionar pivote (elemento en la posición high)
        pivot = key_fn(arr[high])
        
        i = low - 1
        
        for j in range(low, high):
            # Si el elemento actual es menor (o mayor si es reverso) que el pivote
            if (key_fn(arr[j]) <= pivot) != reverse:
                # Incrementar el índice del elemento menor
                i += 1
                arr[i], arr[j] = arr[j], arr[i]
        
        # Intercambiar el pivote con el elemento en la posición i+1
        arr[i + 1], arr[high] = arr[high], arr[i + 1]
        
        return i + 1
    
    _quick_sort(result, 0, len(result) - 1)
    
    return result


# 8. HeapSort O(n log n)
def heap_sort(arr: List[Dict], key_fn: Callable[[Dict], Any], reverse: bool = False) -> List[Dict]:
    """
    Implementación del algoritmo HeapSort.
    Complejidad: O(n log n) en todos los casos.
    
    Args:
        arr: Lista de diccionarios a ordenar
        key_fn: Función que extrae la clave por la que se ordenará
        reverse: Si es True, ordena en orden descendente
        
    Returns:
        Lista ordenada
    """
    result = arr.copy()
    n = len(result)
    
    # Función para heapify un subárbol con raíz en idx
    def heapify(arr, n, idx):
        # Inicializar el mayor/menor como raíz
        largest = idx
        left = 2 * idx + 1
        right = 2 * idx + 2
        
        # Ver si el hijo izquierdo de la raíz existe y es mayor que la raíz
        if left < n:
            comp = key_fn(arr[left]) > key_fn(arr[largest])
            if not reverse and comp or reverse and not comp:
                largest = left
        
        # Ver si el hijo derecho de la raíz existe y es mayor que la raíz
        if right < n:
            comp = key_fn(arr[right]) > key_fn(arr[largest])
            if not reverse and comp or reverse and not comp:
                largest = right
        
        # Cambiar la raíz si es necesario
        if largest != idx:
            arr[idx], arr[largest] = arr[largest], arr[idx]
            heapify(arr, n, largest)
    
    # Construir un maxheap
    for i in range(n // 2 - 1, -1, -1):
        heapify(result, n, i)
    
    # Extraer elementos uno por uno
    for i in range(n - 1, 0, -1):
        result[i], result[0] = result[0], result[i]  # swap
        heapify(result, i, 0)
    
    if reverse:
        result.reverse()
    
    return result


# 9. Bitonic Sort O(n log² n)
def bitonic_sort(arr: List[Dict], key_fn: Callable[[Dict], Any], reverse: bool = False) -> List[Dict]:
    """
    Implementación del algoritmo Bitonic Sort.
    Complejidad: O(n log² n).
    Nota: Bitonic Sort funciona solo cuando la longitud es potencia de 2.
    
    Args:
        arr: Lista de diccionarios a ordenar
        key_fn: Función que extrae la clave por la que se ordenará
        reverse: Si es True, ordena en orden descendente
        
    Returns:
        Lista ordenada
    """
    # Si la longitud no es potencia de 2, usamos otro algoritmo
    n = len(arr)
    if n == 0:
        return []
    
    # Comprobar si n es potencia de 2
    if n & (n - 1) != 0:
        return tim_sort(arr, key_fn, reverse)
    
    result = arr.copy()
    
    def compare_and_swap(i, j, dir):
        if dir == (key_fn(result[i]) > key_fn(result[j])):
            result[i], result[j] = result[j], result[i]
    
    def bitonic_merge(low, cnt, direction):
        if cnt > 1:
            k = cnt // 2
            for i in range(low, low + k):
                compare_and_swap(i, i + k, direction)
            bitonic_merge(low, k, direction)
            bitonic_merge(low + k, k, direction)
    
    def bitonic_sort_recursive(low, cnt, direction):
        if cnt > 1:
            k = cnt // 2
            # Ordenar en dirección ascendente
            bitonic_sort_recursive(low, k, True)
            # Ordenar en dirección descendente
            bitonic_sort_recursive(low + k, k, False)
            # Mezclar toda la secuencia en la dirección especificada
            bitonic_merge(low, cnt, direction)
    
    # Llamada inicial con dirección según el parámetro reverse
    bitonic_sort_recursive(0, n, not reverse)
    
    return result


# 10. Gnome Sort O(n²)
def gnome_sort(arr: List[Dict], key_fn: Callable[[Dict], Any], reverse: bool = False) -> List[Dict]:
    """
    Implementación del algoritmo Gnome Sort.
    Complejidad: O(n²) en el peor caso.
    
    Args:
        arr: Lista de diccionarios a ordenar
        key_fn: Función que extrae la clave por la que se ordenará
        reverse: Si es True, ordena en orden descendente
        
    Returns:
        Lista ordenada
    """
    result = arr.copy()
    n = len(result)
    index = 0
    
    while index < n:
        if index == 0:
            index += 1
        
        if index >= n:
            break
            
        # Comparación adaptada según el orden (ascendente/descendente)
        if (key_fn(result[index]) < key_fn(result[index - 1])) != reverse:
            # Intercambiar elementos
            result[index], result[index - 1] = result[index - 1], result[index]
            index -= 1  # Retroceder para verificar elementos previos
        else:
            index += 1  # Avanzar al siguiente elemento
    
    return result


# 11. Binary Insertion Sort O(n²)
def binary_insertion_sort(arr: List[Dict], key_fn: Callable[[Dict], Any], reverse: bool = False) -> List[Dict]:
    """
    Implementación del algoritmo Binary Insertion Sort.
    Complejidad: O(n²) para mover elementos, O(n log n) para comparaciones.
    
    Args:
        arr: Lista de diccionarios a ordenar
        key_fn: Función que extrae la clave por la que se ordenará
        reverse: Si es True, ordena en orden descendente
        
    Returns:
        Lista ordenada
    """
    result = arr.copy()
    
    for i in range(1, len(result)):
        key = result[i]
        key_value = key_fn(key)
        
        # Uso de búsqueda binaria para encontrar la posición correcta
        left, right = 0, i - 1
        while left <= right:
            mid = (left + right) // 2
            if (key_value < key_fn(result[mid])) != reverse:
                right = mid - 1
            else:
                left = mid + 1
        
        # Mover todos los elementos que son mayores que la clave
        # (o menores si es reverso) una posición adelante
        for j in range(i - 1, left - 1, -1):
            result[j + 1] = result[j]
        
        result[left] = key
    
    return result


# 12. RadixSort O(nk)
def radix_sort(arr: List[Dict], key_fn: Callable[[Dict], Any], reverse: bool = False) -> List[Dict]:
    """
    Implementación del algoritmo RadixSort.
    Complejidad: O(nk) donde k es el número de dígitos del número máximo.
    Nota: RadixSort funciona mejor con enteros positivos.
    
    Args:
        arr: Lista de diccionarios a ordenar
        key_fn: Función que extrae la clave por la que se ordenará
        reverse: Si es True, ordena en orden descendente
        
    Returns:
        Lista ordenada
    """
    if not arr:
        return []
    
    try:
        # Filtrar elementos para asegurar que tenemos valores enteros positivos
        numeric_items = []
        non_numeric_items = []
        values = []
        
        for item in arr:
            try:
                value = key_fn(item)
                # Verificar si es un entero positivo
                if isinstance(value, (int, float)) and not isinstance(value, bool) and not math.isnan(value):
                    try:
                        int_value = int(value)
                        if int_value >= 0:  # Solo enteros positivos
                            numeric_items.append(item)
                            values.append(int_value)
                        else:
                            non_numeric_items.append(item)
                    except (ValueError, TypeError):
                        non_numeric_items.append(item)
                else:
                    non_numeric_items.append(item)
            except (ValueError, TypeError, AttributeError):
                non_numeric_items.append(item)
        
        # Si no hay elementos numéricos, usar TimSort
        if not numeric_items:
            return tim_sort(arr, key_fn, reverse)
        
        result = numeric_items.copy()
        
        # Encontrar el número máximo para saber cuántos dígitos procesar
        max_val = max(values)
        
        # Realizar el conteo ordenado para cada posición de dígito
        exp = 1
        while max_val // exp > 0:
            counting_sort_by_digit(result, key_fn, exp)
            exp *= 10
        
        # Si es descendente, invertir la lista
        if reverse:
            result.reverse()
            # Añadir elementos no numéricos al principio si es descendente
            return non_numeric_items + result
        else:
            # Añadir elementos no numéricos al final si es ascendente
            return result + non_numeric_items
    
    except Exception:
        # En caso de cualquier error, recurrir a TimSort
        return tim_sort(arr, key_fn, reverse)


def counting_sort_by_digit(arr: List[Dict], key_fn: Callable[[Dict], Any], exp: int) -> None:
    """
    Implementación auxiliar de Counting Sort para RadixSort.
    Ordena los elementos según el dígito en la posición exp.
    
    Args:
        arr: Lista de diccionarios a ordenar (in-place)
        key_fn: Función que extrae la clave por la que se ordenará
        exp: Posición del dígito a considerar (1, 10, 100, etc.)
    """
    n = len(arr)
    output = [None] * n
    count = [0] * 10  # Dígitos de 0 a 9
    
    # Contar ocurrencias de cada dígito
    for i in range(n):
        try:
            item = arr[i]
            index = (int(key_fn(item)) // exp) % 10
            count[index] += 1
        except (ValueError, TypeError, AttributeError):
            # En caso de error, asignar al dígito 0
            count[0] += 1
    
    # Modificar count para contener la posición actual del dígito
    for i in range(1, 10):
        count[i] += count[i - 1]
    
    # Construir el array de salida
    for i in range(n - 1, -1, -1):
        try:
            item = arr[i]
            index = (int(key_fn(item)) // exp) % 10
            output_idx = count[index] - 1
            if 0 <= output_idx < n:  # Verificar rango
                output[output_idx] = item
                count[index] -= 1
        except (ValueError, TypeError, AttributeError):
            # En caso de error, asignar al principio
            if count[0] > 0:
                output[count[0] - 1] = item
                count[0] -= 1
    
    # Copiar el array de salida a arr, asegurándose de que no haya valores None
    for i in range(n):
        if output[i] is not None:
            arr[i] = output[i]


# Diccionario con todos los algoritmos de ordenamiento implementados
SORTING_ALGORITHMS = {
    "timsort": {
        "function": tim_sort,
        "complexity": "O(n log n)",
        "description": "Algoritmo híbrido que combina Merge Sort e Insertion Sort."
    },
    "combsort": {
        "function": comb_sort,
        "complexity": "O(n log n) - O(n²)",
        "description": "Mejora del algoritmo Bubble Sort que utiliza un factor de reducción para el gap."
    },
    "selectionsort": {
        "function": selection_sort,
        "complexity": "O(n²)",
        "description": "Algoritmo simple que selecciona repetidamente el elemento mínimo/máximo."
    },
    "treesort": {
        "function": tree_sort,
        "complexity": "O(n log n) - O(n²)",
        "description": "Utiliza un árbol binario de búsqueda para ordenar elementos."
    },
    "pigeonholesort": {
        "function": pigeonhole_sort,
        "complexity": "O(n + range)",
        "description": "Eficiente para rangos pequeños de valores enteros."
    },
    "bucketsort": {
        "function": bucket_sort,
        "complexity": "O(n + k)",
        "description": "Distribuye los elementos en buckets que luego son ordenados individualmente."
    },
    "quicksort": {
        "function": quick_sort,
        "complexity": "O(n log n) - O(n²)",
        "description": "Algoritmo de ordenamiento rápido basado en la estrategia divide y vencerás."
    },
    "heapsort": {
        "function": heap_sort,
        "complexity": "O(n log n)",
        "description": "Utiliza una estructura de datos heap para ordenar elementos."
    },
    "bitonicsort": {
        "function": bitonic_sort,
        "complexity": "O(n log² n)",
        "description": "Algoritmo de ordenamiento paralelo que funciona bien en hardware paralelo."
    },
    "gnomesort": {
        "function": gnome_sort,
        "complexity": "O(n²)",
        "description": "Algoritmo simple basado en la técnica de un gnomo ordenando macetas."
    },
    "binaryinsertionsort": {
        "function": binary_insertion_sort,
        "complexity": "O(n²)",
        "description": "Variante de insertion sort que usa búsqueda binaria para reducir comparaciones."
    },
    "radixsort": {
        "function": radix_sort,
        "complexity": "O(nk)",
        "description": "Ordena números procesando dígito por dígito de derecha a izquierda."
    }
}