# proyecto-analisis_algoritmos-2025_2

# Análisis de Similitud de Textos en Artículos Científicos

Este proyecto implementa y compara algoritmos clásicos y de Inteligencia Artificial para analizar la similitud textual entre los resúmenes (_abstracts_) de artículos científicos. La estructura está diseñada para ser modular, escalable y fácil de mantener.

---

## 📂 Estructura del Proyecto

El código está organizado por funcionalidad para facilitar su mantenimiento y escalabilidad. La estructura está adaptada a las necesidades específicas de este problema.

nuevo_proyecto_analisis/
├── data/
│ ├── raw/ # Archivos BibTeX/RIS originales

│ ├── processed/ # Dataset unificado y limpio

│ └── results/
│ ├── sorting/ # Gráficos de rendimiento de ordenamiento

│ └── clustering/ # Dendrogramas y resultados de clustering

│
├── src/
│ ├── algorithms/ # Implementaciones puras de los algoritmos

│ │ ├── sorting/
│ │ └── clustering/
│ │
│ ├── analysis/ # Módulos que usan los algoritmos para analizar datos

│ │ ├── sorting_performance.py
│ │ └── clustering_analysis.py
│ │
│ ├── processing/ # Módulos para leer, limpiar y preparar los datos

│ │ ├── data_reader.py
│ │ ├── data_cleaner.py
│ │ └── text_preprocessor.py
│ │
│ ├── visualization/ # Generación de gráficos y visualizaciones

│ │ └── plotter.py
│ │
│ └── main.py # Punto de entrada que orquesta todo el proceso

│
├── requirements.txt # Lista de dependencias de Python

└── README.md # Documentación del proyecto

---

## 🛠️ Dependencias y Herramientas

A continuación se detallan las librerías clave utilizadas en el proyecto y su función.

### Manipulación y Lectura de Datos

- **pandas**: Es la librería estándar para la manipulación y el análisis de datos en Python. Se utiliza para limpiar datos (`df.dropna()`), eliminar duplicados (`df.drop_duplicates()`) y calcular estadísticas básicas (`df.groupby()`). Su estructura principal es el DataFrame.
- **bibtexparser**: Librería especializada para leer archivos de bibliografía en formato `.bib`. Convierte cada entrada del archivo en un diccionario de Python para una fácil manipulación.

### Computación Científica y Machine Learning

- **numpy**: Librería fundamental para la computación numérica que proporciona un objeto de array multidimensional eficiente. Es la base para las operaciones matriciales requeridas en el clustering.
- **scikit-learn**: Una de las librerías más importantes para Machine Learning en Python. Se utiliza para:
  - **Procesamiento de texto**: Convertir resúmenes en vectores numéricos usando técnicas como **TF-IDF** (`TfidfVectorizer`).
  - **Clustering**: Contiene implementaciones optimizadas de algoritmos como `AgglomerativeClustering`.
  - **Métricas**: Calcula eficientemente la distancia (`pairwise_distances`) entre documentos.
- **scipy**: Librería para computación científica. Su módulo `scipy.cluster.hierarchy` es esencial para el clustering jerárquico, permitiendo generar la matriz de enlaces (`linkage`) y dibujar el dendrograma (`dendrogram`).

### Procesamiento de Lenguaje Natural (PLN)

- **nltk (Natural Language Toolkit)**: Se usa para limpiar el texto de los resúmenes antes de la vectorización. Las tareas incluyen:
  - **Tokenization**: Dividir texto en palabras.
  - **Stop Words Removal**: Eliminar palabras comunes sin significado.
  - **Stemming/Lemmatization**: Reducir palabras a su raíz.
- **regex**: Implementación avanzada de expresiones regulares para la normalización y limpieza de texto.

### Visualización de Datos

- **matplotlib**: La librería más popular para crear gráficos estáticos. Se utiliza para generar gráficos de barras, diagramas de rendimiento y dendrogramas.
- **seaborn**: Basada en matplotlib, permite crear visualizaciones estadísticas de alta calidad, como mapas de calor y gráficos de distribución.

### Web Scraping

- **selenium**: Permite controlar un navegador web mediante código para interactuar con sitios web complejos que cargan contenido dinámicamente con JavaScript.
- **webdriver-manager**: Gestiona la descarga y configuración del driver del navegador.

### Modelos de Similitud Basados en IA

- **gensim**: Implementa el algoritmo de similitud basado en **Word2Vec/GloVe**, proporcionando acceso a modelos pre-entrenados de _embedding_ de palabras.
- **sentence-transformers**: Simplifica el uso de modelos **BERT** para generar _embeddings_ densos de frases o párrafos completos, capturando mejor el contexto.
- **torch** y **transformers**: Dependencias de `sentence-transformers` que proporcionan el _backend_ de aprendizaje profundo (PyTorch) y el acceso a cientos de modelos de lenguaje de última generación de Hugging Face.

---

## 🤖 Explicación del Análisis de Similitud

El núcleo del proyecto es la comparación de diferentes enfoques para medir la similitud textual.

### Algoritmos Clásicos

Estos métodos se basan en estadísticas y propiedades directas del texto.

- **Distancia de Levenshtein (Edit Distance)**
  - **Funcionamiento**: Mide el número mínimo de ediciones (inserciones, eliminaciones, sustituciones) para transformar un texto en otro.
  - **Enfoque matemático**: Usa programación dinámica para construir una matriz de distancias. La similitud se normaliza como `1 - (distancia / max(len(text1), len(text2)))`.
  - **Ideal para**: Detectar errores tipográficos y variaciones ortográficas.

- **Similitud de Jaccard**
  - **Funcionamiento**: Mide la proporción de palabras compartidas entre dos textos.
  - **Enfoque matemático**: `J(A,B) = |A ∩ B| / |A ∪ B|`, donde A y B son conjuntos de palabras.
  - **Ideal para**: Detectar contenido compartido ignorando el orden y la frecuencia de las palabras.

- **Similitud del Coseno con TF-IDF**
  - **Funcionamiento**: Representa los textos como vectores TF-IDF y mide el coseno del ángulo entre ellos.
  - **Enfoque matemático**: Pondera las palabras por su importancia relativa (TF: frecuencia de término, IDF: frecuencia inversa de documento). La similitud es `cos(θ) = (A·B) / (||A||·||B||)`.
  - **Ideal para**: Comparar documentos de diferente longitud, teniendo en cuenta la importancia de cada palabra.

- **Similitud de Jaro-Winkler**
  - **Funcionamiento**: Mide la similitud basándose en caracteres comunes y su orden, dando más peso a los prefijos que coinciden.
  - **Enfoque matemático**: Es una mejora sobre la similitud de Jaro, que ajusta la puntuación positivamente para cadenas que comparten un prefijo común de hasta 4 caracteres.
  - **Ideal para**: Comparar nombres o términos cortos donde las coincidencias iniciales son muy relevantes.

### Algoritmos Basados en IA

Estos métodos utilizan modelos de aprendizaje profundo para capturar el significado semántico.

- **Word Embeddings (Word2Vec/GloVe)**
  - **Funcionamiento**: Representa cada palabra como un vector denso en un espacio semántico, capturando relaciones conceptuales.
  - **Enfoque técnico**: Para un texto completo, se promedian los vectores de todas sus palabras y luego se calcula la similitud del coseno entre los vectores promedio de dos textos.
  - **Ideal para**: Identificar similitud conceptual aunque los textos no compartan las mismas palabras.

- **Sentence Transformers (BERT)**
  - **Funcionamiento**: Utiliza modelos Transformer para generar un único vector (_embedding_) contextualizado para un texto completo.
  - **Enfoque técnico**: El modelo procesa el texto teniendo en cuenta el contexto completo y las relaciones entre palabras, generando un embedding único para toda la frase.
  - **Ideal para**: Capturar matices y significados complejos, entendiendo la semántica de frases enteras.

### Diferencias Clave: Clásicos vs. IA

| Característica     | Algoritmos Clásicos                                                | Algoritmos de IA                                                           |
| :----------------- | :----------------------------------------------------------------- | :------------------------------------------------------------------------- |
| **Representación** | Conjuntos de palabras o vectores de frecuencia.                    | Vectores densos que capturan significado semántico.                        |
| **Contexto**       | No lo consideran o lo hacen de forma limitada.                     | Entienden el contexto de las palabras, especialmente BERT.                 |
| **Sinónimos**      | No reconocen sinónimos ni relaciones semánticas.                   | Detectan similitud entre textos con palabras diferentes pero relacionadas. |
| **Recursos**       | Generalmente más rápidos y con menores requisitos computacionales. | Requieren más recursos computacionales y pueden ser más lentos.            |

---

## ⚙️ Uso del Sistema

### Web Scraping con Login

Dado que el acceso a bases de datos a menudo requiere autenticación, se recomienda un **enfoque semi-automático** para el scraping:

1.  **Inicio Manual**: El script abre el navegador y te dirige a la página de login.
2.  **Pausa para Autenticación**: El script se detiene, esperando que introduzcas manualmente tu usuario y contraseña.
3.  **Reanudación Automática**: Una vez que has iniciado sesión, presionas "Enter" en la terminal, y el script continúa con las búsquedas y descargas de forma automatizada.

Este método es **seguro** (no almacena credenciales), **robusto** (evita flujos de login complejos) y **cumple las normas** (es menos probable que se detecte como actividad maliciosa).

### Cómo Ejecutar el Análisis

1.  **Preparar los Datos**: Primero, ejecuta el pipeline principal para obtener los datos de los artículos y generar el archivo CSV.
2.  **Ejecutar el Analizador**: A continuación, ejecuta el script de análisis de similitud.
3.  **Seguir las Instrucciones**: La interfaz de línea de comandos te guiará para seleccionar los artículos que deseas comparar y los algoritmos que quieres utilizar.
4.  **Revisar los Resultados**: Los resultados, incluyendo matrices de similitud, visualizaciones comparativas y un archivo JSON detallado, se guardarán en el directorio de salida especificado.

---

## 🔧 Solución de Errores Comunes

### Problemas al Guardar Archivos BibTeX

Durante el desarrollo, se encontraron y solucionaron dos errores comunes con la librería `bibtexparser`:

1.  **Error con el campo 'ID'**: La librería esperaba que los campos clave `ENTRYTYPE` e `ID` estuvieran en mayúsculas.
    - **Solución**: Se añadió código para renombrar automáticamente las columnas `entrytype` a `ENTRYTYPE` y `id` a `ID` antes de guardar el archivo.

2.  **Error con el tipo de datos**: La librería requiere que todos los valores de los campos sean _strings_, pero pandas a veces infería otros tipos de datos (como números).
    - **Solución**: Se implementó un paso para convertir explícitamente todos los valores de los campos a _strings_ antes de la escritura, excluyendo los valores nulos (`None`).

---

# Requerimiento 1: Automatización de Descarga y Procesamiento de Datos

## Descripción General

Este requerimiento implementa un **pipeline automatizado completo** para:

1. **Descargar datos** de dos bases de datos académicas principales: **ACM Digital Library** e **IEEE Xplore**.
2. **Normalizar** toda la información bibliográfica a un formato uniforme.
3. **Unificar** todos los registros en un único archivo CSV.
4. **Deduplicar** automáticamente por título, eliminando productos repetidos.
5. **Generar reportes** con duplicados detectados y eliminados.

El proceso es **totalmente automático** desde la búsqueda hasta la generación de archivos finales, integrando scraping web, procesamiento de datos y control de calidad.

### Objetivo

Crear una base de datos única y confiable de artículos científicos sobre "Inteligencia Artificial Generativa" eliminando duplicados y preservando toda la información relevante (autores, título, palabras clave, resumen, etc.).

---

## 🛠️ Tecnologías y Librerías Utilizadas

### Web Scraping y Automatización

- **selenium**: Automatización de navegador para interactuar con interfaces web complejas.
- **undetected-chromedriver**: ChromeDriver anti-detección para evitar bloqueos por scraping.
- **webdriver-manager**: Gestión automática del driver del navegador Chrome.
- **time**: Control de tiempos de espera y pausa entre peticiones.

### Procesamiento de Datos Bibliográficos

- **bibtexparser**: Lectura y escritura de archivos BibTeX (.bib).
- **pandas**: Manipulación, limpieza y transformación de DataFrames.
- **re (regex)**: Normalización y limpieza de texto en campos bibliográficos.

### Utilidades del Sistema

- **os**: Gestión de directorios y archivos.
- **sys**: Gestión de rutas y módulos Python.

---

## 🔄 Pipeline de Automatización

El proceso completo se ejecuta en **4 etapas principales**:

### Etapa 1: Preparación del Entorno

1. **Crear directorios** necesarios:
   - `data/raw/`: Almacena archivos .bib descargados de bases de datos.
   - `data/processed/`: Almacena archivos CSV procesados y deduplicados.

2. **Limpiar datos anteriores**: Si existen datos crudos previos, se eliminan para asegurar un análisis limpio.

3. **Inicializar variables**:
   - `SEARCH_QUERY = "generative artificial intelligence"` (consulta de búsqueda).
   - Rutas de entrada/salida.

### Etapa 2: Scraping de Bases de Datos

#### 2.1 ACM Digital Library

**Proceso**:

1. Abre navegador Chrome (no headless para permitir interacción humana).
2. Navega a URL: `https://dl.acm.org/`
3. **Pausa para login**: El usuario inicia sesión manualmente (requiere credenciales institucionales).
4. Script espera confirmación del usuario antes de continuar.
5. Ejecuta búsqueda automática con query: "Generative artificial intelligence".
6. Formatea URL de búsqueda: `https://dl.acm.org/action/doSearch?AllField={formatted_query}`
7. Espera 10 segundos para que carguen resultados.
8. **Descarga automática**:
   - Busca botón de exportación ("Export" / "Download").
   - Cambia formato a "BibTeX" si es posible.
   - Descarga archivo `.bib` al directorio `data/raw/`.
   - Navega a página siguiente y repite (paginación).

**Tecnologías clave**:

- `WebDriverWait` para esperas explícitas de elementos.
- `selenium.webdriver.common.by.By` para localizar elementos.
- Tolerancia a excepciones para elementos dinámicos.

**Desafíos abordados**:

- ✅ Captchas: Evitados usando `undetected-chromedriver`.
- ✅ JavaScript dinámico: Esperamos a que cargue antes de scraping.
- ✅ Autenticación: Enfoque semi-automático (usuario manualmente autentica).
- ✅ Rate limiting: Pausas entre peticiones.

#### 2.2 IEEE Xplore

**Proceso**:
Similar a ACM pero con peculiaridades:

1. Navega a URL de IEEE (generalmente a través del proxy institucional): `https://ieeexplore-ieee-org.crai.referencistas.com/Xplore/home.jsp`
2. **Pausa para login manual**.
3. Ejecuta búsqueda con query: "generative artificial intelligence".
4. Espera carga de resultados.
5. **Descarga automática**:
   - Selecciona todos los resultados en la página.
   - Elige formato BibTeX para exportación.
   - Descarga archivo `.bib`.
   - Repite para siguientes páginas.

**Configuración especial**:

```python
prefs = {
    "download.default_directory": download_dir,
    "download.prompt_for_download": False,  # No mostrar diálogo
    "plugins.always_open_pdf_externally": True,  # No abrir PDFs
}
```

---

### Etapa 3: Normalización de Datos

**Función**: `load_and_normalize_bib_files(directory_path)`

**Proceso**:

1. **Lectura de archivos BibTeX**:

   ```python
   with open(file_path, 'r', encoding='utf-8') as bibtex_file:
       bib_database = bibtexparser.load(bibtex_file)
       all_entries.extend(bib_database.entries)
   ```

2. **Conversión a DataFrame**:
   - Cada entrada BibTeX se convierte en una fila.
   - Cada campo BibTeX se convierte en una columna.

3. **Normalización de nombres de columnas**:
   - Convertir a minúsculas: `id`, `entrytype`, `title`, `authors`, `abstract`, `keywords`, `year`, etc.
   - Consistencia en toda la base de datos.

4. **Validación de datos**:
   - Verificar que existan campos críticos (título, autores).
   - Detectar valores faltantes (NaN).

**Ejemplo de estructura normalizada**:

```
| id | entrytype | title | authors | abstract | keywords | year |
|----|-----------|-------|---------|----------|----------|------|
| 1  | article   | "..." | "..."   | "..."    | "..."    | 2024 |
| 2  | inproceedings | "..." | "..." | "..." | "..." | 2024 |
```

---

### Etapa 4: Deduplicación y Unificación

**Función**: `unify_and_deduplicate(df, unique_output_path, duplicates_output_path, deduplication_column)`

**Proceso**:

#### 4.1 Normalización de Títulos (Pre-deduplicación)

```python
df['title'] = df['title'].str.lower().str.strip()
```

**Razón**: Dos registros con "Machine Learning" vs "machine learning" se consideran iguales.

#### 4.2 Detección de Duplicados

```python
is_duplicate = df.duplicated(subset=['title'], keep='first')
```

**Algoritmo**:

- `keep='first'`: Mantiene la primera ocurrencia, marca las siguientes como duplicadas.
- Comparación exacta después de normalización.
- Ejemplo:
  - Registro 1: "Deep Learning for NLP" (de ACM) → Mantenido ✅
  - Registro 2: "deep learning for nlp" (de IEEE) → Marcado como duplicado ❌

#### 4.3 Separación de Conjuntos

```python
df_unique = df[~is_duplicate]      # Registros sin duplicar
df_duplicates = df[is_duplicate]   # Duplicados encontrados
```

#### 4.4 Generación de Reportes

```
Proceso de deduplicación completado:
 - Registros únicos encontrados: 542
 - Registros duplicados eliminados: 158
```

---

## 📁 Estructura de Archivos del Módulo

### Archivos de Scraping

- [src/scraping/scrapers.py](src/scraping/scrapers.py): Contiene funciones principales de scraping.
  - `setup_driver()`: Configura ChromeDriver con opciones anti-detección.
  - `scrape_acm(query, download_dir)`: Scraping de ACM Digital Library.
  - `scrape_ieee(query, download_dir)`: Scraping de IEEE Xplore.

### Archivos de Procesamiento

- [src/processing/data_reader.py](src/processing/data_reader.py): Lectura de datos BibTeX.
  - `load_and_normalize_bib_files(directory_path)`: Carga y normaliza archivos .bib.
  - `load_processed_data(file_path)`: Carga datos CSV ya procesados.

- [src/processing/data_cleaner.py](src/processing/data_cleaner.py): Limpieza y deduplicación.
  - `unify_and_deduplicate()`: Unifica datos y elimina duplicados (salida: CSV).

- [src/processing/data_cleaner_to_bib.py](src/processing/data_cleaner_to_bib.py): Variante BibTeX.
  - `unify_and_deduplicate()`: Idéntica pero salida en formato .bib.

### Scripts de Orquestación

- [src/procesamiento_archivos.py](src/procesamiento_archivos.py): Pipeline simple (sin scraping).
  - Carga archivos BibTeX ya existentes en `data/raw/`.
  - Procesa y deduplica.
  - Útil para datos descargados manualmente.

- [src/scraping_procesamiento_archivos.py](src/scraping_procesamiento_archivos.py): Pipeline completo con scraping.
  - Ejecuta scraping de ACM e IEEE.
  - Procesa datos automáticamente.

- [main.py](main.py): Menú interactivo principal.
  - Opción 1: "Procesar datos bibliográficos existentes"
  - Opción 2: "Web scraping + procesamiento automático"

---

## 📊 Archivos Generados

### Salida Estándar (CSV)

Después del procesamiento se generan:

1. **`data/processed/unique_entries.csv`** ✅ PRINCIPAL
   - Contiene **todos los registros únicos**.
   - 1 fila = 1 artículo.
   - Columnas: `id`, `entrytype`, `title`, `authors`, `abstract`, `keywords`, `year`, `journal`, `pages`, etc.
   - Usado por Requerimientos 2, 3 y 4.

   **Ejemplo de contenido**:

   ```csv
   id,entrytype,title,authors,abstract,keywords,year,journal
   1,article,"Deep Learning in NLP","Smith J., Jones M.","This paper explores...","NLP, Deep Learning",2024,"ACM Transactions"
   2,inproceedings,"Generative Models Survey","Brown K., Green L.","A comprehensive survey...","Generative AI, Survey",2024,"IEEE Conference"
   ```

2. **`data/processed/duplicate_entries.csv`** 📋 REFERENCIA
   - Contiene **todos los registros duplicados detectados**.
   - Misma estructura que `unique_entries.csv`.
   - Serve para auditoría: ¿qué se eliminó y por qué?

   **Ejemplo**:

   ```csv
   id,entrytype,title,authors,abstract,keywords,year
   158,"article","deep learning in nlp","Smith J., Jones M.","This paper explores...","nlp, deep learning",2024
   ```

---

## 🚀 Cómo Ejecutar el Proceso

### Opción 1: Menú Interactivo (Recomendado)

```bash
python main.py
```

**Menú presentado**:

```
=== MENÚ PRINCIPAL - ANÁLISIS DE ARTÍCULOS CIENTÍFICOS ===

1. Procesar datos bibliográficos existentes
   (Lee archivos .bib de data/raw y genera unique_entries.csv)

2. Web scraping + procesamiento automático
   (Descarga de ACM e IEEE, luego procesa automáticamente)

3. Análisis de similitud textual
4. Análisis de frecuencia de palabras
5. Análisis de ordenamiento (Sorting)
6. Clustering jerárquico
7. Salir

Selecciona una opción (1-7):
```

### Opción 2: Procesamiento Manual (Archivos Existentes)

```bash
python src/procesamiento_archivos.py
```

**Requisitos**:

- Archivos `.bib` deben estar en `data/raw/`.
- Ejemplo: `data/raw/acm_results.bib`, `data/raw/ieee_results.bib`.

**Salida esperada**:

```
--- Iniciando el pipeline de procesamiento de datos bibliográficos ---

[Paso 1/2] Leyendo archivos de la carpeta 'data/raw'...
Se cargaron un total de 700 registros de 2 archivos.

[Paso 2/2] Unificando datos y eliminando duplicados...
Proceso de deduplicación completado:
 - Registros únicos encontrados: 542
 - Registros duplicados eliminados: 158

Archivo de registros únicos guardado en: data/processed/unique_entries.csv
Archivo de registros duplicados guardado en: data/processed/duplicate_entries.csv

--- Pipeline de procesamiento finalizado ---
```

### Opción 3: Scraping + Procesamiento Automático

```bash
python src/scraping_procesamiento_archivos.py
```

**Proceso**:

```
--- Iniciando el pipeline de análisis bibliométrico ---

[Paso 1/3] Descargando archivos de bases de datos...

--- ACM Digital Library ---
(Se abre navegador Chrome)
ACCIÓN REQUERIDA: Inicia sesión en ACM Digital Library
1. En la ventana del navegador, busca y haz clic en 'Sign In'.
2. Usa el acceso institucional si está disponible...
Presiona 'Enter' cuando hayas completado el login...
(Usuario inicia sesión manualmente)
Descargando página 1...
 └─ Descargados 25 registros
Descargando página 2...
 └─ Descargados 25 registros
...

--- IEEE Xplore ---
(Se abre nuevo navegador Chrome)
ACCIÓN REQUERIDA: Inicia sesión en IEEE Xplore...
(Usuario inicia sesión manualmente)
Descargando página 1...
 └─ Descargados 30 registros
...

[Paso 2/3] Leyendo archivos descargados...
Se cargaron un total de 700 registros de 2 archivos.

[Paso 3/3] Unificando datos y eliminando duplicados...
Proceso de deduplicación completado:
 - Registros únicos encontrados: 542
 - Registros duplicados eliminados: 158

--- Pipeline de procesamiento finalizado ---
```

---

## 📈 Características Clave de la Implementación

### 1. Enfoque Semi-Automático para Autenticación

**¿Por qué?**:

- Las credenciales no se almacenan (más seguro).
- Evita fallos complejos de login (2FA, captchas).
- Cumple normas de scraping responsable.

**Flujo**:

```
Script abre navegador
    ↓
Usuario inicia sesión manualmente
    ↓
Usuario presiona Enter en terminal
    ↓
Script continúa automatizado
```

### 2. Anti-Detección de Scraping

**Tecnología**: `undetected-chromedriver`

**Ventajas**:

- ✅ Evita bloqueos por detectar bots.
- ✅ Mantiene sesiones de usuario válidas.
- ✅ Respeta límites de velocidad.

**Configuración**:

```python
options.add_argument("--no-sandbox")
options.add_argument("--disable-dev-shm-usage")
options.add_argument("--disable-infobars")
# No headless: permite interacción humana
```

### 3. Deduplicación Inteligente

**Algoritmo**:

1. Normaliza títulos (minúsculas, espacios).
2. Compara exactamente.
3. Mantiene primer registro, marca posteriores.

**Ejemplo de duplicados detectados**:

```
"Machine Learning in Healthcare" (ACM)
     ↕ (detectado como igual)
"machine learning in healthcare" (IEEE)
```

### 4. Preservación de Información Completa

**Campos capturados por BibTeX**:

- Metadatos: `id`, `entrytype`, `year`
- Identificación: `title`, `authors`
- Contenido: `abstract`, `keywords`
- Publicación: `journal`, `booktitle`, `publisher`
- Referencias: `doi`, `url`, `pages`

---

## 🔍 Interpretación de Resultados

### Archivo: unique_entries.csv

| Métrica                   | Significado                              |
| ------------------------- | ---------------------------------------- |
| Número total de registros | Cantidad de artículos únicos encontrados |
| Columnas presentes        | Campos extraídos (>5: datos ricos)       |
| Registros con abstract    | % de artículos con resumen disponible    |
| Registros con keywords    | % de artículos con palabras clave        |

**Interpretación**:

- **542 registros únicos**: Base de datos sólida para análisis.
- **85% con abstract**: Suficiente para análisis de similitud.
- **70% con keywords**: Buena información temática.

### Archivo: duplicate_entries.csv

| Métrica                | Significado                                              |
| ---------------------- | -------------------------------------------------------- |
| Cantidad de duplicados | Registros eliminados (validación de limpieza)            |
| Duplicados encontrados | Indica cobertura de búsqueda (>10%: búsqueda exhaustiva) |

**Interpretación**:

- **158 duplicados (23%)**: Excelente - Las búsquedas cubrieron bien ambas bases.
- **Bajo % de duplicados (<5%)**: Búsquedas independientes, poco overlap.
- **Alto % (>40%)**: Bases de datos muy similares.

---

## ✅ Validación del Proceso

**Checks automáticos realizados**:

1. ✅ **Integridad de campos**: Verifica que campos críticos no sean nulos.
2. ✅ **Formato correcto**: Valida estructura de BibTeX.
3. ✅ **Deduplicación**: Verifica que no haya duplicados exactos en salida.
4. ✅ **Estadísticas**: Genera reportes de registros procesados.

**Ejemplo de validación**:

```
Cargados: 700 registros
Únicos: 542 registros ✓
Duplicados: 158 registros ✓
Total: 700 = 542 + 158 ✓ (Consistencia verificada)
```

---

## 🛠️ Troubleshooting

| Problema                       | Causa                                      | Solución                                     |
| ------------------------------ | ------------------------------------------ | -------------------------------------------- |
| "No results found" en scraping | Búsqueda sin resultados o cambios en sitio | Verificar query, probar manualmente en sitio |
| Error en deduplicación         | Formato BibTeX corrupto                    | Verificar archivo .bib con editor de texto   |
| Datos incompletos              | Campos faltantes en fuentes                | Aceptable - se preserva lo disponible        |
| Duplicados no detectados       | Títulos con pequeñas variaciones           | Usar fuzzy matching (mejora futura)          |

---

# Requerimiento 2: Análisis de Similitud Textual

## Descripción General

Este requerimiento implementa un **análisis exhaustivo de similitud textual** que compara abstracts de artículos científicos utilizando **6 algoritmos diferentes**: 4 clásicos y 2 basados en IA. El sistema permite:

1. **Seleccionar dos o más artículos** del dataset procesado.
2. **Extraer automáticamente sus abstracts**.
3. **Calcular similitud mediante múltiples algoritmos** con análisis matemático detallado.
4. **Visualizar resultados** mediante matrices de calor, gráficos comparativos y distribuciones.
5. **Generar reportes completos** en JSON con explicaciones paso a paso.

### Objetivo

Demostrar diferentes enfoques para medir similitud textual, desde métodos estadísticos clásicos hasta modernos embeddings de lenguaje, permitiendo comparar su precisión y utilidad en el análisis de abstracts académicos.

---

## 🛠️ Tecnologías y Algoritmos Utilizados

### Librerías Principales

- **nltk**: Procesamiento de lenguaje natural, tokenización y normalización de texto.
- **scikit-learn** (`TfidfVectorizer`, `pairwise_distances`): Vectorización TF-IDF y cálculo de métricas de distancia.
- **scipy** (`spatial.distance`): Implementaciones eficientes de métricas de distancia.
- **numpy**: Operaciones matriciales y numéricas.
- **gensim**: Modelos pre-entrenados Word2Vec/GloVe para embeddings semánticos.
- **sentence-transformers**: Modelos BERT para generar embeddings contextualizados.
- **torch** y **transformers**: Backend de aprendizaje profundo (PyTorch y Hugging Face).
- **matplotlib y seaborn**: Visualización de matrices de similitud y comparativas.
- **pandas**: Manipulación de datos y resultados tabulares.

---

## 🔄 Pipeline de Procesamiento

### Etapa 1: Carga y Selección de Artículos

- Lee el archivo CSV procesado: `data/processed/unique_entries.csv`.
- Muestra al usuario una lista interactiva de artículos disponibles.
- El usuario selecciona 2 o más artículos (al menos).
- Extrae títulos, autores y abstracts de los artículos seleccionados.

### Etapa 2: Preprocesamiento de Texto

Para cada abstract:

1. **Normalización**: Conversión a minúsculas, eliminación de puntuación y caracteres especiales.
2. **Tokenización**: División en palabras individuales.
3. **Limpieza**: Los algoritmos específicos aplican pasos adicionales según sus necesidades (stopwords, lematización, etc.).

### Etapa 3: Cálculo de Similitud (6 Algoritmos)

Se ejecutan **cuatro algoritmos clásicos** y **dos de IA** en paralelo:

#### 🏛️ Algoritmos Clásicos (Estadísticos)

##### 1. Distancia de Levenshtein (Edit Distance)

**Concepto**: Mide el número mínimo de **operaciones de edición** necesarias para transformar un texto en otro.

**Fórmula Recursiva**:

$$
d(i, j) = \begin{cases}
j & \text{si } i = 0 \\
i & \text{si } j = 0 \\
d(i-1, j) + 1 & \text{eliminación} \\
d(i, j-1) + 1 & \text{inserción} \\
d(i-1, j-1) + \text{costo} & \text{sustitución (costo=0 si iguales, 1 si diferentes)}
\end{cases}
$$

**Algoritmo: Programación Dinámica**:

1. Crear matriz `dp[len(text1)+1][len(text2)+1]`.
2. Inicializar primera fila: `dp[0][j] = j` y primera columna: `dp[i][0] = i`.
3. Rellenar matriz: `dp[i][j] = min(dp[i-1][j]+1, dp[i][j-1]+1, dp[i-1][j-1]+costo)`.
4. La distancia final está en `dp[len(text1)][len(text2)]`.
5. Similitud normalizada: `1 - (distancia / max(len(text1), len(text2)))`.

**Interpretación de Similitud**:

- **Similitud > 0.8**: Textos muy similares (pocos cambios).
- **Similitud 0.5-0.8**: Moderadamente similares.
- **Similitud < 0.3**: Muy diferentes.

**Ideal para**: Detectar errores tipográficos, variaciones ortográficas y cambios pequeños en textos cortos.

**Ejemplo**:

- "algoritmo" ↔ "algoritma": Distancia = 1, Similitud = 0.89
- "machine learning" ↔ "deep learning": Distancia = 8, Similitud = 0.47

---

##### 2. Similitud de Jaccard

**Concepto**: Mide la **proporción de elementos compartidos** entre dos conjuntos.

**Fórmula**:
$$J(A, B) = \frac{|A \cap B|}{|A \cup B|} = \frac{\text{palabras compartidas}}{\text{palabras totales únicas}}$$

**Algoritmo**:

1. Tokenizar ambos textos.
2. Crear conjuntos de palabras únicas (elimina duplicados).
3. Calcular intersección: palabras que aparecen en ambos.
4. Calcular unión: todas las palabras únicas de ambos textos.
5. Aplicar fórmula: `intersección / unión`.

**Interpretación de Similitud**:

- **Similitud = 1.0**: Idénticos (mismos tokens).
- **Similitud 0.5-1.0**: Moderado a alto solapamiento.
- **Similitud < 0.5**: Bajo solapamiento.
- **Similitud = 0**: Completamente distintos (sin palabras compartidas).

**Ideal para**: Detectar contenido compartido a nivel de vocabulario, ignorando orden y frecuencia.

**Ejemplo**:

- "machine learning" ↔ "deep learning": J = 1/3 = 0.33 (palabra "learning" compartida)
- "neural network" ↔ "neural network": J = 1.0 (idénticos)

---

##### 3. Similitud del Coseno con TF-IDF

**Concepto**: Vectoriza textos usando TF-IDF y mide el **coseno del ángulo** entre vectores.

**Fórmulas**:

TF-IDF Score:
$$\text{TF-IDF}(t, d) = \text{TF}(t, d) \times \text{IDF}(t)$$

donde:

- $\text{TF}(t, d) = \frac{\text{frecuencia de } t \text{ en documento } d}{\text{total de términos en } d}$
- $\text{IDF}(t) = \log\left(\frac{\text{total de documentos}}{\text{documentos con término } t}\right)$

Similitud del Coseno:
$$\cos(\theta) = \frac{\vec{A} \cdot \vec{B}}{||\vec{A}|| \times ||\vec{B}||} = \frac{\sum_{i=1}^{n} A_i B_i}{\sqrt{\sum_{i=1}^{n} A_i^2} \times \sqrt{\sum_{i=1}^{n} B_i^2}}$$

**Algoritmo**:

1. Crear vectorizador TF-IDF con máximo de 1000 características.
2. Vectorizar ambos textos.
3. Calcular producto escalar: suma de productos elemento a elemento.
4. Calcular normas (magnitudes) de ambos vectores.
5. Aplicar fórmula: `producto_escalar / (norma1 * norma2)`.

**Ventajas**:

- Penaliza palabras muy comunes (stopwords).
- Favorece palabras que aparecen en pocos documentos (distinctive).
- Maneja textos de diferente longitud bien.

**Interpretación de Similitud**:

- **Similitud > 0.8**: Muy similares en contenido temático.
- **Similitud 0.5-0.8**: Contenido relacionado.
- **Similitud < 0.3**: Contenido poco relacionado.

**Ideal para**: Comparación de documentos completos considerando importancia de palabras.

**Ejemplo**:

- Dos papers sobre "machine learning": TF-IDF = 0.85 (alto overlap temático)
- Paper sobre "machine learning" ↔ "physics": TF-IDF = 0.15 (bajo overlap)

---

##### 4. Similitud de Jaro-Winkler

**Concepto**: Mide similitud basada en **caracteres comunes y orden**, con bonificación por prefijo.

**Fórmula - Similitud de Jaro**:

$$
\text{Jaro}(s_1, s_2) = \begin{cases}
0 & \text{si ambas cadenas vacías} \\
1 & \text{si ambas idénticas} \\
\frac{1}{3}\left(\frac{m}{|s_1|} + \frac{m}{|s_2|} + \frac{m-t}{m}\right) & \text{en otro caso}
\end{cases}
$$

donde:

- $m$ = número de caracteres coincidentes
- $t$ = número de transposiciones (pares no coincidentes) / 2

**Fórmula - Jaro-Winkler**:
$$\text{Jaro-Winkler} = \text{Jaro} + (l \times p \times (1 - \text{Jaro}))$$

donde:

- $l$ = longitud del prefijo común (máximo 4)
- $p$ = factor de escala (típicamente 0.1)

**Ventajas del Prefijo**: Da más peso a similitudes al inicio de la cadena (importante para nombres y términos técnicos).

**Interpretación de Similitud**:

- **Similitud > 0.9**: Prácticamente idénticos.
- **Similitud 0.7-0.9**: Muy similares.
- **Similitud 0.5-0.7**: Moderadamente similares.
- **Similitud < 0.5**: Diferentes.

**Ideal para**: Comparar nombres, términos técnicos cortos y donde el prefijo es importante.

**Ejemplo**:

- "Levenshtein" ↔ "Levenshstein": Jaro-Winkler = 0.97 (error tipográfico)
- "algorithm" ↔ "algoritmo": Jaro-Winkler = 0.74 (prefijo "algo" coincide)

---

#### 🤖 Algoritmos Basados en IA (Deep Learning)

##### 5. Word2Vec/GloVe - Embeddings Semánticos

**Concepto**: Representa cada **palabra como vector** en espacio de 300 dimensiones, capturando relaciones semánticas.

**Proceso**:

1. Cargar modelo pre-entrenado (`word2vec-google-news-300` o GloVe).
2. Para cada palabra del abstract, obtener su vector de 300 dimensiones.
3. Calcular vector promedio del abstract: promedio de todos los vectores de palabras.
4. Calcular similitud del coseno entre vectores promedio.

**Fórmula - Vector de Texto**:
$$\vec{v}_{\text{texto}} = \frac{1}{n} \sum_{i=1}^{n} \vec{v}_{\text{palabra}_i}$$

donde $\vec{v}_{\text{palabra}_i}$ es vector de 300D de cada palabra.

**Ventajas**:

- Detecta **sinónimos** ("machine learning" ~ "deep learning").
- Captura relaciones semánticas: "doctor" - "hospital" ~ "teacher" - "school".
- Funciona incluso si no hay palabras exactas compartidas.

**Interpretación de Similitud**:

- **Similitud > 0.8**: Semánticamente muy relacionados.
- **Similitud 0.5-0.8**: Conceptualmente conectados.
- **Similitud 0.3-0.5**: Alguna relación semántica.
- **Similitud < 0.3**: Poco o nada relacionados.

**Ideal para**: Entender relaciones conceptuales más profundas.

**Ejemplo**:

- "machine learning" ↔ "artificial intelligence": Similitud = 0.84 (conceptualmente muy cercanos)
- "machine learning" ↔ "physics": Similitud = 0.32 (poco relacionados)

---

##### 6. Sentence Transformers (BERT)

**Concepto**: Modelo **Transformer contextualizado** que entiende texto completo y relaciones contextuales.

**Proceso**:

1. Cargar modelo pre-entrenado BERT (ej: `all-MiniLM-L6-v2`).
2. Procesar texto completo considerando contexto: cada palabra se entiende en relación a las otras.
3. Modelo genera **embedding único** de 384 dimensiones para todo el abstract.
4. Calcular similitud del coseno entre embeddings completos.

**Ventajas sobre Word2Vec**:

- **Contexto completo**: Entiende significado basado en todo el texto, no solo palabras individuales.
- **Desambiguación**: Resuelve ambigu üedad ("bank" como institución financiera vs. orilla de río).
- **Relaciones sintácticas**: Entiende gramática y estructura.
- **Fine-tuning**: Se puede ajustar para dominios específicos.

**Interpretación de Similitud**:

- **Similitud > 0.85**: Contextos muy similares.
- **Similitud 0.60-0.85**: Contenidos relacionados con matices similares.
- **Similitud 0.40-0.60**: Temas relacionados pero perspectivas distintas.
- **Similitud < 0.40**: Contextos significativamente diferentes.

**Ideal para**: Análisis fino de similitud semántica considerando contexto completo.

**Ejemplo**:

- "Training neural networks with gradient descent" ↔ "Using backpropagation for model optimization": BERT = 0.92 (entiende que son el mismo concepto expresado diferente)
- "Machine learning" ↔ "Nature conservation": BERT = 0.15 (completamente diferentes)

---

## 📊 Tabla Comparativa de Algoritmos

| **Algoritmo**    | **Tipo** | **Velocidad**     | **Recursos** | **Contexto** | **Sinónimos** | **Mejor Para**                                     |
| ---------------- | -------- | ----------------- | ------------ | ------------ | ------------- | -------------------------------------------------- |
| **Levenshtein**  | Clásico  | ⚡⚡⚡ Muy rápido | Bajo         | ❌ No        | ❌ No         | Errores tipográficos, variaciones ortográficas     |
| **Jaccard**      | Clásico  | ⚡⚡⚡ Muy rápido | Bajo         | ❌ No        | ❌ No         | Overlap de vocabulario simple                      |
| **TF-IDF**       | Clásico  | ⚡⚡ Rápido       | Bajo-Medio   | ⚠️ Limitado  | ❌ No         | Comparación de documentos con pesos de importancia |
| **Jaro-Winkler** | Clásico  | ⚡⚡ Rápido       | Bajo         | ❌ No        | ❌ No         | Nombres y términos cortos                          |
| **Word2Vec**     | IA       | ⚡ Lento          | Medio-Alto   | ⚠️ Limitado  | ✅ Sí         | Relaciones semánticas generales                    |
| **BERT**         | IA       | 🐢 Muy lento      | Muy Alto     | ✅ Completo  | ✅ Sí         | Análisis fino contextualizado                      |

---

## 📁 Estructura de Archivos del Módulo

El módulo de similitud está organizado modularmente:

- [src/similarity/classic_algorithms.py](src/similarity/classic_algorithms.py): Implementa los 4 algoritmos clásicos con explicaciones detalladas.
  - `levenshtein_distance()`: Distancia de Levenshtein
  - `jaccard_similarity()`: Similitud de Jaccard
  - `cosine_similarity_tfidf()`: TF-IDF + Coseno
  - `jaro_winkler_similarity()`: Jaro-Winkler

- [src/similarity/ai_algorithms.py](src/similarity/ai_algorithms.py): Implementa algoritmos de IA.
  - `Word2VecSimilarity`: Clase para Word2Vec/GloVe
  - `SentenceTransformerSimilarity`: Clase para BERT

- [src/similarity/analyzer.py](src/similarity/analyzer.py): Orquestador principal.
  - `SimilarityAnalyzer`: Clase que ejecuta todos los algoritmos
  - Métodos: `analyze_pair()`, `analyze_abstracts_from_dataframe()`, `save_analysis()`

- [src/similarity/visualizer.py](src/similarity/visualizer.py): Generación de visualizaciones.
  - `SimilarityVisualizer`: Clase para crear gráficos
  - Métodos: `plot_similarity_heatmaps()`, `plot_similarity_comparison()`, `plot_algorithm_distribution()`

- [src/similarity_analyzer.py](src/similarity_analyzer.py): Script CLI interactivo.
  - Interfaz de usuario para seleccionar artículos y algoritmos
  - Manejo de entrada/salida de datos

---

## 🚀 Cómo Ejecutar el Análisis

### Opción 1: Desde el Menú Interactivo

```bash
python main.py
# Seleccionar opción 3: "Análisis de similitud textual"
```

### Opción 2: Ejecución Directa del Script CLI

```bash
python run_similarity_analysis.py
```

### Opción 3: Con Archivo CSV Personalizado

```bash
python src/similarity_analyzer.py --csv /ruta/al/archivo.csv --output directorio_resultados/
```

### Flujo de Uso Interactivo

1. **Selección de artículos**: Se muestra lista de artículos disponibles (título, autores, índice).

   ```
   Hay 245 artículos disponibles. Seleccione números separados por comas: 1,5,10
   ```

2. **Selección de algoritmos**: Menú con opción de elegir cada algoritmo o todos.

   ```
   1. Levenshtein (Clásico - Rápido)
   2. Jaccard (Clásico - Rápido)
   3. TF-IDF (Clásico - Moderado)
   4. Jaro-Winkler (Clásico - Rápido)
   5. Word2Vec (IA - Moderado)
   6. BERT (IA - Lento)
   7. Todos los algoritmos
   ```

3. **Ejecución**: El sistema calcula similitud para todas las comparaciones pairwise.

4. **Generación de resultados**: Se guardan automáticamente en `similarity_results/similarity_analysis_YYYYMMDD-HHMMSS/`.

---

## 📊 Resultados Generados

### Archivos Generados

1. **`articles.csv`**: Metadatos de los artículos seleccionados.

   ```csv
   id,title,authors
   1,"Deep Learning in NLP","Smith J., Jones M."
   5,"Machine Learning Survey","Brown K., Green L."
   ```

2. **`similarity_matrix_[algoritmo].csv`**: Matriz de similitud para cada algoritmo.

   ```
   ,Article 1,Article 5,Article 10
   Article 1,1.00,0.85,0.42
   Article 5,0.85,1.00,0.55
   Article 10,0.42,0.55,1.00
   ```

3. **`full_analysis.json`**: Análisis completo con:
   - Metadata de artículos
   - Resultados de cada comparación
   - Explicación paso a paso de cada algoritmo
   - Matrices de similitud completas

4. **Visualizaciones PNG**:
   - `heatmap_levenshtein.png`: Mapa de calor TF-IDF
   - `heatmap_word2vec.png`: Mapa de calor Word2Vec
   - `similarity_comparison.png`: Gráfico de barras comparativo
   - `algorithm_distribution.png`: Distribución en violín de valores

### Estructura JSON de Resultados

```json
{
  "articles": [
    {
      "id": 1,
      "title": "Deep Learning in NLP",
      "authors": "Smith J., Jones M.",
      "abstract": "This paper explores..."
    },
    ...
  ],
  "comparisons": [
    {
      "article1": {...},
      "article2": {...},
      "summary": {
        "levenshtein": 0.65,
        "jaccard": 0.42,
        "cosine_tfidf": 0.78,
        "jaro_winkler": 0.71,
        "word2vec": 0.84,
        "transformer": 0.91
      },
      "detailed_explanations": {
        "levenshtein": {...},
        "word2vec": {...},
        ...
      }
    },
    ...
  ],
  "similarity_matrices": {
    "levenshtein": [[1.0, 0.65], [0.65, 1.0]],
    "jaccard": [[1.0, 0.42], [0.42, 1.0]],
    ...
  }
}
```

---

## 📈 Interpretación de Resultados

### Comparativa de Métodos por Caso de Uso

| **Necesidad**                                | **Algoritmo Recomendado** | **Razón**                         |
| -------------------------------------------- | ------------------------- | --------------------------------- |
| Detectar duplicados exactos o casi idénticos | Levenshtein + Jaccard     | Capturan cambios menores          |
| Análisis de relevancia temática              | TF-IDF                    | Considera importancia de palabras |
| Búsqueda de similitud semántica profunda     | BERT                      | Entiende contexto completo        |
| Balance velocidad/precisión                  | Word2Vec                  | Buena semántica sin ser lento     |
| Análisis combinado (exploración)             | Todos los algoritmos      | Perspectivas complementarias      |

### Ejemplo de Análisis Completo

**Comparación**: Paper A: "Deep neural networks for image classification" ↔ Paper B: "Convolutional architectures for computer vision"

**Resultados de Similitud**:

| Algoritmo        | Valor | Interpretación                                                                        |
| ---------------- | ----- | ------------------------------------------------------------------------------------- |
| **Levenshtein**  | 0.52  | Diferentes a nivel de caracteres, pero con algunos términos comunes                   |
| **Jaccard**      | 0.38  | Vocabulario parcialmente superpuesto (~38% palabras compartidas)                      |
| **TF-IDF**       | 0.71  | Temáticamente relacionados (ambos sobre visión computacional)                         |
| **Jaro-Winkler** | 0.58  | Similitud moderada a nivel de términos                                                |
| **Word2Vec**     | 0.82  | Semánticamente muy relacionados (deep learning + image recognition = computer vision) |
| **BERT**         | 0.88  | **✓ MEJOR**: Entiende que ambos tratan sobre redes neurales para análisis visual      |

**Conclusión**: Los papers son **similares conceptualmente**. Los métodos clásicos los ven como parcialmente distintos (vocabulario diferente), pero BERT reconoce que abordan el mismo tema desde perspectivas complementarias.

---

## ▶️ Instrucciones Paso a Paso

1. **Preparar datos**: Asegúrate de tener `data/processed/unique_entries.csv` generado.

   ```bash
   python main.py
   # Opción 1 o 2: Procesar datos
   ```

2. **Ejecutar análisis de similitud**:

   ```bash
   python run_similarity_analysis.py
   ```

3. **Seguir instrucciones interactivas**:
   - Selecciona 2 o más artículos de la lista mostrada
   - Elige los algoritmos que quieres ejecutar
   - El sistema calcula y visualiza resultados

4. **Revisar resultados**:
   - Abre `similarity_results/similarity_analysis_YYYYMMDD-HHMMSS/full_analysis.json`
   - Visualiza los mapas de calor PNG
   - Compara valores entre algoritmos

5. **Interpretar resultados**:
   - Los métodos clásicos muestran similitud a nivel de **vocabulario**.
   - Los métodos de IA muestran similitud a nivel de **concepto**.
   - BERT es el más confiable para similitud semántica profunda.
   - Considera ejecutar todos los algoritmos para una visión completa.

Este análisis proporciona una comprensión profunda de cómo diferentes enfoques computacionales entienden la similitud textual, desde características estadísticas hasta significado semántico complejo.

# Requerimiento 3: Análisis de Frecuencia de Palabras en Abstracts

## Descripción General

Este requerimiento implementa un **análisis exhaustivo de frecuencia de palabras** en abstracts científicos para una categoría específica ("**Concepts of Generative AI in Education**"). El sistema:

1. **Calcula y presenta** la frecuencia de aparición de palabras predefinidas de la categoría en cada abstract.
2. **Genera un listado** de hasta 15 palabras asociadas nuevas mediante tres algoritmos diferentes.
3. **Evalúa la precisión** de las palabras descubiertas para determinar su confiabilidad.

### Palabras de Categoría Analizadas

| Concepto               | Término              |
| ---------------------- | -------------------- |
| Modelos generativos    | Generative models    |
| Técnicas de prompt     | Prompting            |
| ML Base                | Machine learning     |
| Multimodalidad         | Multimodality        |
| Entrenamiento          | Fine-tuning          |
| Datos de entrenamiento | Training data        |
| Sesgo algorítmico      | Algorithmic bias     |
| Explicabilidad         | Explainability       |
| Transparencia          | Transparency         |
| Ética                  | Ethics               |
| Privacidad             | Privacy              |
| Personalización        | Personalization      |
| Interacción            | Human-AI interaction |
| Alfabetización IA      | AI literacy          |
| Cocreación             | Co-creation          |

---

## 🛠️ Tecnologías y Librerías

- **nltk**: Tokenización, eliminación de stopwords, lematización y análisis de bigramas con PMI.
- **scikit-learn** (`TfidfVectorizer`): Vectorización TF-IDF de documentos.
- **gensim** (Word2Vec): Modelos pre-entrenados de embeddings semánticos para análisis de similitud.
- **pandas**: Lectura y manipulación de datos desde CSV.
- **numpy**: Operaciones matriciales y numéricas.
- **matplotlib**: Visualización de resultados en gráficos.
- **re (regex)**: Limpieza y normalización de texto.

---

## 🔄 Pipeline de Procesamiento

### Etapa 1: Carga de Datos

- Lee archivo CSV con artículos: `data/processed/unique_entries.csv`.
- Filtra registros que contengan el campo `abstract` (no vacío).
- Valida que haya al menos 2 artículos para análisis.

### Etapa 2: Preprocesamiento de Texto

**Función**: `preprocess_text()`

#### Normalización Básica

- Conversión a minúsculas: uniformidad en comparaciones.
- Eliminación de puntuación: `re.sub(r'[^\w\s]', ' ', text)`.
- Normalización de espacios: `re.sub(r'\s+', ' ', text).strip()`.

#### Tokenización

- División del texto en palabras individuales usando `simple_tokenize()`.
- Método simple basado en regex para evitar dependencia de recursos NLTK adicionales.

#### Eliminación de Stopwords

- Filtrado de palabras comunes en inglés (th, a, the, and, or, etc.).
- Conjunto predefinido de 100+ stopwords + palabras adicionales para academia (paper, study, research, etc.).
- Filtrado también por longitud: elimina palabras con menos de 3 caracteres.

#### Lematización

- Reducción de palabras a su forma canónica usando `WordNetLemmatizer`.
- Ejemplos:
  - "training" → "train"
  - "models" → "model"
  - "learning" → "learn"
  - "explainability" → "explainability" (sin cambio)

**Resultado**: Lista de tokens procesados y normalizados.

### Etapa 3: Cálculo de Frecuencia de Categoría

**Función**: `find_frequency_for_category()`

- **Entrada**: Lista de abstracts + lista de palabras de categoría.
- **Proceso**:
  1. Preprocesa cada palabra de la categoría (aplica lematización).
  2. Para cada abstract:
     - Busca ocurrencias de palabras simples (ej: "ethics").
     - Busca frases multipalabra (ej: "generative models" se busca como frase completa).
     - Usa búsqueda case-insensitive con límites de palabra.
  3. Suma frecuencias en diccionario.
- **Salida**: Diccionario `{palabra: frecuencia_total}`.

**Ejemplo de salida**:

```
{
  "Generative models": 45,
  "Prompting": 38,
  "Machine learning": 52,
  "Algorithmic bias": 12,
  ...
}
```

### Etapa 4: Extracción de Palabras Asociadas

Se implementan **tres algoritmos** para descubrir palabras nuevas relacionadas:

#### Algoritmo 1: TF-IDF (Term Frequency-Inverse Document Frequency)

**Fórmula**:
$$\text{TF-IDF}(t,d) = \text{TF}(t,d) \times \text{IDF}(t)$$

donde:

- $\text{TF}(t,d) = \frac{\text{frecuencia de } t \text{ en } d}{\text{palabras totales en } d}$
- $\text{IDF}(t) = \log\left(\frac{\text{documentos totales}}{\text{documentos con } t}\right)$

**Características**:

- Identifica palabras que son **frecuentes en algunos documentos pero raras en otros**.
- Favorece términos específicos y técnicos del corpus.
- Usado con `sklearn.feature_extraction.text.TfidfVectorizer` (máx 100 características).

**Interpretación**:

- **Alto (>0.7)**: Palabra muy distintiva de la categoría.
- **Medio (0.3-0.7)**: Palabra moderadamente relevante.
- **Bajo (<0.3)**: Palabra común o poco relevante.

**Ejemplo**:

- "transformer": 0.82 (muy específico a IA/ML)
- "model": 0.45 (moderado, aparece en varios contextos)
- "the": 0.01 (demasiado común)

---

#### Algoritmo 2: Análisis de Bigramas con PMI (Pointwise Mutual Information)

**Concepto**: Encuentra **pares de palabras** que aparecen juntas más frecuentemente de lo esperado por azar.

**Fórmula**:
$$\text{PMI}(x, y) = \log\left(\frac{P(x, y)}{P(x) \times P(y)}\right)$$

donde:

- $P(x, y)$: Probabilidad de que x e y aparezcan juntas.
- $P(x), P(y)$: Probabilidades individuales de x e y.

**Proceso**:

1. Para cada palabra de categoría, busca bigramas que la contengan.
2. Filtra bigramas donde ambas palabras NO son stopwords.
3. Calcula PMI usando `BigramAssocMeasures` de NLTK.
4. Retorna las palabras con mayor PMI (máx 15).

**Interpretación**:

- **PMI > 5**: Asociación muy fuerte (no aleatoria).
- **PMI 2-5**: Buena asociación.
- **PMI ≈ 0**: Aparición aleatoria.
- **PMI < 0**: Las palabras tienden a **no aparecer juntas**.

**Ejemplo**:

- "machine" + "learning": PMI = 8.3 (fuerte)
- "deep" + "learning": PMI = 7.8 (fuerte)
- "model" + "random": PMI = 0.2 (aleatoria)

---

#### Algoritmo 3: Word2Vec - Embeddings Semánticos

**Concepto**: Usa un **modelo pre-entrenado** que representa palabras como vectores densos en un espacio semántico de 300 dimensiones.

**Proceso**:

1. Carga modelo pre-entrenado (ej: `word2vec-google-news-300`).
2. Para cada palabra del corpus:
   - Calcula similitud del coseno respecto a **cada palabra de categoría**.
   - Retiene similitud máxima para esa palabra.
3. Ordena por similitud máxima y retorna top 15.

**Fórmula de Similitud del Coseno**:
$$\text{sim}(\vec{v_1}, \vec{v_2}) = \frac{\vec{v_1} \cdot \vec{v_2}}{||\vec{v_1}|| \times ||\vec{v_2}||}$$

**Ventaja**: Detecta **sinónimos y conceptos relacionados** aunque no aparezcan juntos en los textos.

**Interpretación**:

- **Similitud > 0.8**: Muy semánticamente relacionado.
- **Similitud 0.5-0.8**: Relación semántica clara.
- **Similitud 0.3-0.5**: Alguna relación semántica.
- **Similitud < 0.3**: Poco relacionado.

**Ejemplo**:

- "neural" (similitud a "machine learning" = 0.72): Relacionado en dominio IA.
- "training" (similitud a "fine-tuning" = 0.85): Concepto muy relacionado.
- "cat" (similitud a "generative models" = 0.05): Sin relación.

---

### Etapa 5: Evaluación de Precisión

**Función**: `evaluate_precision()`

**Objetivo**: Validar qué tan precisas son las palabras asociadas encontradas.

#### Método 1: Similitud Semántica (Word2Vec)

1. Para cada palabra asociada descubierta:
   - Calcula similitud del coseno respecto a **cada palabra de categoría**.
   - Retiene similitud máxima.
2. Calcula **promedio de similitudes**.
3. Normaliza a rango [0, 1].

**Fórmula**:
$$\text{Precisión} = \frac{1}{n} \sum_{i=1}^{n} \max_j(\text{sim}(palabra_i, categoria_j))$$

**Interpretación**:

- **Precisión > 0.75**: Excelente (palabras muy relacionadas).
- **Precisión 0.5-0.75**: Buena (palabras relacionadas).
- **Precisión 0.25-0.5**: Media (algunas asociaciones válidas).
- **Precisión < 0.25**: Baja (palabras no muy relacionadas).

#### Método 2: Similitud de Jaccard (Fallback)

Si Word2Vec no está disponible:
$$J(A, B) = \frac{|A \cap B|}{|A \cup B|}$$

donde A y B son conjuntos de caracteres de palabras.

---

## 📊 Resultados Generados

### Archivo JSON: `word_frequency_analysis.json`

Estructura completa:

```json
{
  "category": "Concepts of Generative AI in Education",
  "category_words": [
    "Generative models",
    "Prompting",
    ...
  ],
  "category_frequencies": {
    "Generative models": 45,
    "Prompting": 38,
    ...
  },
  "associated_words": {
    "tfidf": [
      ["transformer", 0.8231],
      ["neural", 0.7654],
      ...
    ],
    "bigram": [
      ["machine", 8.32],
      ["deep", 7.81],
      ...
    ],
    "word2vec": [
      ["training", 0.8512],
      ["model", 0.7923],
      ...
    ]
  },
  "precision_scores": {
    "tfidf": 0.74,
    "bigram": 0.81,
    "word2vec": 0.79
  },
  "best_method": {
    "name": "bigram",
    "score": 0.81
  }
}
```

### Visualizaciones

1. **`category_frequencies.png`**: Gráfico de barras horizontal con frecuencias de palabras de categoría.
2. **`associated_words_[metodo].png`**: Gráficos individuales para cada método con palabras asociadas.
3. **`comparison_methods.png`**: Gráfico comparativo de precisión de los tres métodos.

---

## 📁 Archivos Clave del Módulo

- [src/analysis/word_frequency.py](src/analysis/word_frequency.py): Clase `WordFrequencyAnalyzer` con toda la lógica de análisis.
- [src/word_frequency_analyzer.py](src/word_frequency_analyzer.py): Script de orquestación y flujo principal.
- [run_word_frequency_analysis.py](run_word_frequency_analysis.py): Punto de entrada para ejecución desde terminal.

---

## 🚀 Cómo Ejecutar el Análisis

### Opción 1: Desde el Menú Interactivo

```bash
python main.py
# Seleccionar opción 4: "Análisis de frecuencia de palabras"
```

### Opción 2: Ejecución Directa

```bash
python run_word_frequency_analysis.py
```

### Opción 3: Con Archivo CSV Personalizado

```bash
python run_word_frequency_analysis.py --csv /ruta/a/custom_articles.csv --output custom_results/
```

---

## 📈 Interpretación de Resultados

### Comparativa de Métodos

| **Método**         | **Mejor para**                | **Fortalezas**                                | **Debilidades**                     |
| ------------------ | ----------------------------- | --------------------------------------------- | ----------------------------------- |
| **TF-IDF**         | Términos técnicos específicos | Identifica palabras clave del corpus; rápido  | No considera contexto semántico     |
| **Bigramas (PMI)** | Asociaciones contextuales     | Detecta frases naturales; muy específico      | Requiere coocurrencia explícita     |
| **Word2Vec**       | Relaciones semánticas         | Encuentra sinónimos; domina dominio semántico | Lento; requiere modelo preentrenado |

### Ejemplo de Análisis Completo

**Categoría**: Concepts of Generative AI in Education

**Frecuencias encontradas**:

```
Generative models:     45 apariciones
Machine learning:      52 apariciones
Prompting:            38 apariciones
Fine-tuning:          22 apariciones
...
```

**Palabras asociadas por método**:

**TF-IDF** (distintivas del corpus):

- transformer (0.82)
- neural (0.71)
- attention (0.68)

**Bigramas** (frases naturales):

- machine learning (PMI=8.32)
- deep learning (PMI=7.81)
- large language (PMI=7.45)

**Word2Vec** (semánticamente relacionadas):

- training (0.85)
- models (0.79)
- networks (0.76)

**Precisión evaluada**:

- TF-IDF: 0.74 (buena)
- Bigramas: 0.81 ✓ **MEJOR**
- Word2Vec: 0.79 (buena)

**Recomendación**: Usar método **Bigramas** por su mayor precisión (0.81) y capacidad de detectar frases naturales coherentes en el contexto de educación.

---

## ▶️ Instrucciones de Uso Paso a Paso

1. **Preparar datos**: Ejecuta primero el pipeline de procesamiento para generar `data/processed/unique_entries.csv`.

2. **Ejecutar análisis**:

   ```bash
   python run_word_frequency_analysis.py
   ```

3. **Revisar resultados** en `word_frequency_results/`:
   - Abre `word_frequency_analysis.json` para ver datos completos.
   - Visualiza gráficos PNG para entender distribuciones.

4. **Interpretar resultados** usando la tabla comparativa anterior.

Este análisis proporciona información valiosa sobre qué conceptos dominan en los abstracts y descubre nuevas palabras asociadas que enriquecen la comprensión del tema.

# Requerimiento 4: Clustering Jerárquico de Abstracts

## Descripción General

Este requerimiento implementa **tres algoritmos de agrupamiento jerárquico** para construir un **dendrograma** que representa la similitud entre abstracts de artículos científicos. El flujo completo incluye preprocesamiento del texto, cálculo de similitud, aplicación de clustering y visualización, además de evaluación para elegir el algoritmo más coherente basándose en la **correlación cofenética**.

### Objetivo

Determinar cuál de los tres algoritmos (Single Linkage, Complete Linkage y Average Linkage) produce agrupamientos más coherentes mediante una métrica cuantitativa de evaluación.

---

## 🛠️ Tecnologías y Librerías

- **numpy**: Operaciones matriciales, transformación de similitud a distancia y operaciones numéricas.
- **scikit-learn** (`TfidfVectorizer`, `cosine_similarity`): Vectorización TF-IDF y cálculo de similitud del coseno.
- **scipy** (`scipy.cluster.hierarchy`): Algoritmos de linkage (single, complete, average) y cálculo de correlación cofenética.
- **matplotlib**: Generación y guardado de dendrogramas de alta resolución (300 dpi).
- **nltk**: Tokenización, eliminación de stopwords en inglés y stemming (Porter Stemmer) cuando están disponibles los recursos.
- **pandas**: Lectura de datos y manipulación de DataFrames.
- **re (regex)**: Normalización y limpieza de texto.

---

## 🔄 Pipeline de Procesamiento

### Etapa 1: Selección de Artículos

- El usuario visualiza la lista de artículos disponibles con título y autores (truncados si es necesario).
- Puede seleccionar artículos específicos (ej: `1,3,5,10`) o dejar en blanco para usar todos.
- **Mínimo requerido**: 2 artículos (constraste mínimo para clustering).

### Etapa 2: Preprocesamiento del Texto

#### Limpieza Básica (siempre ejecutada)

- Conversión a minúsculas para uniformidad.
- Eliminación de puntuación: `re.sub(r'[^\w\s]', '', text)`.
- Normalización de espacios: `re.sub(r'\s+', ' ', text).strip()`.

#### Preprocesamiento Avanzado (si NLTK está disponible)

- **Tokenización**: Separación del texto en palabras usando `nltk.tokenize.word_tokenize`.
- **Eliminación de Stopwords**: Remoción de palabras comunes en inglés (`nltk.corpus.stopwords`).
- **Stemming**: Reducción de palabras a su raíz usando `PorterStemmer` (ej: "running" → "run", "networks" → "network").

#### Vectorización

- **Opción 1**: TF-IDF con `sklearn.feature_extraction.text.TfidfVectorizer` (máximo 1000 características).
  - TF (Term Frequency): Frecuencia del término en el documento.
  - IDF (Inverse Document Frequency): Logaritmo de (documentos totales / documentos con el término).
  - Fórmula: $\text{TF-IDF}(t,d) = \text{TF}(t,d) \times \text{IDF}(t)$.
- **Opción 2 (fallback)**: Bag-of-Words simple si scikit-learn no está disponible.

### Etapa 3: Cálculo de Matriz de Similitud

El usuario elige la métrica:

| Métrica                     | Fórmula                                         | Interpretación                                            | Implementación                 |
| --------------------------- | ----------------------------------------------- | --------------------------------------------------------- | ------------------------------ | --------- | --- | ------------------------------- | -------------------------------------------- |
| **Cosine** (predeterminada) | $\cos(\theta) = \frac{\vec{A} \cdot \vec{B}}{\\ | \vec{A}\\                                                 | \\                             | \vec{B}\\ | }$  | Valores en [0,1]; 1 = idénticos | `sklearn.metrics.pairwise.cosine_similarity` |
| **Euclidean**               | $d = \sqrt{\sum_{i}(A_i - B_i)^2}$              | Distancia; convertida a similitud con $s = \frac{1}{1+d}$ | `scipy.spatial.distance.pdist` |
| **Manhattan**               | $d = \sum_i \|A_i - B_i\|$                      | Distancia taxicab; convertida a similitud                 | `scipy.spatial.distance.pdist` |
| **Jaccard**                 | $J = \frac{\|A \cap B\|}{\|A \cup B\|}$         | Proporción de coincidencia; valores en [0,1]              | `scipy.spatial.distance.pdist` |

**Nota**: Si faltan scipy y scikit-learn, se usa similitud por producto punto normalizado: $s_{ij} = \frac{\vec{v_i} \cdot \vec{v_j}}{\\|\vec{v_i}\\| \\|\vec{v_j}\\|}$.

### Etapa 4: Clustering Jerárquico

Se implementan **tres algoritmos** sobre la matriz de distancia (transformada desde similitud):

#### Single Linkage (Vecino Más Cercano)

- **Fórmula**: $D(C_i, C_j) = \min(d(x, y))$ para $x \in C_i, y \in C_j$.
- **Características**:
  - Tiende a formar **cadenas alargadas** (efecto "atrapar cadena").
  - Sensible al ruido y outliers.
  - Detecta bien estructuras no esféricas.
- **Implementación**: `scipy.cluster.hierarchy.linkage(distance_matrix, method='single')`.

#### Complete Linkage (Vecino Más Lejano)

- **Fórmula**: $D(C_i, C_j) = \max(d(x, y))$ para $x \in C_i, y \in C_j$.
- **Características**:
  - Produce **clusters compactos y esféricos**.
  - Menos sensible a ruido que single linkage.
  - Tiende a generar clusters de tamaño similar.
- **Implementación**: `scipy.cluster.hierarchy.linkage(distance_matrix, method='complete')`.

#### Average Linkage / UPGMA (Promedio)

- **Fórmula**: $D(C_i, C_j) = \frac{\sum_{x \in C_i, y \in C_j} d(x, y)}{|C_i| \times |C_j|}$.
- **Características**:
  - **Equilibrio** entre single y complete.
  - Menos extremo que ambos métodos.
  - Usado tradicionalmente en biología (UPGMA = Unweighted Pair Group Method with Arithmetic Mean).
- **Implementación**: `scipy.cluster.hierarchy.linkage(distance_matrix, method='average')`.

#### Manejo de Datasets Grandes

- Si $n > 1000$ documentos, se selecciona un **subconjunto aleatorio de 1000** usando `np.random.default_rng(42)` para reproducibilidad.
- Evita problemas de recursión excesiva en scipy.

### Etapa 5: Visualización del Dendrograma

- **Función**: `scipy.cluster.hierarchy.dendrogram` con orientación `'right'` (horizontal).
- **Etiquetas**:
  - Si documentos ≤ 30: Títulos acortados a 70 caracteres.
  - Si documentos > 30: Identificadores genéricos "Doc 1", "Doc 2", etc.
- **Parámetros**:
  - `distance_sort='descending'`: Ordena distancias descendentemente.
  - `show_leaf_counts=True`: Muestra cantidad de elementos en cada nodo.
  - `leaf_font_size=10`: Tamaño de fuente para etiquetas.
- **Guardado**: PNG de 300 dpi con nombre `{algoritmo}_{metrica}_{timestamp}.png`.

### Etapa 6: Evaluación de Coherencia

#### Correlación Cofenética (Cophenetic Correlation Coefficient - CCC)

**Definición**: Mide qué tan bien el dendrograma preserva las distancias originales entre pares de objetos.

**Fórmula**:
$$c = \frac{\text{cov}(d_{\text{original}}, d_{\text{dendrograma}})}{\sigma_{d_{\text{original}}} \times \sigma_{d_{\text{dendrograma}}}}$$

donde:

- $d_{\text{original}}$: Distancias entre pares en la matriz de distancia original.
- $d_{\text{dendrograma}}$: Distancias entre pares en el dendrograma (altura en el árbol).
- $\text{cov}$: Covarianza.
- $\sigma$: Desviación estándar.

**Interpretación**:

- **Rango**: [-1, 1], típicamente [0, 1] para clustering.
- **CCC ≈ 1**: Dendrograma preserva perfectamente las distancias originales → **Agrupamiento coherente**.
- **CCC ≈ 0.7 - 0.9**: Buena representación.
- **CCC < 0.7**: Distorsión significativa; el algoritmo puede no ser adecuado para este dataset.

**Implementación**: `scipy.cluster.hierarchy.cophenet(Z, pdist(distance_matrix))`.

#### Modo Comparativo

En el modo de comparación, se ejecutan los **tres algoritmos** con la misma métrica y se elige el algoritmo con **mayor CCC**.

---

## 📊 Comparación de Algoritmos

| Aspecto                    | Single Linkage                 | Complete Linkage                  | Average Linkage   |
| -------------------------- | ------------------------------ | --------------------------------- | ----------------- |
| **Estructura de clusters** | Cadenas alargadas              | Compactos y esféricos             | Equilibrio        |
| **Sensibilidad a ruido**   | Alta                           | Baja                              | Media             |
| **Casos de uso**           | Datos con estructura en cadena | Datos con clusters bien definidos | Propósito general |
| **Complejidad temporal**   | O(n²)                          | O(n²)                             | O(n²)             |
| **CCC típico**             | Variable (bajo si hay ruido)   | Usualmente alto                   | Alto a medio      |

---

## 📁 Archivos Clave del Módulo

- [preprocessing.py](src/clustering/preprocessing.py): Limpieza de texto, vectorización TF-IDF, fallback a BoW.
- [similarity.py](src/clustering/similarity.py): Cálculo de matriz de similitud con múltiples métricas.
- [algorithms.py](src/clustering/algorithms.py): Implementaciones de single, complete y average linkage.
- [evaluation.py](src/clustering/evaluation.py): Cálculo de correlación cofenética.
- [visualization.py](src/clustering/visualization.py): Generación y guardado de dendrogramas.
- [selection.py](src/clustering/selection.py): Selección interactiva de artículos.
- [main.py](src/clustering/main.py): Orquestación del flujo completo, menú y comparación.
- [utils.py](src/clustering/utils.py): Verificación de dependencias.
- [**init**.py](src/clustering/__init__.py): Punto de entrada del módulo.

---

## 🚀 Cómo Ejecutar el Requerimiento 4

### Opción 1: Desde el Menú Interactivo

```bash
python main.py
# Seleccionar opción 6: "Clustering jerárquico de abstracts"
```

### Opción 2: Ejecución Directa

```bash
python -c "from src.clustering import run_clustering_activity; run_clustering_activity()"
```

### Flujo Interactivo

1. **Carga de datos**: Lee `data/processed/unique_entries.csv`.
2. **Selección de artículos**: Muestra lista de artículos disponibles.
   - Opción: Seleccionar específicos (ej: `1,3,5`) o todos (Enter).
3. **Selección de métrica**: Elige similaridad (cosine/euclidean/manhattan/jaccard).
4. **Opciones de clustering**:
   - Opción A: Ejecutar un algoritmo específico.
   - Opción B: Comparar los tres algoritmos y elegir el mejor por CCC.
5. **Generación de resultados**.

---

## 📈 Resultados Generados

### Dendrogramas (PNG)

- Ubicación: `clustering_results/dendrograms/`.
- Nombre: `{algoritmo}_{metrica}_{timestamp}.png`.
- Contenido: Árbol jerárquico con etiquetas de documentos.

### Reportes de Evaluación (TXT)

- Ubicación: `clustering_results/evaluations/`.
- Nombre: `{algoritmo}_{metrica}_{timestamp}.txt` o `comparison_{metrica}_{timestamp}.txt`.
- Contenido:
  - **Opción individual**: Algoritmo usado, métrica, correlación cofenética, ruta del dendrograma.
  - **Opción comparativa**: Tabla con los tres algoritmos, sus CCC y recomendación del mejor.

### Ejemplo de Reporte Individual

```
=== CLUSTERING INDIVIDUAL ===
Algoritmo: Complete Linkage
Métrica: cosine
Correlación Cofenética: 0.8742

Dendrograma guardado en: clustering_results/dendrograms/complete_linkage_cosine_20250915-225320.png
```

### Ejemplo de Reporte Comparativo

```
=== COMPARACIÓN DE ALGORITMOS ===
Métrica: cosine
Artículos analizados: 25

Resultados por algoritmo:
1. Single Linkage
   - Correlación Cofenética: 0.7234
   - Dendrograma: clustering_results/dendrograms/single_linkage_cosine_20250915-225509.png

2. Complete Linkage
   - Correlación Cofenética: 0.8742
   - Dendrograma: clustering_results/dendrograms/complete_linkage_cosine_20250915-230253.png

3. Average Linkage
   - Correlación Cofenética: 0.8156
   - Dendrograma: clustering_results/dendrograms/average_linkage_cosine_20250915-230345.png

=== RECOMENDACIÓN ===
Mejor algoritmo: Complete Linkage (CCC = 0.8742)
Razón: Preserva mejor las distancias originales y produce clusters más coherentes.
```

---

## 🔍 Interpretación de Resultados

### Cuando elegir cada algoritmo

**Single Linkage es mejor si:**

- Los datos tienen estructuras no esféricas o en cadena.
- Buscas encontrar outliers (forman ramas cortas).
- CCC es comparable a otros a pesar del efecto cadena.

**Complete Linkage es mejor si:**

- Quieres clusters compactos y bien separados.
- Los datos tienen agrupaciones naturales esféricas.
- CCC es consistentemente alto (>0.85).

**Average Linkage es mejor si:**

- Quieres un compromiso sin sesgo extremo.
- Los datos tienen distribuciones heterogéneas.
- Buscas robustez general.

### Ejemplo Práctico

Para un conjunto de 25 abstracts sobre "generative AI":

- **Single Linkage (CCC=0.72)**: Forma cadenas de conceptos conectados (encoder → decoder → transformer).
- **Complete Linkage (CCC=0.87)**: Agrupa artículos por tema específico (GPT, diffusion models, vision transformers).
- **Average Linkage (CCC=0.82)**: Equilibra ambas perspectivas.

**Recomendación**: Complete Linkage por su mayor CCC y clusters más interpretables.

---

# Requerimiento 5: Análisis Visual de la Producción Científica

## Descripción General

Este requerimiento implementa un módulo de visualización avanzada para analizar gráficamente la producción académica y científica obtenida en los pasos anteriores. Proporciona una perspectiva clara y rápida sobre métricas geográficas, de contenido y temporales de la colección de artículos.

Las visualizaciones generadas son:
1. **Mapa de Calor (Geográfico)**: Distribución global de artículos basándose en el país de afiliación del primer autor.
2. **Nube de Palabras (Word Cloud)**: Representación visual dinámica de los términos más frecuentes en los abstracts y keywords de los estudios.
3. **Línea Temporal (Timeline)**: Evolución cronológica de las publicaciones de manera global y desglosada por las 5 principales revistas/fuentes.
4. **Reporte Consolidado PDF**: Exportación de las tres visualizaciones anteriores a un documento PDF único para fácil distribución y presentación.

### Objetivo

Convertir los datos tabulares y textuales en gráficos interpretables, revelando las tendencias geográficas, temáticas y temporales del área de "Inteligencia Artificial Generativa".

---

## 🛠️ Tecnologías y Algoritmos Utilizados

### Librerías de Visualización y Análisis
- **plotly.express**: Creación interactiva y renderizado del mapa de calor geográfico (Choropleth).
- **wordcloud**: Algoritmo para la generación dinámica de la nube de palabras a partir de frecuencias de texto.
- **matplotlib (pyplot & PdfPages)**: Generación de gráficos de línea temporal y exportación combinada de múltiples figuras a formato PDF.
- **pandas & numpy**: Manipulación de datos, agrupación (groupby) para las series de tiempo y manejo de datos faltantes/nulos.
- **pycountry**: Identificación y estandarización de nombres de países para la proyección en el mapa.

---

## 🔄 Detalles de Implementación

### 1. Mapa de Calor (Distribución Geográfica)
- **Algoritmo de Extracción**: 
  - Se identifica la afiliación o "address" ("país") extraída de los artículos (normalmente a partir del primer autor o la metadata).
  - Se aplica un **algoritmo de detección de país** combinando un diccionario de alias comunes (`USA`, `UK`, `South Korea`, etc.) con el catálogo oficial provisto por la librería `pycountry` (`COUNTRY_LOOKUP`).
- **Renderizado**: Se utiliza la función `choropleth` de Plotly Express, mapeando el conteo de artículos por país a una escala de color continua (`YlOrRd`), donde los colores más intensos representan los países con mayor producción científica.

### 2. Nube de Palabras Dinámica
- **Algoritmo de Procesamiento**:
  - Se concatenan todos los `abstracts` y `keywords` de la base de datos en un único gran corpus de texto.
  - La nube de palabras se genera de manera dinámica; es decir, cada vez que se agregan nuevos artículos al CSV de entrada (`unique_entries.csv`), la representación se recalcula considerando las nuevas frecuencias léxicas.
- **Visualización**: Se utiliza la librería `wordcloud` configurada para dibujar las palabras más recurrentes en tamaños directamente proporcionales a su frecuencia. Luego se renderiza usando `matplotlib`.

### 3. Línea Temporal de Publicaciones
- **Algoritmo Temporal**:
  - Se limpia y convierte la columna `year` a formato numérico, filtrando artículos sin fecha.
  - Para identificar la fuente de publicación, se prioriza la columna `journal`; si no está disponible, se hace un fallback a la columna `booktitle`.
  - Se realizan dos operaciones de agrupación (`groupby`): una para el total general de publicaciones por año, y otra para obtener el Top 5 de las fuentes más recurrentes a lo largo del tiempo.
- **Visualización**: Se generan dos gráficos de líneas compartiendo el eje X (Años) utilizando `matplotlib`. Esto permite observar tanto el crecimiento general del campo como el comportamiento de las principales revistas en la misma ventana de tiempo.

### 4. Exportación a PDF
- **Procedimiento**:
  - Las tres gráficas generadas previamente se guardan como imágenes estáticas `.png`.
  - Mediante la clase `PdfPages` de `matplotlib.backends.backend_pdf`, se crea un único documento iterando sobre las imágenes generadas, donde cada figura se agrega como una página completa del archivo final (`visual_report.pdf`).

---

## 🚀 Cómo Ejecutar el Análisis Visual

### Mediante el Menú Principal
El análisis visual está completamente integrado en el flujo principal del proyecto.

```bash
python main.py
```
Seleccione la opción **`7. Analisis visual de produccion cientifica`**.

### Ejecución Independiente por Consola
Se puede ejecutar el script dedicado pasando argumentos personalizados (como la ruta del CSV o del directorio de salida):

```bash
python run_visual_production_analysis.py --csv data/processed/unique_entries.csv --output visual_results
```

**Salida Esperada**:
El sistema creará un directorio de salida (por defecto `visual_results/`) conteniendo:
- `geo_heatmap.png`
- `word_cloud.png`
- `timeline.png`
- `visual_report.pdf` (Reporte consolidado)
