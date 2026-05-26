"""
Script para análisis de frecuencia de palabras en abstracts de artículos científicos.
Implementa el Requerimiento 3 del proyecto.
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np
from typing import List, Dict, Tuple
import json
import matplotlib.pyplot as plt

# Asegurar que los módulos del proyecto sean accesibles
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Importar nuestro módulo de análisis
from analysis.word_frequency import WordFrequencyAnalyzer

# Definir la categoría y palabras asociadas para el análisis
CATEGORY = "Concepts of Generative AI in Education"
CATEGORY_WORDS = [
    "Generative models",
    "Prompting",
    "Machine learning",
    "Multimodality",
    "Fine-tuning",
    "Training data",
    "Algorithmic bias",
    "Explainability",
    "Transparency",
    "Ethics",
    "Privacy",
    "Personalization",
    "Human-AI interaction",
    "AI literacy",
    "Co-creation"
]

def load_articles(csv_path: str) -> pd.DataFrame:
    """Carga artículos desde un archivo CSV."""
    try:
        df = pd.read_csv(csv_path)
        
        if 'abstract' not in df.columns:
            raise ValueError("El archivo CSV debe contener una columna 'abstract'")
        
        # Filtrar artículos sin abstract
        df = df.dropna(subset=['abstract'])
        
        if len(df) == 0:
            raise ValueError("No hay artículos con abstract para analizar")
        
        return df
    except Exception as e:
        print(f"Error al cargar artículos: {e}")
        sys.exit(1)

def analyze_word_frequencies(df: pd.DataFrame, output_dir: str):
    """
    Analiza frecuencias de palabras en los abstracts de los artículos.
    
    Args:
        df: DataFrame con los artículos
        output_dir: Directorio donde guardar los resultados
    """
    print("\n=== ANÁLISIS DE FRECUENCIA DE PALABRAS ===")
    
    # Crear analizador
    analyzer = WordFrequencyAnalyzer()
    
    # Obtener lista de abstracts
    abstracts = df['abstract'].tolist()
    print(f"Analizando {len(abstracts)} abstracts...")
    
    # Calcular frecuencias para las palabras de la categoría
    print("\nCalculando frecuencia de palabras de la categoría...")
    category_frequencies = analyzer.find_frequency_for_category(abstracts, CATEGORY_WORDS)
    
    # Mostrar resultados
    print(f"\nFrecuencias para la categoría '{CATEGORY}':")
    for word, freq in sorted(category_frequencies.items(), key=lambda x: x[1], reverse=True):
        print(f"  - {word}: {freq}")
    
    # Generar gráfico de frecuencias
    freq_chart_path = os.path.join(output_dir, "category_frequencies.png")
    analyzer.plot_category_frequencies(category_frequencies, 
                                      f"Frecuencia de palabras - {CATEGORY}",
                                      freq_chart_path)
    print(f"Gráfico de frecuencias guardado en: {freq_chart_path}")
    
    # Extraer palabras asociadas
    print("\nExtrayendo palabras asociadas (esto puede tomar unos minutos)...")
    associated_words = analyzer.extract_associated_words(abstracts, CATEGORY_WORDS, 
                                                      top_n=15, 
                                                      methods=['tfidf', 'bigram', 'word2vec'])
    
    # Mostrar palabras asociadas por método
    for method, words in associated_words.items():
        print(f"\nPalabras asociadas encontradas con método '{method}':")
        for word, score in words:
            print(f"  - {word}: {score:.4f}")
    
    # Generar gráficos de palabras asociadas
    assoc_chart_path = os.path.join(output_dir, "associated_words.png")
    analyzer.plot_associated_words(associated_words, 
                                 f"Palabras asociadas - {CATEGORY}",
                                 assoc_chart_path)
    print(f"Gráficos de palabras asociadas guardados con patrón: {assoc_chart_path}")
    
    # Evaluar precisión de las palabras asociadas
    print("\nEvaluando precisión de las palabras asociadas...")
    precision_scores = {}
    
    for method, words_with_scores in associated_words.items():
        if not words_with_scores:
            precision_scores[method] = 0.0
            continue
            
        # Extraer solo las palabras (sin puntuaciones)
        words_only = [word for word, _ in words_with_scores]
        
        # Evaluar precisión
        precision = analyzer.evaluate_precision(words_only, CATEGORY_WORDS)
        precision_scores[method] = precision
        
        print(f"  - Precisión del método '{method}': {precision:.4f}")
    
    # Determinar el mejor método según precisión
    best_method = max(precision_scores.items(), key=lambda x: x[1])
    print(f"\nEl método con mayor precisión es '{best_method[0]}' con una puntuación de {best_method[1]:.4f}")
    
    # Guardar resultados en JSON
    results = {
        "category": CATEGORY,
        "category_words": CATEGORY_WORDS,
        "category_frequencies": category_frequencies,
        "associated_words": {method: [(word, float(score)) for word, score in words] 
                           for method, words in associated_words.items()},
        "precision_scores": {method: float(score) for method, score in precision_scores.items()},
        "best_method": {
            "name": best_method[0],
            "score": float(best_method[1])
        }
    }
    
    json_path = os.path.join(output_dir, "word_frequency_analysis.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
        
    print(f"\nResultados completos guardados en: {json_path}")
    
    return results

def main():
    """Función principal para la herramienta de análisis de frecuencia de palabras."""
    print("=" * 70)
    print("  ANALIZADOR DE FRECUENCIA DE PALABRAS EN ABSTRACTS CIENTÍFICOS")
    print("=" * 70)
    
    parser = argparse.ArgumentParser(description='Analiza la frecuencia de palabras en abstracts de artículos científicos.')
    
    parser.add_argument('--csv', dest='csv_path', type=str,
                        help='Ruta al archivo CSV con los artículos a analizar')
    
    parser.add_argument('--output', dest='output_dir', type=str, default='word_frequency_results',
                        help='Directorio donde guardar los resultados (predeterminado: word_frequency_results)')
    
    args = parser.parse_args()
    
    # Si no se proporciona un archivo CSV, usar el de entradas únicas del pipeline principal
    if args.csv_path is None:
        default_csv = 'data/processed/unique_entries.csv'
        if os.path.exists(default_csv):
            args.csv_path = default_csv
            print(f"Utilizando archivo CSV por defecto: {default_csv}")
        else:
            print("Error: No se especificó un archivo CSV y no se encontró el archivo por defecto.")
            print("Ejecute primero el pipeline principal o proporcione un CSV con --csv")
            sys.exit(1)
    
    # Cargar artículos
    print(f"\nCargando artículos desde: {args.csv_path}")
    df = load_articles(args.csv_path)
    print(f"Se cargaron {len(df)} artículos con abstracts válidos.")
    
    # Crear directorio de salida si no existe
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
        print(f"Directorio de salida creado: {args.output_dir}")
    
    # Analizar frecuencias de palabras
    analyze_word_frequencies(df, args.output_dir)
    
    print("\n¡Análisis completado!")
    print(f"Todos los resultados y gráficos se guardaron en: {args.output_dir}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nOperación cancelada por el usuario.")
        sys.exit(0)
    except Exception as e:
        print(f"\nError inesperado: {e}")
        sys.exit(1)
