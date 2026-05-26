import argparse
from src.analysis.production_visualizer import run_visual_production_analysis


def main() -> None:
    parser = argparse.ArgumentParser(description='Analisis visual de produccion cientifica')
    parser.add_argument('--csv', dest='csv_path', type=str,
                        default='data/processed/unique_entries.csv',
                        help='Ruta al archivo CSV de articulos')
    parser.add_argument('--output', dest='output_dir', type=str,
                        default='visual_results',
                        help='Directorio de salida para imagenes y PDF')

    args = parser.parse_args()

    results = run_visual_production_analysis(args.csv_path, args.output_dir)

    print('\n=== ANALISIS VISUAL COMPLETADO ===')
    print(f"Mapa de calor: {results.get('heatmap')}")
    print(f"Nube de palabras: {results.get('word_cloud')}")
    print(f"Linea temporal: {results.get('timeline')}")
    print(f"PDF: {results.get('pdf')}")


if __name__ == '__main__':
    main()
