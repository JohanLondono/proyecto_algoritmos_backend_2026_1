from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from wordcloud import WordCloud
import plotly.express as px
import pycountry


def load_articles(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df.fillna('')
    return df


def extract_first_author(author_field: str) -> str:
    if not author_field:
        return ''
    if ' and ' in author_field:
        return author_field.split(' and ')[0].strip()
    return author_field.split(',')[0].strip()


def _build_country_lookup() -> Dict[str, str]:
    lookup: Dict[str, str] = {}
    for country in pycountry.countries:
        lookup[country.name.lower()] = country.name
        if hasattr(country, 'official_name'):
            lookup[country.official_name.lower()] = country.name
        if hasattr(country, 'common_name'):
            lookup[country.common_name.lower()] = country.name
    return lookup


COUNTRY_ALIASES = {
    'usa': 'United States',
    'u.s.a.': 'United States',
    'u.s.': 'United States',
    'united states of america': 'United States',
    'uk': 'United Kingdom',
    'u.k.': 'United Kingdom',
    'england': 'United Kingdom',
    'scotland': 'United Kingdom',
    'wales': 'United Kingdom',
    'russia': 'Russian Federation',
    'south korea': 'Korea, Republic of',
    'north korea': "Korea, Democratic People's Republic of",
    'iran': 'Iran, Islamic Republic of',
    'taiwan': 'Taiwan, Province of China',
    'viet nam': 'Viet Nam',
    'czech republic': 'Czechia',
    'brasil': 'Brazil'
}


COUNTRY_LOOKUP = _build_country_lookup()


def detect_country(text: str) -> Optional[str]:
    if not text:
        return None
    lowered = text.lower()
    for alias, target in COUNTRY_ALIASES.items():
        if alias in lowered:
            return target
    for key, target in COUNTRY_LOOKUP.items():
        if key in lowered:
            return target
    return None


def build_country_counts(df: pd.DataFrame) -> pd.DataFrame:
    countries: List[str] = []
    for _, row in df.iterrows():
        address = row.get('address', '')
        country = detect_country(str(address))
        if country:
            countries.append(country)
    if not countries:
        return pd.DataFrame(columns=['country', 'count'])
    counts = pd.Series(countries).value_counts().reset_index()
    counts.columns = ['country', 'count']
    return counts


def generate_geographic_heatmap(df: pd.DataFrame, output_path: Path) -> Optional[Path]:
    counts = build_country_counts(df)
    if counts.empty:
        return None

    fig = px.choropleth(
        counts,
        locations='country',
        locationmode='country names',
        color='count',
        color_continuous_scale='YlOrRd',
        title='Distribucion geografica por primer autor'
    )
    fig.update_layout(margin=dict(l=0, r=0, t=50, b=0))
    fig.write_image(str(output_path), scale=2)
    return output_path


def _build_text_corpus(df: pd.DataFrame) -> str:
    abstracts = df.get('abstract', pd.Series(dtype=str)).astype(str).tolist()
    keywords = df.get('keywords', pd.Series(dtype=str)).astype(str).tolist()
    joined = ' '.join(abstracts + keywords)
    return joined


def generate_word_cloud(df: pd.DataFrame, output_path: Path) -> Optional[Path]:
    text = _build_text_corpus(df)
    if not text.strip():
        return None

    cloud = WordCloud(width=1600, height=1000, background_color='white').generate(text)
    plt.figure(figsize=(12, 7))
    plt.imshow(cloud, interpolation='bilinear')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    return output_path


def _prepare_timeline_data(df: pd.DataFrame) -> Tuple[pd.Series, pd.DataFrame]:
    df = df.copy()
    df['year'] = pd.to_numeric(df.get('year', ''), errors='coerce')
    df = df.dropna(subset=['year'])
    df['year'] = df['year'].astype(int)

    source = df.get('journal', '').astype(str)
    booktitle = df.get('booktitle', '').astype(str)
    df['source'] = np.where(source.str.strip() != '', source, booktitle)
    df['source'] = df['source'].replace('', 'Unknown')

    total_by_year = df.groupby('year').size().sort_index()
    top_sources = df['source'].value_counts().head(5).index
    by_source = df[df['source'].isin(top_sources)].groupby(['year', 'source']).size().unstack(fill_value=0)
    return total_by_year, by_source


def generate_timeline(df: pd.DataFrame, output_path: Path) -> Optional[Path]:
    total_by_year, by_source = _prepare_timeline_data(df)
    if total_by_year.empty:
        return None

    fig, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=True)

    axes[0].plot(total_by_year.index, total_by_year.values, marker='o')
    axes[0].set_title('Publicaciones por anio')
    axes[0].set_ylabel('Cantidad')
    axes[0].grid(alpha=0.3)

    for source_name in by_source.columns:
        axes[1].plot(by_source.index, by_source[source_name], marker='o', label=source_name)
    axes[1].set_title('Publicaciones por anio y revista (top 5)')
    axes[1].set_xlabel('Anio')
    axes[1].set_ylabel('Cantidad')
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8, loc='upper left', bbox_to_anchor=(1.02, 1))

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    return output_path


def export_to_pdf(image_paths: Iterable[Optional[Path]], output_path: Path) -> Optional[Path]:
    valid_paths = [path for path in image_paths if path and path.exists()]
    if not valid_paths:
        return None

    with PdfPages(output_path) as pdf:
        for image_path in valid_paths:
            img = plt.imread(image_path)
            fig, ax = plt.subplots(figsize=(11, 8.5))
            ax.imshow(img)
            ax.axis('off')
            pdf.savefig(fig, bbox_inches='tight')
            plt.close(fig)
    return output_path


def run_visual_production_analysis(csv_path: str, output_dir: str) -> Dict[str, Optional[str]]:
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    df = load_articles(csv_path)

    heatmap_path = generate_geographic_heatmap(df, output_root / 'geo_heatmap.png')
    cloud_path = generate_word_cloud(df, output_root / 'word_cloud.png')
    timeline_path = generate_timeline(df, output_root / 'timeline.png')
    pdf_path = export_to_pdf([heatmap_path, cloud_path, timeline_path], output_root / 'visual_report.pdf')

    return {
        'heatmap': str(heatmap_path) if heatmap_path else None,
        'word_cloud': str(cloud_path) if cloud_path else None,
        'timeline': str(timeline_path) if timeline_path else None,
        'pdf': str(pdf_path) if pdf_path else None
    }
