"""
app.py — Frontend Streamlit para el proyecto de Análisis Bibliométrico
Expone los 5 requerimientos del backend como páginas interactivas.
"""

import os
import sys
import io
import tempfile
import traceback
from pathlib import Path
from typing import List, Optional
import warnings
warnings.filterwarnings("ignore")

# ── Asegurar que src/ sea accesible ──────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # Backend sin GUI para Streamlit

# ── Configuración de la página (debe ir primero) ─────────────────────────────
st.set_page_config(
    page_title="BiblioAnalytics — Análisis Bibliométrico",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
# CSS personalizado
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(
    """
    <style>
    /* ── Fuente y base ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #12152b 0%, #1a1d2e 100%);
        border-right: 1px solid #2d3060;
    }
    section[data-testid="stSidebar"] .block-container { padding-top: 1rem; }

    /* ── Botones de nav ── */
    div.stButton > button {
        width: 100%;
        border-radius: 10px;
        border: 1px solid #3d3f8f;
        background: transparent;
        color: #c5c9f5;
        font-weight: 500;
        padding: 0.55rem 1rem;
        margin-bottom: 4px;
        transition: all 0.2s ease;
    }
    div.stButton > button:hover {
        background: #2d3060;
        border-color: #6C63FF;
        color: #fff;
        transform: translateX(4px);
    }

    /* ── Tarjetas métricas ── */
    div[data-testid="metric-container"] {
        background: #1a1d2e;
        border: 1px solid #2d3060;
        border-radius: 12px;
        padding: 1rem;
        box-shadow: 0 4px 15px rgba(108,99,255,0.08);
    }

    /* ── Encabezados ── */
    h1 { color: #a89cf5 !important; }
    h2 { color: #8b87e8 !important; }
    h3 { color: #7570d8 !important; border-bottom: 1px solid #2d3060; padding-bottom: 0.3rem; }

    /* ── Tabs ── */
    div[role="tablist"] { border-bottom: 2px solid #2d3060; }
    button[role="tab"][aria-selected="true"] { color: #6C63FF !important; border-bottom-color: #6C63FF !important; }

    /* ── Dataframe ── */
    div[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }

    /* ── Alertas custom ── */
    .req-badge {
        display: inline-block;
        background: linear-gradient(135deg, #6C63FF, #a89cf5);
        color: white;
        border-radius: 20px;
        padding: 3px 14px;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        margin-bottom: 0.8rem;
    }
    .section-header {
        font-size: 1.6rem;
        font-weight: 700;
        color: #c5c9f5;
        margin-bottom: 0.3rem;
    }
    .section-desc {
        color: #7e829a;
        font-size: 0.92rem;
        margin-bottom: 1.5rem;
    }
    .status-ok { color: #4ade80; font-weight: 600; }
    .status-warn { color: #fbbf24; font-weight: 600; }
    .status-err { color: #f87171; font-weight: 600; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ══════════════════════════════════════════════════════════════════════════════
# Constantes y rutas
# ══════════════════════════════════════════════════════════════════════════════
RAW_DATA_DIR      = ROOT / "data" / "raw"
PROCESSED_DIR     = ROOT / "data" / "processed"
UNIQUE_CSV        = PROCESSED_DIR / "unique_entries.csv"
DUPLICATE_CSV     = PROCESSED_DIR / "duplicate_entries.csv"
SIMILARITY_DIR    = ROOT / "similarity_results"
WORD_FREQ_DIR     = ROOT / "word_frequency_results"
CLUSTERING_DIR    = ROOT / "clustering_results"
VISUAL_DIR        = ROOT / "visual_results"

CATEGORY_WORDS = [
    "Generative models", "Prompting", "Machine learning", "Multimodality",
    "Fine-tuning", "Training data", "Algorithmic bias", "Explainability",
    "Transparency", "Ethics", "Privacy", "Personalization",
    "Human-AI interaction", "AI literacy", "Co-creation",
]

ALGO_NAMES = {
    "levenshtein": "Levenshtein (Edit Distance)",
    "jaccard":     "Jaccard",
    "cosine_tfidf":"Coseno TF-IDF",
    "jaro_winkler":"Jaro-Winkler",
    "word2vec":    "Word2Vec / GloVe (IA)",
    "transformer": "BERT Sentence Transformer (IA)",
}

# ══════════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════════
def ensure_dirs():
    for d in [RAW_DATA_DIR, PROCESSED_DIR, SIMILARITY_DIR,
              WORD_FREQ_DIR, CLUSTERING_DIR, VISUAL_DIR,
              CLUSTERING_DIR / "dendrograms", CLUSTERING_DIR / "evaluations"]:
        d.mkdir(parents=True, exist_ok=True)

ensure_dirs()


def load_csv() -> Optional[pd.DataFrame]:
    """Carga el CSV procesado o retorna None."""
    if UNIQUE_CSV.exists():
        try:
            df = pd.read_csv(UNIQUE_CSV)
            df = df.fillna("")
            return df
        except Exception:
            return None
    return None


def page_header(req_num: str, title: str, description: str):
    st.markdown(f'<div class="req-badge">Requerimiento {req_num}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="section-header">{title}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="section-desc">{description}</div>', unsafe_allow_html=True)
    st.divider()


def show_csv_required():
    st.warning(
        "⚠️ **No se encontró el archivo de artículos procesado** (`data/processed/unique_entries.csv`).\n\n"
        "Ve a **Requerimiento 1 → Datos** para subir y procesar tus archivos `.bib`.",
        icon="📂"
    )


def fig_to_streamlit(fig):
    """Convierte una figura matplotlib a imagen y la muestra en Streamlit."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    buf.seek(0)
    st.image(buf, use_container_width=True)
    plt.close(fig)
    return buf


# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA: INICIO
# ══════════════════════════════════════════════════════════════════════════════
def render_home():
    st.markdown(
        """
        <div style="text-align:center; padding: 2rem 0 1rem 0;">
            <div style="font-size: 3rem; margin-bottom: 0.5rem;">🔬</div>
            <h1 style="font-size:2.4rem; margin:0;">BiblioAnalytics</h1>
            <p style="color:#7e829a; font-size:1.05rem; margin-top:0.5rem;">
                Plataforma de Análisis Bibliométrico · Inteligencia Artificial Generativa
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    # ── Estado del dataset ──
    df = load_csv()
    col1, col2, col3, col4 = st.columns(4)

    if df is not None:
        abstracts = df["abstract"].astype(str).str.strip()
        abstracts_ok = (abstracts != "").sum()
        years = pd.to_numeric(df.get("year", pd.Series(dtype=str)), errors="coerce").dropna()

        with col1:
            st.metric("📄 Artículos únicos", len(df))
        with col2:
            st.metric("📝 Con abstract", int(abstracts_ok))
        with col3:
            st.metric("📅 Rango de años",
                      f"{int(years.min())}–{int(years.max())}" if not years.empty else "—")
        with col4:
            dup_count = len(pd.read_csv(DUPLICATE_CSV)) if DUPLICATE_CSV.exists() else 0
            st.metric("🔁 Duplicados eliminados", dup_count)

        st.success(f"✅ Dataset cargado: `{UNIQUE_CSV.name}` — {len(df)} registros únicos")
    else:
        with col1: st.metric("📄 Artículos únicos", "—")
        with col2: st.metric("📝 Con abstract", "—")
        with col3: st.metric("📅 Rango de años", "—")
        with col4: st.metric("🔁 Duplicados eliminados", "—")
        st.info("ℹ️ Aún no hay datos procesados. Ve a **Req. 1** para cargar artículos.")

    st.divider()

    # ── Descripción de requerimientos ──
    st.subheader("📋 Requerimientos del Proyecto")
    reqs = [
        ("1", "📥", "Automatización de Datos",
         "Descarga y procesamiento automático de artículos de ACM e IEEE. Unificación y deduplicación del corpus bibliográfico."),
        ("2", "🔍", "Análisis de Similitud Textual",
         "Comparación de abstracts usando 4 algoritmos clásicos (Levenshtein, Jaccard, TF-IDF, Jaro-Winkler) y 2 de IA (Word2Vec, BERT)."),
        ("3", "📊", "Frecuencia de Palabras",
         "Cálculo de frecuencia de 15 conceptos clave de 'Generative AI in Education', extracción de palabras asociadas y evaluación de precisión."),
        ("4", "🌿", "Clustering Jerárquico",
         "Agrupamiento de abstracts mediante Single, Complete y Average Linkage. Generación de dendrogramas y métricas de evaluación."),
        ("5", "🗺️", "Visualización de Producción Científica",
         "Mapa de calor geográfico, nube de palabras dinámica, línea temporal por año/revista. Exportación a PDF."),
    ]

    for num, icon, title, desc in reqs:
        with st.expander(f"{icon} **Requerimiento {num}** — {title}", expanded=False):
            st.markdown(desc)

    st.divider()
    st.markdown(
        '<p style="color:#3d3f6a; font-size:0.8rem; text-align:center;">'
        'Universidad del Quindío · Análisis de Algoritmos 2025-2 · Cadena de búsqueda: "generative artificial intelligence"'
        "</p>",
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA: REQUERIMIENTO 1 — DATOS
# ══════════════════════════════════════════════════════════════════════════════
def render_req1():
    page_header(
        "1", "📥 Automatización de Descarga y Procesamiento de Datos",
        "Carga archivos BibTeX, procesa y deduplica el corpus bibliográfico.",
    )

    tab_upload, tab_view = st.tabs(["⬆️ Cargar y Procesar", "📋 Ver Artículos"])

    # ── TAB: Upload ──────────────────────────────────────────────────────────
    with tab_upload:
        st.markdown("### Subir archivos BibTeX (`.bib`)")
        st.markdown(
            "Sube uno o más archivos `.bib` exportados de ACM Digital Library o IEEE Xplore. "
            "El sistema los unificará y eliminará duplicados automáticamente."
        )

        uploaded_files = st.file_uploader(
            "Selecciona archivos .bib",
            type=["bib"],
            accept_multiple_files=True,
            key="bib_uploader",
        )

        col_proc, col_spacer = st.columns([1, 3])
        with col_proc:
            process_btn = st.button("🚀 Procesar archivos", type="primary", use_container_width=True)

        if process_btn:
            if not uploaded_files:
                st.error("❌ Primero sube al menos un archivo `.bib`.")
            else:
                with st.spinner("Procesando archivos bibliográficos…"):
                    try:
                        from src.processing.data_reader import load_and_normalize_bib_files
                        from src.processing.data_cleaner import unify_and_deduplicate

                        # Guardar archivos subidos en data/raw
                        RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
                        saved = []
                        for uf in uploaded_files:
                            dest = RAW_DATA_DIR / uf.name
                            dest.write_bytes(uf.read())
                            saved.append(dest.name)

                        st.info(f"📂 Archivos guardados en `data/raw/`: {', '.join(saved)}")

                        # Cargar y normalizar
                        raw_df = load_and_normalize_bib_files(str(RAW_DATA_DIR))

                        if raw_df.empty:
                            st.error("❌ No se pudieron extraer registros de los archivos.")
                        else:
                            st.info(f"📖 Total registros leídos: **{len(raw_df)}**")

                            # Deduplicar
                            PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
                            unify_and_deduplicate(
                                df=raw_df,
                                unique_output_path=str(UNIQUE_CSV),
                                duplicates_output_path=str(DUPLICATE_CSV),
                                deduplication_column="title",
                            )

                            final_df = pd.read_csv(UNIQUE_CSV)
                            dup_df   = pd.read_csv(DUPLICATE_CSV) if DUPLICATE_CSV.exists() else pd.DataFrame()

                            st.success("✅ Procesamiento completado exitosamente")

                            c1, c2, c3 = st.columns(3)
                            c1.metric("📥 Registros leídos", len(raw_df))
                            c2.metric("✅ Registros únicos", len(final_df))
                            c3.metric("🔁 Duplicados eliminados", len(dup_df))

                    except Exception as e:
                        st.error(f"❌ Error durante el procesamiento:\n```\n{traceback.format_exc()}\n```")

        # ── Estado actual ──
        st.divider()
        st.markdown("### Estado actual del corpus")

        if UNIQUE_CSV.exists():
            df = pd.read_csv(UNIQUE_CSV)
            st.success(f"✅ `unique_entries.csv` — **{len(df)}** artículos únicos")
        else:
            st.warning("⚠️ `unique_entries.csv` no existe todavía.")

        if DUPLICATE_CSV.exists():
            dup = pd.read_csv(DUPLICATE_CSV)
            st.info(f"ℹ️ `duplicate_entries.csv` — **{len(dup)}** duplicados registrados")

        raw_files = list(RAW_DATA_DIR.glob("*.bib")) if RAW_DATA_DIR.exists() else []
        if raw_files:
            st.markdown(f"📁 **Archivos `.bib` en `data/raw/`**: {', '.join(f.name for f in raw_files)}")

    # ── TAB: Ver artículos ───────────────────────────────────────────────────
    with tab_view:
        df = load_csv()
        if df is None:
            show_csv_required()
            return

        st.markdown(f"### 📋 Artículos procesados ({len(df)} registros únicos)")

        # Filtros
        fc1, fc2 = st.columns([2, 1])
        with fc1:
            search = st.text_input("🔎 Buscar en título o abstract", placeholder="Ingresa término…")
        with fc2:
            if "year" in df.columns:
                years_num = pd.to_numeric(df["year"], errors="coerce").dropna().astype(int)
                if not years_num.empty:
                    yr_range = st.slider(
                        "📅 Año",
                        int(years_num.min()), int(years_num.max()),
                        (int(years_num.min()), int(years_num.max())),
                    )
                else:
                    yr_range = None
            else:
                yr_range = None

        filtered = df.copy()
        if search:
            mask = (
                filtered.get("title", "").astype(str).str.contains(search, case=False, na=False) |
                filtered.get("abstract", "").astype(str).str.contains(search, case=False, na=False)
            )
            filtered = filtered[mask]
        if yr_range and "year" in filtered.columns:
            yr_num = pd.to_numeric(filtered["year"], errors="coerce")
            filtered = filtered[(yr_num >= yr_range[0]) & (yr_num <= yr_range[1])]

        # Columnas relevantes
        show_cols = [c for c in ["title", "authors", "year", "journal", "booktitle", "keywords"]
                     if c in filtered.columns]
        st.dataframe(
            filtered[show_cols].reset_index(drop=True),
            use_container_width=True,
            height=420,
        )
        st.caption(f"Mostrando {len(filtered)} de {len(df)} registros")

        # Descargar CSV
        csv_bytes = filtered.to_csv(index=False).encode()
        st.download_button(
            "⬇️ Descargar CSV filtrado",
            data=csv_bytes,
            file_name="articulos_filtrados.csv",
            mime="text/csv",
        )


# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA: REQUERIMIENTO 2 — SIMILITUD TEXTUAL
# ══════════════════════════════════════════════════════════════════════════════
def render_req2():
    page_header(
        "2", "🔍 Análisis de Similitud Textual",
        "Selecciona dos o más artículos y compara sus abstracts con algoritmos clásicos e IA.",
    )

    df = load_csv()
    if df is None:
        show_csv_required()
        return

    df_valid = df[df["abstract"].astype(str).str.strip() != ""].reset_index(drop=True)
    if len(df_valid) < 2:
        st.error("❌ Se necesitan al menos 2 artículos con abstract para comparar.")
        return

    # ── Selección de artículos ───────────────────────────────────────────────
    st.markdown("### 1️⃣ Seleccionar artículos")

    options = {
        i: f"[{i+1}] {str(row.get('title','Sin título'))[:80]}"
        for i, row in df_valid.iterrows()
    }

    selected_keys = st.multiselect(
        "Selecciona 2 o más artículos para comparar",
        options=list(options.keys()),
        format_func=lambda k: options[k],
        max_selections=10,
        placeholder="Escribe para buscar por título…",
    )

    # ── Selección de algoritmos ──────────────────────────────────────────────
    st.markdown("### 2️⃣ Seleccionar algoritmos")

    col_classic, col_ai = st.columns(2)
    with col_classic:
        st.markdown("**🏛️ Algoritmos Clásicos**")
        use_lev = st.checkbox("Levenshtein (Edit Distance)", value=True)
        use_jac = st.checkbox("Jaccard", value=True)
        use_cos = st.checkbox("Coseno TF-IDF", value=True)
        use_jw  = st.checkbox("Jaro-Winkler", value=True)
    with col_ai:
        st.markdown("**🤖 Algoritmos de IA**")
        st.caption("⏳ Los modelos de IA pueden tardar varios minutos en la primera carga.")
        use_w2v = st.checkbox("Word2Vec / GloVe", value=False)
        use_bert = st.checkbox("BERT Sentence Transformer", value=False)

    selected_algos = []
    if use_lev:  selected_algos.append("levenshtein")
    if use_jac:  selected_algos.append("jaccard")
    if use_cos:  selected_algos.append("cosine_tfidf")
    if use_jw:   selected_algos.append("jaro_winkler")
    if use_w2v:  selected_algos.append("word2vec")
    if use_bert: selected_algos.append("transformer")

    st.divider()
    run_btn = st.button("▶️ Ejecutar análisis de similitud", type="primary",
                        disabled=(len(selected_keys) < 2 or len(selected_algos) == 0))

    if len(selected_keys) < 2:
        st.caption("Selecciona al menos 2 artículos para continuar.")
    if len(selected_algos) == 0:
        st.caption("Selecciona al menos 1 algoritmo.")

    # ── Resultado ────────────────────────────────────────────────────────────
    if run_btn:
        with st.spinner("Analizando similitud entre abstracts…"):
            try:
                from src.similarity.analyzer import SimilarityAnalyzer

                analyzer = SimilarityAnalyzer()
                results = analyzer.analyze_abstracts_from_dataframe(
                    df=df_valid,
                    abstract_col="abstract",
                    ids=list(selected_keys),
                    algorithms=selected_algos,
                )
                st.session_state["sim_results"] = results

            except Exception as e:
                st.error(f"❌ Error en el análisis:\n```\n{traceback.format_exc()}\n```")
                return

    # ── Mostrar resultados ───────────────────────────────────────────────────
    if "sim_results" in st.session_state:
        results = st.session_state["sim_results"]
        articles = results["articles"]
        comparisons = results["comparisons"]
        matrices = results["similarity_matrices"]

        st.success(f"✅ Análisis completado — {len(comparisons)} comparación(es) realizadas")

        # Resumen en tabla
        st.markdown("### 📊 Tabla de Similitudes")

        rows = []
        for comp in comparisons:
            row = {
                "Artículo A": str(comp["article1"]["title"])[:50],
                "Artículo B": str(comp["article2"]["title"])[:50],
            }
            for algo, val in comp["summary"].items():
                row[ALGO_NAMES.get(algo, algo)] = f"{val:.4f}"
            rows.append(row)

        st.dataframe(pd.DataFrame(rows), use_container_width=True)

        # Matrices de calor por algoritmo
        if matrices:
            st.markdown("### 🌡️ Matrices de Similitud")
            import seaborn as sns

            titles_short = [str(a["title"])[:35] + "…" if len(str(a["title"])) > 35
                            else str(a["title"]) for a in articles]

            algo_tabs = st.tabs([ALGO_NAMES.get(a, a) for a in matrices.keys()])
            for tab, (algo, matrix) in zip(algo_tabs, matrices.items()):
                with tab:
                    fig, ax = plt.subplots(figsize=(max(6, len(articles)), max(5, len(articles)-1)))
                    fig.patch.set_facecolor("#1a1d2e")
                    ax.set_facecolor("#1a1d2e")
                    sns.heatmap(
                        np.array(matrix),
                        annot=True, fmt=".3f", cmap="YlOrRd",
                        xticklabels=titles_short,
                        yticklabels=titles_short,
                        ax=ax,
                        linewidths=0.5,
                        cbar_kws={"shrink": 0.8},
                    )
                    ax.set_title(f"Similitud — {ALGO_NAMES.get(algo, algo)}", color="#c5c9f5", pad=12)
                    plt.xticks(rotation=30, ha="right", color="#c5c9f5", fontsize=8)
                    plt.yticks(color="#c5c9f5", fontsize=8)
                    fig_to_streamlit(fig)

        # Detalle paso a paso
        st.markdown("### 📖 Explicaciones Detalladas")
        for i, comp in enumerate(comparisons):
            with st.expander(
                f"🔍 {str(comp['article1']['title'])[:40]}  ↔  {str(comp['article2']['title'])[:40]}"
            ):
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown(f"**Artículo A:** {comp['article1']['title']}")
                    st.text_area("Abstract A", comp["text1"][:600] + "…", height=120, key=f"abs_a_{i}")
                with c2:
                    st.markdown(f"**Artículo B:** {comp['article2']['title']}")
                    st.text_area("Abstract B", comp["text2"][:600] + "…", height=120, key=f"abs_b_{i}")

                for algo, data in comp["algorithms"].items():
                    sim = data.get("similarity", 0)
                    color = "#4ade80" if sim >= 0.7 else "#fbbf24" if sim >= 0.4 else "#f87171"
                    st.markdown(
                        f"**{ALGO_NAMES.get(algo, algo)}** — "
                        f"<span style='color:{color};font-size:1.1rem;font-weight:700;'>{sim:.4f}</span>",
                        unsafe_allow_html=True,
                    )
                    if "explanation" in data:
                        with st.expander("Ver explicación paso a paso"):
                            st.markdown(data["explanation"])


# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA: REQUERIMIENTO 3 — FRECUENCIA DE PALABRAS
# ══════════════════════════════════════════════════════════════════════════════
def render_req3():
    page_header(
        "3", "📊 Análisis de Frecuencia de Palabras",
        "Calcula la frecuencia de conceptos clave de 'Generative AI in Education' y extrae palabras asociadas.",
    )

    df = load_csv()
    if df is None:
        show_csv_required()
        return

    df_valid = df[df["abstract"].astype(str).str.strip() != ""].reset_index(drop=True)
    st.info(f"📄 Analizando **{len(df_valid)}** abstracts")

    # ── Palabras de categoría ────────────────────────────────────────────────
    with st.expander("🏷️ Palabras de la categoría (editable)", expanded=False):
        words_text = st.text_area(
            "Una palabra/frase por línea",
            "\n".join(CATEGORY_WORDS),
            height=280,
        )
        custom_words = [w.strip() for w in words_text.splitlines() if w.strip()]

    tab_freq, tab_assoc = st.tabs(["📈 Frecuencias de Categoría", "🔗 Palabras Asociadas"])

    # ── TAB: Frecuencias ─────────────────────────────────────────────────────
    with tab_freq:
        run_freq = st.button("▶️ Calcular frecuencias", type="primary")

        if run_freq or "freq_results" in st.session_state:
            if run_freq:
                with st.spinner("Calculando frecuencias…"):
                    try:
                        from src.analysis.word_frequency import WordFrequencyAnalyzer
                        analyzer = WordFrequencyAnalyzer()
                        abstracts = df_valid["abstract"].tolist()
                        freq = analyzer.find_frequency_for_category(abstracts, custom_words)
                        st.session_state["freq_results"] = freq
                    except Exception as e:
                        st.error(f"❌ Error:\n```\n{traceback.format_exc()}\n```")

            if "freq_results" in st.session_state:
                freq = st.session_state["freq_results"]
                sorted_freq = dict(sorted(freq.items(), key=lambda x: x[1], reverse=True))

                c1, c2 = st.columns([2, 1])
                with c1:
                    fig, ax = plt.subplots(figsize=(9, max(5, len(sorted_freq) * 0.38)))
                    fig.patch.set_facecolor("#1a1d2e")
                    ax.set_facecolor("#12152b")

                    words_list = list(sorted_freq.keys())
                    counts     = list(sorted_freq.values())
                    colors = plt.cm.plasma(np.linspace(0.2, 0.9, len(words_list)))

                    bars = ax.barh(words_list[::-1], counts[::-1], color=colors[::-1], edgecolor="none")
                    for bar, val in zip(bars, counts[::-1]):
                        ax.text(val + 0.3, bar.get_y() + bar.get_height() / 2,
                                str(val), va="center", ha="left", color="#c5c9f5", fontsize=9)

                    ax.set_xlabel("Frecuencia", color="#7e829a")
                    ax.set_title("Frecuencia de palabras clave — Generative AI in Education",
                                 color="#c5c9f5", fontweight="bold", pad=12)
                    ax.tick_params(colors="#c5c9f5", labelsize=9)
                    ax.spines[["top","right","bottom"]].set_visible(False)
                    ax.spines["left"].set_color("#2d3060")
                    ax.set_xlim(0, max(counts) * 1.15 if counts else 1)

                    plt.tight_layout()
                    fig_to_streamlit(fig)

                with c2:
                    freq_df = pd.DataFrame(
                        [(w, c) for w, c in sorted_freq.items()],
                        columns=["Concepto", "Frecuencia"]
                    )
                    st.dataframe(freq_df, use_container_width=True, height=400)

                    csv_bytes = freq_df.to_csv(index=False).encode()
                    st.download_button("⬇️ Descargar CSV", csv_bytes,
                                       "frecuencias.csv", "text/csv")

    # ── TAB: Palabras asociadas ──────────────────────────────────────────────
    with tab_assoc:
        st.markdown("Extrae hasta **15 palabras asociadas** usando tres métodos algorítmicos.")

        m_col1, m_col2, m_col3 = st.columns(3)
        with m_col1: use_tfidf   = st.checkbox("TF-IDF", value=True)
        with m_col2: use_bigram  = st.checkbox("Bigramas (PMI)", value=True)
        with m_col3: use_wv      = st.checkbox("Word2Vec / GloVe", value=False,
                                               help="Requiere descargar modelo (~200 MB la primera vez)")
        top_n = st.slider("Número máximo de palabras", 5, 20, 15)

        methods = []
        if use_tfidf:  methods.append("tfidf")
        if use_bigram: methods.append("bigram")
        if use_wv:     methods.append("word2vec")

        run_assoc = st.button("▶️ Extraer palabras asociadas", type="primary",
                              disabled=len(methods) == 0)

        if run_assoc:
            with st.spinner("Extrayendo palabras asociadas (puede tardar unos minutos)…"):
                try:
                    from src.analysis.word_frequency import WordFrequencyAnalyzer
                    analyzer = WordFrequencyAnalyzer()
                    abstracts = df_valid["abstract"].tolist()
                    assoc = analyzer.extract_associated_words(
                        abstracts, custom_words, top_n=top_n, methods=methods
                    )
                    st.session_state["assoc_results"] = assoc
                except Exception as e:
                    st.error(f"❌ Error:\n```\n{traceback.format_exc()}\n```")

        if "assoc_results" in st.session_state:
            assoc = st.session_state["assoc_results"]

            # Mostrar por método
            method_labels = {"tfidf": "TF-IDF", "bigram": "Bigramas (PMI)", "word2vec": "Word2Vec"}
            for method, words_scores in assoc.items():
                if not words_scores:
                    st.warning(f"⚠️ Método **{method}** no retornó resultados.")
                    continue

                st.markdown(f"#### 🔹 {method_labels.get(method, method)}")
                ws = [w for w, _ in words_scores]
                sc = [s for _, s in words_scores]

                fig, ax = plt.subplots(figsize=(8, max(4, len(ws) * 0.38)))
                fig.patch.set_facecolor("#1a1d2e")
                ax.set_facecolor("#12152b")
                colors = plt.cm.cool(np.linspace(0.3, 0.9, len(ws)))
                ax.barh(ws[::-1], sc[::-1], color=colors[::-1], edgecolor="none")
                ax.set_xlabel("Puntuación", color="#7e829a")
                ax.set_title(f"Palabras asociadas — {method_labels.get(method, method)}",
                             color="#c5c9f5", fontweight="bold")
                ax.tick_params(colors="#c5c9f5", labelsize=9)
                ax.spines[["top","right","bottom"]].set_visible(False)
                ax.spines["left"].set_color("#2d3060")
                plt.tight_layout()
                fig_to_streamlit(fig)

            # Evaluación de precisión
            st.divider()
            st.markdown("#### 📐 Evaluación de Precisión")
            st.caption("Mide qué tan relevantes son las palabras encontradas respecto a la categoría original.")

            if st.button("📊 Evaluar precisión (método Jaccard)", type="secondary"):
                with st.spinner("Evaluando precisión…"):
                    try:
                        from src.analysis.word_frequency import WordFrequencyAnalyzer
                        analyzer = WordFrequencyAnalyzer()
                        prec_data = []
                        for method, words_scores in assoc.items():
                            if not words_scores:
                                continue
                            words_only = [w for w, _ in words_scores]
                            score = analyzer.evaluate_precision(words_only, custom_words,
                                                                evaluation_method="jaccard")
                            prec_data.append({"Método": method_labels.get(method, method),
                                              "Precisión": round(float(score), 4)})

                        if prec_data:
                            prec_df = pd.DataFrame(prec_data).sort_values("Precisión", ascending=False)
                            best = prec_df.iloc[0]
                            st.success(f"🏆 Mejor método: **{best['Método']}** con precisión **{best['Precisión']}**")
                            st.dataframe(prec_df, use_container_width=True)
                    except Exception as e:
                        st.error(f"❌ Error:\n```\n{traceback.format_exc()}\n```")


# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA: REQUERIMIENTO 4 — CLUSTERING JERÁRQUICO
# ══════════════════════════════════════════════════════════════════════════════
def render_req4():
    page_header(
        "4", "🌿 Clustering Jerárquico de Abstracts",
        "Agrupa abstracts científicos usando Single, Complete y Average Linkage. Genera dendrogramas.",
    )

    df = load_csv()
    if df is None:
        show_csv_required()
        return

    df_valid = df[df["abstract"].astype(str).str.strip() != ""].reset_index(drop=True)

    try:
        from src.clustering.preprocessing import preprocess_abstracts
        from src.clustering.similarity import calculate_similarity_matrix
        from src.clustering.algorithms import CLUSTERING_ALGORITHMS
        from src.clustering.visualization import plot_dendrogram
        from src.clustering.evaluation import evaluate_clustering
    except ImportError as e:
        st.error(f"❌ No se pueden cargar los módulos de clustering:\n```\n{e}\n```\n\n"
                 "Asegúrate de instalar: `pip install scipy scikit-learn`")
        return

    # ── Selección de artículos ───────────────────────────────────────────────
    st.markdown("### 1️⃣ Seleccionar artículos")

    col_a, col_b = st.columns(2)
    with col_a:
        max_arts = st.slider("Número máximo de artículos a incluir", 10, min(200, len(df_valid)),
                             min(50, len(df_valid)), step=5,
                             help="Más artículos = más tiempo de procesamiento")
    with col_b:
        sample_mode = st.selectbox("Modo de selección", ["Primeros N artículos", "Muestra aleatoria"])

    if sample_mode == "Primeros N artículos":
        selected_df = df_valid.head(max_arts).copy()
    else:
        selected_df = df_valid.sample(min(max_arts, len(df_valid)), random_state=42).copy()

    st.caption(f"📄 Se usarán **{len(selected_df)}** artículos para el análisis")

    # ── Configuración ────────────────────────────────────────────────────────
    st.markdown("### 2️⃣ Configuración del análisis")

    col_cfg1, col_cfg2 = st.columns(2)
    with col_cfg1:
        algo_display = {
            "single_linkage":   "Single Linkage (vecino más cercano)",
            "complete_linkage": "Complete Linkage (vecino más lejano)",
            "average_linkage":  "Average Linkage (UPGMA)",
        }
        selected_algos_cl = st.multiselect(
            "Algoritmos de clustering",
            options=list(algo_display.keys()),
            default=list(algo_display.keys()),
            format_func=lambda k: algo_display[k],
        )
    with col_cfg2:
        metric_opts = {"cosine": "Coseno (recomendado para textos)", "euclidean": "Euclidiana",
                       "manhattan": "Manhattan", "jaccard": "Jaccard"}
        selected_metric = st.selectbox("Métrica de similitud", list(metric_opts.keys()),
                                       format_func=lambda k: metric_opts[k])

    st.divider()
    run_cluster = st.button("▶️ Ejecutar clustering", type="primary",
                            disabled=len(selected_algos_cl) == 0)

    if run_cluster:
        with st.spinner("Preprocesando abstracts y calculando similitudes…"):
            try:
                abstracts_list = selected_df["abstract"].tolist()
                preprocessed, vectorized = preprocess_abstracts(abstracts_list)
                sim_matrix = calculate_similarity_matrix(vectorized, metric=selected_metric)
                st.session_state["cluster_data"] = {
                    "matrix": sim_matrix,
                    "df": selected_df,
                    "algos": selected_algos_cl,
                    "metric": selected_metric,
                }
                st.success(f"✅ Matriz de similitud calculada: {sim_matrix.shape}")
            except Exception as e:
                st.error(f"❌ Error en preprocesamiento:\n```\n{traceback.format_exc()}\n```")

    if "cluster_data" in st.session_state:
        data = st.session_state["cluster_data"]
        sim_matrix  = data["matrix"]
        sel_df      = data["df"]
        algos_to_run = data["algos"]
        metric      = data["metric"]

        # Etiquetas
        labels = []
        for _, row in sel_df.iterrows():
            t = str(row.get("title", "Doc"))
            labels.append(t[:30] + "…" if len(t) > 30 else t)

        st.markdown("### 📊 Dendrogramas y Evaluación")

        eval_rows = []

        for algo_key in algos_to_run:
            st.markdown(f"#### 🔹 {algo_display.get(algo_key, algo_key)}")

            with st.spinner(f"Ejecutando {algo_key}…"):
                try:
                    fn = CLUSTERING_ALGORITHMS[algo_key]["function"]
                    result = fn(sim_matrix)

                    if isinstance(result, tuple) and len(result) == 2:
                        Z, sub_idx = result
                        sub_labels = [labels[i] for i in sub_idx]
                        sub_matrix = sim_matrix[np.ix_(sub_idx, sub_idx)]
                        eval_metrics = evaluate_clustering(sub_matrix, Z)
                        labels_used = sub_labels
                        st.warning("⚠️ Dataset grande: se usó un subconjunto de 1000 muestras.")
                    else:
                        Z = result
                        eval_metrics = evaluate_clustering(sim_matrix, Z)
                        labels_used = labels

                    # Guardar dendrograma
                    CLUSTERING_DIR.mkdir(parents=True, exist_ok=True)
                    (CLUSTERING_DIR / "dendrograms").mkdir(exist_ok=True)
                    dend_path = str(CLUSTERING_DIR / "dendrograms" / f"{algo_key}_{metric}.png")
                    plot_dendrogram(
                        Z, labels_used,
                        title=f"Dendrograma: {algo_display.get(algo_key, algo_key)} ({metric})",
                        filename=dend_path,
                    )

                    # Mostrar imagen
                    if os.path.exists(dend_path):
                        st.image(dend_path, use_container_width=True)

                        with open(dend_path, "rb") as f:
                            st.download_button(
                                f"⬇️ Descargar dendrograma ({algo_key})",
                                data=f.read(),
                                file_name=f"dendrograma_{algo_key}.png",
                                mime="image/png",
                            )

                    # Métricas
                    ccc = eval_metrics.get("cophenetic_correlation", 0)
                    color = "#4ade80" if ccc >= 0.8 else "#fbbf24" if ccc >= 0.6 else "#f87171"
                    st.markdown(
                        f"**Correlación cofenética (CCC):** "
                        f"<span style='color:{color};font-weight:700;font-size:1.1rem;'>{ccc:.4f}</span>",
                        unsafe_allow_html=True,
                    )
                    eval_rows.append({
                        "Algoritmo": algo_display.get(algo_key, algo_key),
                        "CCC": round(float(ccc), 4),
                        **{k: round(float(v), 4) if isinstance(v, (int, float)) else v
                           for k, v in eval_metrics.items() if k != "cophenetic_correlation"},
                    })

                except Exception as e:
                    st.error(f"❌ Error en {algo_key}:\n```\n{traceback.format_exc()}\n```")

        # Tabla comparativa
        if len(eval_rows) > 1:
            st.divider()
            st.markdown("### 🏆 Comparativa de Algoritmos")
            eval_df = pd.DataFrame(eval_rows).sort_values("CCC", ascending=False)
            st.dataframe(eval_df, use_container_width=True)
            best = eval_df.iloc[0]
            st.success(
                f"🏆 **Mejor algoritmo:** {best['Algoritmo']} "
                f"con correlación cofenética de **{best['CCC']}**"
            )


# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA: REQUERIMIENTO 5 — VISUALIZACIÓN
# ══════════════════════════════════════════════════════════════════════════════
def render_req5():
    page_header(
        "5", "🗺️ Visualización de la Producción Científica",
        "Mapa de calor geográfico, nube de palabras dinámica, línea temporal. Exportar a PDF.",
    )

    df = load_csv()
    if df is None:
        show_csv_required()
        return

    st.info(f"📊 Dataset: **{len(df)}** artículos · Las visualizaciones se generan dinámicamente.")

    run_vis = st.button("🚀 Generar todas las visualizaciones", type="primary")

    if run_vis or "vis_results" in st.session_state:
        if run_vis:
            with st.spinner("Generando mapa, nube de palabras, línea temporal y PDF…"):
                try:
                    from src.analysis.production_visualizer import run_visual_production_analysis
                    VISUAL_DIR.mkdir(parents=True, exist_ok=True)
                    results = run_visual_production_analysis(
                        str(UNIQUE_CSV), str(VISUAL_DIR)
                    )
                    st.session_state["vis_results"] = results
                except Exception as e:
                    st.error(f"❌ Error al generar visualizaciones:\n```\n{traceback.format_exc()}\n```")
                    return

        results = st.session_state.get("vis_results", {})
        if not results:
            return

        st.success("✅ Visualizaciones generadas exitosamente")

        # ── Mapa de Calor ────────────────────────────────────────────────────
        st.markdown("### 🌍 Mapa de Calor — Distribución Geográfica")
        st.caption("Distribución de artículos según el país del primer autor.")

        heatmap_path = results.get("heatmap")
        if heatmap_path and os.path.exists(heatmap_path):
            st.image(heatmap_path, use_container_width=True)
            with open(heatmap_path, "rb") as f:
                st.download_button("⬇️ Descargar mapa (PNG)", f.read(),
                                   "mapa_calor.png", "image/png")
        else:
            st.warning("⚠️ Mapa no generado (puede que los artículos no tengan campo `address`).")

        st.divider()

        # ── Nube de Palabras ─────────────────────────────────────────────────
        st.markdown("### ☁️ Nube de Palabras — Términos más frecuentes")
        st.caption("Generada dinámicamente a partir de todos los abstracts y keywords del dataset actual.")

        cloud_path = results.get("word_cloud")
        if cloud_path and os.path.exists(cloud_path):
            st.image(cloud_path, use_container_width=True)
            with open(cloud_path, "rb") as f:
                st.download_button("⬇️ Descargar nube (PNG)", f.read(),
                                   "nube_palabras.png", "image/png")
        else:
            st.warning("⚠️ Nube de palabras no generada.")

        st.divider()

        # ── Línea Temporal ────────────────────────────────────────────────────
        st.markdown("### 📈 Línea Temporal — Publicaciones por Año y Revista")
        st.caption("Evolución cronológica del total de publicaciones y de las 5 revistas/fuentes más productivas.")

        timeline_path = results.get("timeline")
        if timeline_path and os.path.exists(timeline_path):
            st.image(timeline_path, use_container_width=True)
            with open(timeline_path, "rb") as f:
                st.download_button("⬇️ Descargar línea temporal (PNG)", f.read(),
                                   "linea_temporal.png", "image/png")
        else:
            st.warning("⚠️ Línea temporal no generada (puede que falte columna `year`).")

        st.divider()

        # ── Exportar PDF ──────────────────────────────────────────────────────
        st.markdown("### 📄 Exportar Reporte a PDF")
        pdf_path = results.get("pdf")
        if pdf_path and os.path.exists(pdf_path):
            with open(pdf_path, "rb") as f:
                pdf_bytes = f.read()
            st.success(f"📋 PDF generado: `{os.path.basename(pdf_path)}`")
            st.download_button(
                "⬇️ Descargar Reporte PDF Completo",
                data=pdf_bytes,
                file_name="reporte_produccion_cientifica.pdf",
                mime="application/pdf",
            )
        else:
            st.warning("⚠️ No se pudo generar el PDF (requiere al menos una visualización válida).")

        # ── Estadísticas rápidas ──────────────────────────────────────────────
        st.divider()
        st.markdown("### 📊 Estadísticas del Dataset")

        c1, c2, c3 = st.columns(3)

        if "year" in df.columns:
            years = pd.to_numeric(df["year"], errors="coerce").dropna().astype(int)
            year_counts = years.value_counts().sort_index()
            with c1:
                fig_yr, ax_yr = plt.subplots(figsize=(5, 3))
                fig_yr.patch.set_facecolor("#1a1d2e")
                ax_yr.set_facecolor("#12152b")
                ax_yr.fill_between(year_counts.index, year_counts.values,
                                   alpha=0.7, color="#6C63FF")
                ax_yr.plot(year_counts.index, year_counts.values, color="#a89cf5", lw=2)
                ax_yr.set_title("Publicaciones por año", color="#c5c9f5", fontsize=9)
                ax_yr.tick_params(colors="#c5c9f5", labelsize=7)
                ax_yr.spines[["top","right"]].set_visible(False)
                ax_yr.spines[["left","bottom"]].set_color("#2d3060")
                plt.tight_layout()
                fig_to_streamlit(fig_yr)

        journal_col = "journal" if "journal" in df.columns else None
        if journal_col:
            top_journals = df[journal_col].astype(str).replace("", "N/A").value_counts().head(8)
            with c2:
                fig_j, ax_j = plt.subplots(figsize=(5, 3))
                fig_j.patch.set_facecolor("#1a1d2e")
                ax_j.set_facecolor("#12152b")
                colors_j = plt.cm.magma(np.linspace(0.3, 0.85, len(top_journals)))
                ax_j.barh(
                    [str(x)[:20] + "…" if len(str(x)) > 20 else str(x) for x in top_journals.index[::-1]],
                    top_journals.values[::-1], color=colors_j, edgecolor="none"
                )
                ax_j.set_title("Top revistas/fuentes", color="#c5c9f5", fontsize=9)
                ax_j.tick_params(colors="#c5c9f5", labelsize=7)
                ax_j.spines[["top","right","bottom"]].set_visible(False)
                ax_j.spines["left"].set_color("#2d3060")
                plt.tight_layout()
                fig_to_streamlit(fig_j)

        with c3:
            entrytype = df.get("entrytype", pd.Series(dtype=str))
            type_counts = entrytype.astype(str).replace("", "unknown").value_counts()
            if not type_counts.empty:
                fig_t, ax_t = plt.subplots(figsize=(4, 3))
                fig_t.patch.set_facecolor("#1a1d2e")
                colors_t = plt.cm.cool(np.linspace(0.2, 0.9, len(type_counts)))
                wedges, texts, autotexts = ax_t.pie(
                    type_counts.values, labels=type_counts.index,
                    autopct="%1.0f%%", colors=colors_t,
                    textprops={"color": "#c5c9f5", "fontsize": 8},
                )
                for at in autotexts:
                    at.set_fontsize(7)
                ax_t.set_title("Tipo de publicación", color="#c5c9f5", fontsize=9)
                fig_t.patch.set_facecolor("#1a1d2e")
                plt.tight_layout()
                fig_to_streamlit(fig_t)


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR & NAVEGACIÓN
# ══════════════════════════════════════════════════════════════════════════════
def render_sidebar():
    with st.sidebar:
        st.markdown(
            """
            <div style="text-align:center; padding: 1rem 0 0.5rem 0;">
                <div style="font-size:2.2rem;">🔬</div>
                <div style="font-weight:700; font-size:1.1rem; color:#c5c9f5;">BiblioAnalytics</div>
                <div style="font-size:0.72rem; color:#4d5070; margin-top:2px;">
                    Análisis de Algoritmos · 2025-2
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()

        nav_items = [
            ("🏠 Inicio",                       "home"),
            ("📥 Req. 1 — Datos",              "req1"),
            ("🔍 Req. 2 — Similitud Textual",  "req2"),
            ("📊 Req. 3 — Frecuencia Palabras","req3"),
            ("🌿 Req. 4 — Clustering",         "req4"),
            ("🗺️ Req. 5 — Visualización",      "req5"),
        ]

        if "page" not in st.session_state:
            st.session_state["page"] = "home"

        for label, key in nav_items:
            is_active = st.session_state["page"] == key
            style = "background:#2d3060;color:#fff;border-color:#6C63FF;" if is_active else ""
            if st.button(label, key=f"nav_{key}", use_container_width=True):
                # Limpiar resultados previos al cambiar de página
                for k in ["sim_results", "freq_results", "assoc_results",
                          "cluster_data", "vis_results"]:
                    if k in st.session_state and st.session_state.get("page") != key:
                        pass  # Mantener resultados para no tener que recalcular
                st.session_state["page"] = key
                st.rerun()

        st.divider()

        # Estado del dataset
        df = load_csv()
        if df is not None:
            st.markdown(
                f'<div style="font-size:0.8rem; color:#4ade80; text-align:center;">'
                f'✅ Dataset: {len(df)} artículos</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div style="font-size:0.8rem; color:#fbbf24; text-align:center;">'
                '⚠️ Sin dataset cargado</div>',
                unsafe_allow_html=True,
            )

        st.markdown(
            '<div style="font-size:0.72rem; color:#3d3f6a; text-align:center; padding-top:1rem;">'
            'Universidad del Quindío<br>Query: "generative artificial intelligence"'
            '</div>',
            unsafe_allow_html=True,
        )


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    render_sidebar()

    page = st.session_state.get("page", "home")

    if   page == "home": render_home()
    elif page == "req1": render_req1()
    elif page == "req2": render_req2()
    elif page == "req3": render_req3()
    elif page == "req4": render_req4()
    elif page == "req5": render_req5()


if __name__ == "__main__":
    main()
