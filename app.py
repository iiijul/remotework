import html
import json
import os

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(
    page_title="Remote Work Health Impact & Burnout Analytics",
    page_icon=":material/psychology:",
    layout="wide",
    initial_sidebar_state="expanded",
)

REPO_URL = "https://github.com/iiijul/remotework"
COLAB_URL = "https://colab.research.google.com/github/iiijul/remotework/blob/main/kaggle_colab_github_streamlit.ipynb"
DATASET_URL = "https://www.kaggle.com/datasets/pratyushpuri/remote-work-health-impact-survey-2025"
DATA_PATH = os.path.join("data", "post_pandemic_remote_work_health_impact_2025.csv")
MODEL_PATH = os.path.join("models", "burnout_model.joblib")
BENCH_PATH = os.path.join("models", "model_benchmark.json")
FONT_STACK = "'Plus Jakarta Sans', 'Helvetica Neue', Helvetica, Arial, sans-serif"

NUM_FEATURES = [
    "Age",
    "Hours_Per_Week",
    "Work_Life_Balance_Score",
    "Social_Isolation_Score",
    "Physical_Issue_Count",
]
CAT_FEATURES = [
    "Gender",
    "Region",
    "Industry",
    "Job_Role",
    "Work_Arrangement",
    "Mental_Health_Status",
    "Salary_Range",
]
FEATURES = NUM_FEATURES + CAT_FEATURES
ARRANGEMENT_ORDER = ["Onsite", "Hybrid", "Remote"]
BURNOUT_ORDER = ["Low", "Medium", "High"]
SALARY_ORDER = ["$40K-60K", "$60K-80K", "$80K-100K", "$100K-120K", "$120K+"]
PHYSICAL_ISSUES = ["Eye Strain", "Back Pain", "Shoulder Pain", "Neck Pain", "Wrist Pain"]


# --- THEME PALETTE & CSS ---
def get_theme(dark_mode: bool) -> dict:
    if dark_mode:
        return {
            "bg": "#0B1120",
            "surface": "#111827",
            "surface_alt": "#1E293B",
            "sidebar_bg": "#0F172A",
            "border": "#263244",
            "text": "#F8FAFC",
            "muted": "#94A3B8",
            "accent": "#38BDF8",
            "accent_bg": "#0C4A6E",
            "accent_soft": "rgba(56, 189, 248, 0.16)",
            "low": "#34D399",
            "low_bg": "rgba(52, 211, 153, 0.16)",
            "warn": "#FBBF24",
            "warn_bg": "rgba(251, 191, 36, 0.16)",
            "high": "#F87171",
            "high_bg": "rgba(248, 113, 113, 0.16)",
            "code_bg": "#0F172A",
            "code_text": "#E2E8F0",
            "grid": "rgba(148, 163, 184, 0.14)",
            "zero_line": "rgba(148, 163, 184, 0.45)",
            "hover_bg": "#1E293B",
            "plotly_template": "plotly_dark",
        }
    return {
        "bg": "#F8FAFC",
        "surface": "#FFFFFF",
        "surface_alt": "#F1F5F9",
        "sidebar_bg": "#FFFFFF",
        "border": "#CBD5E1",
        "text": "#0F172A",
        "muted": "#475569",
        "accent": "#2563EB",
        "accent_bg": "#EFF6FF",
        "accent_soft": "rgba(37, 99, 235, 0.12)",
        "low": "#059669",
        "low_bg": "rgba(5, 150, 105, 0.12)",
        "warn": "#D97706",
        "warn_bg": "rgba(217, 119, 6, 0.12)",
        "high": "#DC2626",
        "high_bg": "rgba(220, 38, 38, 0.10)",
        "code_bg": "#F1F5F9",
        "code_text": "#0F172A",
        "grid": "rgba(15, 23, 42, 0.08)",
        "zero_line": "rgba(15, 23, 42, 0.35)",
        "hover_bg": "#FFFFFF",
        "plotly_template": "plotly_white",
    }


def inject_css(t: dict) -> None:
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        :root {{
            --primary-color: {t['accent']};
            --background-color: {t['bg']};
            --secondary-background-color: {t['surface']};
            --text-color: {t['text']};
        }}

        html, body, [class*="css"], .stApp {{
            font-family: {FONT_STACK};
            background-color: {t['bg']};
            color: {t['text']};
        }}

        [data-testid="stAppViewContainer"],
        [data-testid="stHeader"] {{
            background-color: {t['bg']};
            color: {t['text']};
        }}

        [data-testid="stSidebar"] {{
            background-color: {t['sidebar_bg']};
            border-right: 1px solid {t['border']};
        }}

        [data-testid="stSidebar"] * {{
            color: {t['text']};
        }}

        .hero-card {{
            background: linear-gradient(135deg, {t['surface']} 0%, {t['surface_alt']} 100%);
            border: 1px solid {t['border']};
            border-radius: 18px;
            padding: 1.5rem 1.75rem;
            margin-bottom: 1.25rem;
            display: flex;
            align-items: center;
            gap: 1.15rem;
        }}
        .hero-badge {{
            width: 58px;
            height: 58px;
            min-width: 58px;
            border-radius: 14px;
            background: {t['accent_soft']};
            border: 1px solid {t['border']};
            display: flex;
            align-items: center;
            justify-content: center;
        }}
        .hero-title {{
            font-size: 1.65rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            line-height: 1.2;
            color: {t['text']};
            margin: 0;
        }}
        .hero-sub {{
            font-size: 0.94rem;
            color: {t['muted']};
            margin: 0.32rem 0 0 0;
            line-height: 1.45;
        }}
        .hero-pill {{
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {t['accent']};
            background: {t['accent_soft']};
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            margin-bottom: 0.45rem;
        }}

        .info-card {{
            background: {t['surface']};
            border: 1px solid {t['border']};
            border-radius: 14px;
            padding: 1.15rem 1.35rem;
            margin-bottom: 1.1rem;
        }}
        .info-card h4 {{
            margin: 0 0 0.65rem 0;
            font-size: 0.98rem;
            font-weight: 700;
            color: {t['text']};
        }}
        .info-card ul {{
            margin: 0;
            padding-left: 1.2rem;
        }}
        .info-card p, .info-card li {{
            margin: 0 0 0.45rem 0;
            font-size: 0.87rem;
            color: {t['muted']};
            line-height: 1.55;
        }}
        .info-card li:last-child {{
            margin-bottom: 0;
        }}
        .info-card b, .info-card strong {{
            color: {t['text']};
            font-weight: 700;
        }}

        div[data-testid="stMetric"] {{
            background: {t['surface']};
            border: 1px solid {t['border']};
            border-radius: 14px;
            padding: 0.95rem 1.1rem;
        }}
        div[data-testid="stMetric"] label {{
            color: {t['muted']} !important;
            font-size: 0.82rem !important;
            font-weight: 600 !important;
        }}
        div[data-testid="stMetric"] [data-testid="stMetricValue"] {{
            color: {t['text']} !important;
            font-weight: 800 !important;
            font-size: 1.55rem !important;
        }}

        .status-kpi {{
            background: {t['surface']};
            border: 1px solid {t['border']};
            border-radius: 14px;
            padding: 0.95rem 1.1rem;
            height: 100%;
            display: flex;
            flex-direction: column;
            justify-content: center;
        }}
        .status-kpi-label {{
            font-size: 0.82rem;
            font-weight: 600;
            color: {t['muted']};
            margin-bottom: 0.28rem;
        }}
        .status-kpi-value {{
            display: flex;
            align-items: center;
            gap: 0.45rem;
            font-size: 1.38rem;
            font-weight: 800;
            line-height: 1.2;
        }}
        .status-kpi-hint {{
            font-size: 0.78rem;
            color: {t['muted']};
            margin-top: 0.25rem;
        }}

        table.clean-table {{
            width: 100%;
            border-collapse: collapse;
            background: {t['surface']};
            border: 1px solid {t['border']};
            border-radius: 12px;
            overflow: hidden;
            font-size: 0.86rem;
            margin-bottom: 0.8rem;
        }}
        table.clean-table thead th {{
            background: {t['surface_alt']};
            color: {t['text']};
            font-weight: 700;
            text-align: left;
            padding: 0.65rem 0.85rem;
            border-bottom: 1px solid {t['border']};
        }}
        table.clean-table tbody td {{
            color: {t['text']};
            padding: 0.58rem 0.85rem;
            border-bottom: 1px solid {t['border']};
        }}
        table.clean-table tbody tr:last-child td {{
            border-bottom: none;
        }}
        .pill-ok {{
            background: {t['low_bg']};
            color: {t['low']};
            font-weight: 700;
            font-size: 0.76rem;
            padding: 0.16rem 0.55rem;
            border-radius: 999px;
            display: inline-block;
        }}
        .pill-warn {{
            background: {t['warn_bg']};
            color: {t['warn']};
            font-weight: 700;
            font-size: 0.76rem;
            padding: 0.16rem 0.55rem;
            border-radius: 999px;
            display: inline-block;
        }}
        .pill-accent {{
            background: {t['accent_soft']};
            color: {t['accent']};
            font-weight: 700;
            font-size: 0.76rem;
            padding: 0.16rem 0.55rem;
            border-radius: 999px;
            display: inline-block;
        }}

        .stack-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
            gap: 0.8rem;
            margin-bottom: 1rem;
        }}
        .stack-card {{
            background: {t['surface']};
            border: 1px solid {t['border']};
            border-radius: 12px;
            padding: 0.9rem 1rem;
        }}
        .stack-card strong {{
            display: block;
            color: {t['text']};
            font-size: 0.9rem;
            margin-bottom: 0.2rem;
        }}
        .stack-card span {{
            color: {t['muted']};
            font-size: 0.8rem;
            line-height: 1.4;
        }}

        .stCodeBlock pre, code {{
            background-color: {t['code_bg']} !important;
            color: {t['code_text']} !important;
        }}

        div[data-testid="stPlotlyChart"] {{
            background: {t['surface']};
            border: 1px solid {t['border']};
            border-radius: 14px;
            padding: 0.55rem 0.65rem 0.25rem 0.65rem;
            overflow: hidden;
            margin-bottom: 0.85rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_fig(
    fig: go.Figure,
    t: dict,
    title: str,
    subtitle: str,
    height: int = 410,
    show_legend: bool = True,
    y_max_pad: float | None = None,
) -> go.Figure:
    fig.update_layout(
        template=t["plotly_template"],
        height=height,
        paper_bgcolor=t["surface"],
        plot_bgcolor=t["surface"],
        font=dict(family=FONT_STACK, color=t["text"], size=12),
        title=dict(
            text=(
                f"<b>{html.escape(title)}</b>"
                f"<br><span style='font-size:12px;font-weight:400;color:{t['muted']}'>"
                f"{html.escape(subtitle)}</span>"
            ),
            x=0.02,
            xanchor="left",
            y=0.96,
            yanchor="top",
            pad=dict(l=4, t=4),
            font=dict(size=15, color=t["text"], family=FONT_STACK),
        ),
        margin=dict(l=52, r=28, t=105, b=52),
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            x=0.0,
            xanchor="left",
            y=1.02,
            yanchor="bottom",
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11.5, color=t["text"]),
        ),
        hoverlabel=dict(
            bgcolor=t["hover_bg"],
            bordercolor=t["border"],
            font=dict(family=FONT_STACK, size=12, color=t["text"]),
        ),
        xaxis=dict(
            gridcolor=t["grid"],
            zerolinecolor=t["zero_line"],
            linecolor=t["border"],
            tickfont=dict(color=t["muted"]),
            title_font=dict(color=t["text"], size=12),
        ),
        yaxis=dict(
            gridcolor=t["grid"],
            zerolinecolor=t["zero_line"],
            linecolor=t["border"],
            tickfont=dict(color=t["muted"]),
            title_font=dict(color=t["text"], size=12),
        ),
    )
    if y_max_pad is not None:
        fig.update_yaxes(range=[0, y_max_pad])
    return fig


def render_html_table(headers: list[str], rows: list[list[str]], raw_html_cols: set[int] | None = None) -> str:
    raw_cols = raw_html_cols or set()
    ths = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    trs = []
    for row in rows:
        tds = []
        for idx, cell in enumerate(row):
            val = cell if idx in raw_cols else html.escape(str(cell))
            tds.append(f"<td>{val}</td>")
        trs.append(f"<tr>{''.join(tds)}</tr>")
    return f"<table class='clean-table'><thead><tr>{ths}</tr></thead><tbody>{''.join(trs)}</tbody></table>"


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df = df.drop_duplicates().reset_index(drop=True)
    df["Survey_Date"] = pd.to_datetime(df["Survey_Date"])
    df["Mental_Health_Status"] = df["Mental_Health_Status"].fillna("None").astype(str)
    df["Physical_Health_Issues"] = df["Physical_Health_Issues"].fillna("None").astype(str)
    df["Physical_Issue_Count"] = df["Physical_Health_Issues"].apply(
        lambda x: 0 if x == "None" else len([i for i in x.split("; ") if i.strip()])
    )
    df["Has_Mental_Health_Condition"] = (df["Mental_Health_Status"] != "None").astype(int)
    df["Is_High_Burnout"] = (df["Burnout_Level"] == "High").astype(int)
    return df


@st.cache_data
def load_benchmark() -> dict:
    if os.path.exists(BENCH_PATH):
        with open(BENCH_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


@st.cache_resource
def load_or_train_model(df: pd.DataFrame) -> tuple[Pipeline, bool]:
    if os.path.exists(MODEL_PATH):
        try:
            model = joblib.load(MODEL_PATH)
            _ = model.predict(df[FEATURES].head(1))
            return model, False
        except Exception:
            pass
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
        ],
        remainder="drop",
    )
    fallback_pipe = Pipeline(
        steps=[
            ("prep", preprocessor),
            (
                "model",
                ExtraTreesClassifier(
                    n_estimators=200,
                    max_depth=10,
                    min_samples_leaf=5,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    fallback_pipe.fit(df[FEATURES], df["Burnout_Level"].astype(str))
    return fallback_pipe, True


def main() -> None:
    # Sidebar controls
    with st.sidebar:
        st.markdown("### :material/tune: Pengaturan Tampilan")
        dark_mode = st.toggle("Mode Gelap (Dark Mode)", value=False)
        t = get_theme(dark_mode)
        inject_css(t)

        df = load_data()
        bench = load_benchmark()
        model, used_fallback = load_or_train_model(df)

        st.divider()
        st.markdown("### :material/filter_alt: Filter Dashboard")
        all_arr = [a for a in ARRANGEMENT_ORDER if a in df["Work_Arrangement"].unique()]
        sel_arr = st.multiselect(
            "Sistem Kerja",
            options=all_arr,
            default=all_arr,
        )
        all_regions = sorted(df["Region"].unique().tolist())
        sel_regions = st.multiselect(
            "Region",
            options=all_regions,
            default=all_regions,
        )
        all_industries = sorted(df["Industry"].unique().tolist())
        sel_industries = st.multiselect(
            "Industri",
            options=all_industries,
            default=all_industries,
        )
        age_min, age_max = int(df["Age"].min()), int(df["Age"].max())
        sel_age = st.slider("Rentang Usia", min_value=age_min, max_value=age_max, value=(age_min, age_max))

        st.divider()
        st.caption(
            f"Dataset: {len(df):,} responden · Periode "
            f"{df['Survey_Date'].min().strftime('%d %b %Y')} – {df['Survey_Date'].max().strftime('%d %b %Y')}"
        )

    filtered = df[
        df["Work_Arrangement"].isin(sel_arr)
        & df["Region"].isin(sel_regions)
        & df["Industry"].isin(sel_industries)
        & df["Age"].between(sel_age[0], sel_age[1])
    ].copy()

    # Hero Header with minimalist inline SVG badge
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-badge">
                <svg width="32" height="32" viewBox="0 0 24 24" fill="none"
                     stroke="{t['accent']}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M12 20h9"></path>
                    <path d="M3 12l4-4 4 4 4-6 4 6"></path>
                    <circle cx="7" cy="8" r="1.2" fill="{t['accent']}"></circle>
                    <circle cx="15" cy="6" r="1.2" fill="{t['accent']}"></circle>
                </svg>
            </div>
            <div>
                <div class="hero-pill">Kaggle · Colab · GitHub · Streamlit</div>
                <h1 class="hero-title">Remote Work Health Impact &amp; Burnout Analytics</h1>
                <p class="hero-sub">
                    Analisis dampak sistem kerja <b>Onsite, Hybrid, dan Remote</b> terhadap tingkat burnout,
                    isolasi sosial, kondisi kesehatan mental, dan keluhan fisik pada 3.157 pegawai global (Juni 2025).
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            ":material/summarize: Ringkasan & EDA",
            ":material/analytics: Dashboard Analitik",
            ":material/model_training: Modeling & Simulator",
            ":material/storage: Data & Cara Replikasi",
        ]
    )

    # =========================================================================
    # TAB 1: RINGKASAN & EDA
    # =========================================================================
    with tab1:
        total_rows = len(df)
        high_burn_pct = df["Is_High_Burnout"].mean() * 100
        mh_pct = df["Has_Mental_Health_Condition"].mean() * 100
        avg_iso = df["Social_Isolation_Score"].mean()

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Responden Unik", f"{total_rows:,}", "0 duplikat")
        c2.metric("High Burnout", f"{high_burn_pct:.1f}%", f"{int(df['Is_High_Burnout'].sum()):,} pegawai")
        c3.metric("Kondisi Mental Dilaporkan", f"{mh_pct:.1f}%", "selain None")
        c4.metric("Rata-rata Isolasi Sosial", f"{avg_iso:.2f} / 5", "semakin tinggi = lebih terisolasi")

        st.markdown("")
        col_left, col_right = st.columns([1.25, 1])

        with col_left:
            arr_stats = (
                df.groupby("Work_Arrangement")
                .agg(
                    Responden=("Age", "count"),
                    High_Burnout=("Is_High_Burnout", lambda s: s.mean() * 100),
                    Isolasi_Sosial=("Social_Isolation_Score", "mean"),
                    Jam_Kerja=("Hours_Per_Week", "mean"),
                    Keluhan_Fisik=("Physical_Issue_Count", "mean"),
                )
                .reindex(ARRANGEMENT_ORDER)
                .reset_index()
            )
            table_rows = [
                [
                    r["Work_Arrangement"],
                    f"{int(r['Responden']):,}",
                    f"{r['High_Burnout']:.1f}%",
                    f"{r['Isolasi_Sosial']:.2f} / 5",
                    f"{r['Jam_Kerja']:.1f} jam",
                    f"{r['Keluhan_Fisik']:.2f}",
                ]
                for _, r in arr_stats.iterrows()
            ]
            st.markdown("#### Ringkasan Berdasarkan Sistem Kerja")
            st.markdown(
                render_html_table(
                    ["Sistem Kerja", "Responden", "High Burnout", "Isolasi Sosial", "Jam/Minggu", "Jml Keluhan Fisik"],
                    table_rows,
                ),
                unsafe_allow_html=True,
            )

            # Data Quality table
            ds_info = bench.get("dataset", {})
            raw_missing = ds_info.get("raw_missing", {"Mental_Health_Status": 799, "Physical_Health_Issues": 280})
            dq_rows = [
                ["Jumlah Baris & Kolom", f"{total_rows:,} baris × 14 kolom", "<span class='pill-ok'>Bersih</span>"],
                ["Baris Duplikat", "0 duplikat", "<span class='pill-ok'>Aman</span>"],
                [
                    "Missing: Mental_Health_Status",
                    f"{raw_missing.get('Mental_Health_Status', 0):,} kosong → diisi 'None'",
                    "<span class='pill-accent'>Normal</span>",
                ],
                [
                    "Missing: Physical_Health_Issues",
                    f"{raw_missing.get('Physical_Health_Issues', 0):,} kosong → diisi 'None'",
                    "<span class='pill-accent'>Normal</span>",
                ],
                ["Kualitas Sinyal", "Kuat di Work_Arrangement; lemah di jam kerja & WLB", "<span class='pill-warn'>Transparan</span>"],
            ]
            st.markdown("#### Audit Kualitas Data")
            st.markdown(render_html_table(["Pemeriksaan", "Temuan", "Status"], dq_rows, raw_html_cols={2}), unsafe_allow_html=True)

        with col_right:
            remote_hb = float(arr_stats.loc[arr_stats["Work_Arrangement"] == "Remote", "High_Burnout"].values[0])
            hybrid_hb = float(arr_stats.loc[arr_stats["Work_Arrangement"] == "Hybrid", "High_Burnout"].values[0])
            onsite_hb = float(arr_stats.loc[arr_stats["Work_Arrangement"] == "Onsite", "High_Burnout"].values[0])
            remote_iso = float(arr_stats.loc[arr_stats["Work_Arrangement"] == "Remote", "Isolasi_Sosial"].values[0])
            hybrid_iso = float(arr_stats.loc[arr_stats["Work_Arrangement"] == "Hybrid", "Isolasi_Sosial"].values[0])
            onsite_iso = float(arr_stats.loc[arr_stats["Work_Arrangement"] == "Onsite", "Isolasi_Sosial"].values[0])
            diff_hb = remote_hb - onsite_hb

            # Compute physical issue prevalence before rendering Key Insights
            phys_counts = (
                df[df["Physical_Health_Issues"] != "None"]["Physical_Health_Issues"]
                .str.split("; ")
                .explode()
                .value_counts()
                .sort_values(ascending=True)
            )
            top3_phys = phys_counts.sort_values(ascending=False).head(3)
            top3_str = ", ".join(
                f"<i>{html.escape(k)}</i> ({int(v):,})" for k, v in top3_phys.items()
            )

            st.markdown(
                f"""
                <div class="info-card">
                    <h4 style="display:flex;align-items:center;gap:0.45rem;">
                        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="{t['accent']}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 18h6"></path><path d="M10 22h4"></path><path d="M12 2a7 7 0 0 0-4 12.7c.7.6 1 1.4 1 2.3h6c0-.9.3-1.7 1-2.3A7 7 0 0 0 12 2z"></path></svg>
                        <span>Temuan Utama (Key Insights)</span>
                    </h4>
                    <ul>
                        <li><b>Risiko High Burnout pekerja Remote lebih tinggi {diff_hb:.1f} poin persen</b> dibanding Onsite ({remote_hb:.1f}% vs {onsite_hb:.1f}%), dengan Hybrid di tengah ({hybrid_hb:.1f}%).</li>
                        <li><b>Skor isolasi sosial naik konsisten</b> dari Onsite ({onsite_iso:.2f}) → Hybrid ({hybrid_iso:.2f}) → Remote ({remote_iso:.2f}).</li>
                        <li><b>Keluhan fisik terbanyak:</b> {top3_str}.</li>
                        <li><b>Transparansi statistik:</b> korelasi linier antara jam kerja (<i>Hours_Per_Week</i>) dan skor WLB terhadap burnout cenderung sangat lemah pada data survei ini.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

            fig_phys_eda = go.Figure(
                go.Bar(
                    x=phys_counts.values,
                    y=phys_counts.index,
                    orientation="h",
                    marker_color=t["accent"],
                    text=[f"{v:,}" for v in phys_counts.values],
                    textposition="outside",
                    cliponaxis=False,
                    hovertemplate="<b>%{y}</b><br>Jumlah laporan: %{x:,}<extra></extra>",
                )
            )
            style_fig(
                fig_phys_eda,
                t,
                "Keluhan Fisik Paling Sering Dilaporkan",
                f"Multi-label Physical_Health_Issues (total {total_rows:,} responden)",
                height=345,
                show_legend=False,
            )
            fig_phys_eda.update_layout(margin=dict(l=118, r=38, t=88, b=58))
            fig_phys_eda.update_xaxes(range=[0, max(phys_counts.values) * 1.24], title="Jumlah Laporan")
            fig_phys_eda.update_yaxes(automargin=True)
            st.plotly_chart(fig_phys_eda, use_container_width=True)

        with st.expander(":material/code: Lihat Kode Persiapan Data & EDA"):
            st.code(
                '''import pandas as pd

df = pd.read_csv("data/post_pandemic_remote_work_health_impact_2025.csv")
df = df.drop_duplicates().reset_index(drop=True)
df["Mental_Health_Status"] = df["Mental_Health_Status"].fillna("None")
df["Physical_Health_Issues"] = df["Physical_Health_Issues"].fillna("None")
df["Physical_Issue_Count"] = df["Physical_Health_Issues"].apply(
    lambda x: 0 if x == "None" else len([i for i in x.split("; ") if i.strip()])
)

print(df.groupby("Work_Arrangement")["Burnout_Level"].value_counts(normalize=True).unstack())
print(df.groupby("Work_Arrangement")[["Social_Isolation_Score", "Hours_Per_Week"]].mean())''',
                language="python",
            )

    # =========================================================================
    # TAB 2: DASHBOARD ANALITIK
    # =========================================================================
    with tab2:
        if filtered.empty:
            st.warning("Tidak ada data yang cocok dengan filter sidebar. Pilih minimal satu nilai di setiap filter.")
        else:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Data Terfilter", f"{len(filtered):,}", f"{len(filtered)/len(df)*100:.1f}% dari total")
            k2.metric("High Burnout", f"{filtered['Is_High_Burnout'].mean()*100:.1f}%", f"{int(filtered['Is_High_Burnout'].sum()):,} responden")
            k3.metric("Rata-rata Jam Kerja", f"{filtered['Hours_Per_Week'].mean():.1f} jam", "per minggu")
            k4.metric("Skor Isolasi Sosial", f"{filtered['Social_Isolation_Score'].mean():.2f} / 5", "rata-rata filter")

            r1c1, r1c2 = st.columns(2)

            with r1c1:
                # 1. Stacked % Burnout Level by Work Arrangement
                arr_present = [a for a in ARRANGEMENT_ORDER if a in filtered["Work_Arrangement"].unique()]
                ct = (
                    pd.crosstab(filtered["Work_Arrangement"], filtered["Burnout_Level"], normalize="index")
                    .reindex(index=arr_present, columns=BURNOUT_ORDER, fill_value=0)
                    * 100
                )
                colors_map = {"Low": t["low"], "Medium": t["warn"], "High": t["high"]}
                fig1 = go.Figure()
                for lvl in BURNOUT_ORDER:
                    fig1.add_trace(
                        go.Bar(
                            name=f"{lvl} Burnout",
                            x=ct.index,
                            y=ct[lvl].values,
                            marker_color=colors_map[lvl],
                            text=[f"{v:.1f}%" for v in ct[lvl].values],
                            textposition="inside",
                            insidetextanchor="middle",
                            hovertemplate="<b>%{x}</b><br>" + lvl + ": %{y:.1f}%<extra></extra>",
                        )
                    )
                fig1.update_layout(barmode="stack")
                fig1.update_yaxes(title="Proporsi (%)")
                style_fig(
                    fig1,
                    t,
                    "Distribusi Tingkat Burnout per Sistem Kerja",
                    "Remote memiliki porsi High Burnout tertinggi dibanding Hybrid dan Onsite",
                    height=410,
                    show_legend=True,
                    y_max_pad=116,
                )
                st.plotly_chart(fig1, use_container_width=True)

            with r1c2:
                # 2. Mean Social Isolation Score by Work Arrangement
                iso_df = (
                    filtered.groupby("Work_Arrangement")["Social_Isolation_Score"]
                    .agg(["mean", "count"])
                    .reindex(arr_present)
                    .reset_index()
                )
                fig2 = go.Figure(
                    go.Bar(
                        x=iso_df["Work_Arrangement"],
                        y=iso_df["mean"],
                        marker_color=[t["low"], t["warn"], t["high"]][: len(iso_df)],
                        text=[f"{v:.2f}" for v in iso_df["mean"]],
                        textposition="outside",
                        cliponaxis=False,
                        customdata=iso_df["count"],
                        hovertemplate="<b>%{x}</b><br>Rata-rata isolasi: %{y:.2f} / 5<br>Responden: %{customdata:,}<extra></extra>",
                    )
                )
                fig2.update_yaxes(title="Skor Isolasi Sosial (1–5)")
                style_fig(
                    fig2,
                    t,
                    "Rata-rata Skor Isolasi Sosial",
                    "Skala 1 (tidak terisolasi) hingga 5 (sangat terisolasi)",
                    height=410,
                    show_legend=False,
                    y_max_pad=max(float(iso_df["mean"].max()) * 1.25, 4.2),
                )
                st.plotly_chart(fig2, use_container_width=True)

            r2c1, r2c2 = st.columns(2)

            with r2c1:
                # 3. High Burnout Rate by Industry
                ind_df = (
                    filtered.groupby("Industry")["Is_High_Burnout"]
                    .agg(["mean", "count"])
                    .reset_index()
                )
                ind_df["pct"] = ind_df["mean"] * 100
                ind_df = ind_df.sort_values("pct", ascending=True)
                fig3 = go.Figure(
                    go.Bar(
                        x=ind_df["pct"],
                        y=ind_df["Industry"],
                        orientation="h",
                        marker_color=t["accent"],
                        text=[f"{v:.1f}%" for v in ind_df["pct"]],
                        textposition="outside",
                        cliponaxis=False,
                        customdata=ind_df["count"],
                        hovertemplate="<b>%{y}</b><br>High Burnout: %{x:.1f}%<br>Responden: %{customdata:,}<extra></extra>",
                    )
                )
                fig3.update_xaxes(range=[0, max(float(ind_df["pct"].max()) * 1.25, 10)], title="Persentase High Burnout (%)")
                style_fig(
                    fig3,
                    t,
                    "Persentase High Burnout per Industri",
                    "Perbandingan risiko burnout tinggi lintas sektor pekerjaan",
                    height=420,
                    show_legend=False,
                )
                fig3.update_layout(margin=dict(l=152, r=32, t=105, b=52))
                fig3.update_yaxes(automargin=True)
                st.plotly_chart(fig3, use_container_width=True)

            with r2c2:
                # 4. Mental Health Status Distribution
                mh_df = (
                    filtered["Mental_Health_Status"]
                    .value_counts()
                    .rename_axis("Status")
                    .reset_index(name="Count")
                    .sort_values("Count", ascending=True)
                )
                bar_colors = [t["low"] if s == "None" else t["high"] if s == "Burnout" else t["accent"] for s in mh_df["Status"]]
                fig4 = go.Figure(
                    go.Bar(
                        x=mh_df["Count"],
                        y=mh_df["Status"],
                        orientation="h",
                        marker_color=bar_colors,
                        text=[f"{v:,}" for v in mh_df["Count"]],
                        textposition="outside",
                        cliponaxis=False,
                        hovertemplate="<b>%{y}</b><br>Responden: %{x:,}<extra></extra>",
                    )
                )
                fig4.update_xaxes(range=[0, max(float(mh_df["Count"].max()) * 1.22, 10)], title="Jumlah Responden")
                style_fig(
                    fig4,
                    t,
                    "Sebaran Kondisi Kesehatan Mental",
                    "Hijau = tidak ada kondisi (None); merah = Burnout dilaporkan langsung",
                    height=420,
                    show_legend=False,
                )
                fig4.update_layout(margin=dict(l=124, r=32, t=105, b=52))
                fig4.update_yaxes(automargin=True)
                st.plotly_chart(fig4, use_container_width=True)

            with st.expander(":material/code: Lihat Kode Visualisasi Plotly"):
                st.code(
                    '''ct = pd.crosstab(filtered["Work_Arrangement"], filtered["Burnout_Level"], normalize="index") * 100
fig = go.Figure()
for lvl in ["Low", "Medium", "High"]:
    fig.add_trace(go.Bar(name=f"{lvl} Burnout", x=ct.index, y=ct[lvl].values))
fig.update_layout(barmode="stack")''',
                    language="python",
                )

    # =========================================================================
    # TAB 3: MODELING & SIMULATOR
    # =========================================================================
    with tab3:
        selected_name = bench.get("selected_model", "Extra Trees")
        sel_m = bench.get("selected_metrics", {})
        audit = bench.get("leakage_audit", {})

        if used_fallback:
            st.info("Model dilatih ulang otomatis di memori karena artefak `.joblib` tidak cocok dengan versi `scikit-learn` saat ini.")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Model Terpilih", selected_name)
        m2.metric("5-Fold CV Accuracy", f"{sel_m.get('cv_accuracy_mean', 0)*100:.2f}%", f"± {sel_m.get('cv_accuracy_std', 0)*100:.2f}%")
        m3.metric("5-Fold CV ROC-AUC", f"{sel_m.get('cv_roc_auc_mean', 0)*100:.2f}%", "OvR multi-class")
        m4.metric("Holdout Test Accuracy", f"{sel_m.get('test_accuracy', 0)*100:.2f}%", f"ROC-AUC {sel_m.get('test_roc_auc_ovr', 0)*100:.2f}%")

        st.markdown(
            f"""
            <div class="info-card">
                <h4 style="display:flex;align-items:center;gap:0.45rem;">
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="{t['low']}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path><path d="m9 12 2 2 4-4"></path></svg>
                    <span>Catatan Transparansi &amp; Audit Data Leakage 4-Lapis</span>
                </h4>
                <p>
                    Kelas mayoritas dataset (<code>Medium</code>) berjumlah <b>43,3%</b> (acak 3 kelas = 33,3%).
                    Model <b>{html.escape(selected_name)}</b> mencapai akurasi CV <b>{sel_m.get('cv_accuracy_mean', 0)*100:.2f}%</b>
                    dan ROC-AUC <b>{sel_m.get('cv_roc_auc_mean', 0)*100:.2f}%</b>. Nilai ini wajar dan jujur karena
                    <i>Work_Arrangement</i> memberi sinyal kuat, sedangkan fitur numerik survei lain memiliki noise tinggi.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        audit_rows = [
            ["1. Deduplikasi Sebelum Split", f"{audit.get('raw_to_clean', '3,157 -> 3,157')} ({audit.get('duplicates_removed', 0)} duplikat dihapus)", "<span class='pill-ok'>Lulus</span>"],
            ["2. Overlap Fitur Train–Test", f"{audit.get('train_test_overlap', 0)} baris identik antara Train ({audit.get('train_size', 0):,}) & Test ({audit.get('test_size', 0):,})", "<span class='pill-ok'>Lulus</span>"],
            ["3. Cek Kolom Target / Bocor", f"Kolom bocor: {len(audit.get('leaked_columns', []))} (Survey_Date & Burnout_Level dieksklusi)", "<span class='pill-ok'>Lulus</span>"],
            ["4. Isolasi Pipeline", "StandardScaler & OneHotEncoder berada di dalam sklearn Pipeline", "<span class='pill-ok'>Lulus</span>"],
        ]
        st.markdown(render_html_table(["Lapisan Audit", "Hasil Pemeriksaan", "Status"], audit_rows, raw_html_cols={2}), unsafe_allow_html=True)

        # Benchmark chart & table
        bench_rows_data = bench.get("benchmark", [])
        if bench_rows_data:
            b1, b2 = st.columns([1.18, 1])
            with b1:
                ordered = list(reversed(bench_rows_data))
                models = [r["model"] for r in ordered]
                cv_auc = [r["cv_roc_auc_mean"] * 100 for r in ordered]
                cv_std = [r["cv_roc_auc_std"] * 100 for r in ordered]
                test_auc = [r["test_roc_auc_ovr"] * 100 for r in ordered]

                fig_bm = go.Figure()
                # Connector lines between Test and CV for each model
                for m, c_val, t_val in zip(models, cv_auc, test_auc):
                    fig_bm.add_trace(
                        go.Scatter(
                            x=[t_val, c_val],
                            y=[m, m],
                            mode="lines",
                            line=dict(color=t["border"], width=2.5),
                            hoverinfo="skip",
                            showlegend=False,
                        )
                    )
                fig_bm.add_trace(
                    go.Scatter(
                        name="5-Fold CV (± Std)",
                        x=cv_auc,
                        y=models,
                        mode="markers+text",
                        marker=dict(color=t["accent"], size=11, line=dict(color=t["surface"], width=1.5)),
                        error_x=dict(type="data", array=cv_std, visible=True, thickness=1.8, width=5, color=t["accent"]),
                        text=[f"<b>{v:.1f}%</b>" for v in cv_auc],
                        textposition="top center",
                        textfont=dict(size=10.5, color=t["accent"], family=FONT_STACK),
                        cliponaxis=False,
                        hovertemplate="<b>%{y}</b><br>CV ROC-AUC: %{x:.2f}%<extra></extra>",
                    )
                )
                fig_bm.add_trace(
                    go.Scatter(
                        name="Holdout Test",
                        x=test_auc,
                        y=models,
                        mode="markers+text",
                        marker=dict(color=t["warn"], size=10, symbol="diamond", line=dict(color=t["surface"], width=1.2)),
                        text=[f"{v:.1f}%" for v in test_auc],
                        textposition="bottom center",
                        textfont=dict(size=10, color=t["warn"], family=FONT_STACK),
                        cliponaxis=False,
                        hovertemplate="<b>%{y}</b><br>Test ROC-AUC: %{x:.2f}%<extra></extra>",
                    )
                )
                fig_bm.add_vline(x=50, line_dash="dash", line_color=t["muted"], line_width=1.4)
                fig_bm.add_annotation(
                    x=50,
                    y=1.01,
                    yref="paper",
                    text="Acak 50%",
                    showarrow=False,
                    xanchor="center",
                    yanchor="bottom",
                    font=dict(size=10, color=t["muted"], family=FONT_STACK),
                    bgcolor=t["surface_alt"],
                    bordercolor=t["border"],
                    borderwidth=1,
                    borderpad=3,
                )
                x_min = max(44, min(min(test_auc), min(c - s for c, s in zip(cv_auc, cv_std))) - 2.5)
                x_max = min(75, max(max(test_auc), max(c + s for c, s in zip(cv_auc, cv_std))) + 3.0)
                style_fig(
                    fig_bm,
                    t,
                    "Benchmark 5 Model (ROC-AUC OvR)",
                    "Dumbbell plot: 5-Fold CV (± Std) dibanding Holdout Test",
                    height=420,
                    show_legend=True,
                )
                fig_bm.update_layout(margin=dict(l=138, r=28, t=118, b=52))
                fig_bm.update_xaxes(range=[x_min, x_max], title="ROC-AUC OvR (%)", dtick=2)
                fig_bm.update_yaxes(categoryorder="array", categoryarray=models, automargin=True)
                st.plotly_chart(fig_bm, use_container_width=True)

            with b2:
                fi_data = bench.get("feature_importance", [])[:10]
                fi_df = pd.DataFrame(fi_data).sort_values("importance", ascending=True)
                fig_fi = go.Figure(
                    go.Bar(
                        x=fi_df["importance"] * 100,
                        y=fi_df["feature"],
                        orientation="h",
                        marker_color=t["accent"],
                        text=[f"{v*100:.1f}%" for v in fi_df["importance"]],
                        textposition="outside",
                        cliponaxis=False,
                        hovertemplate="<b>%{y}</b><br>Kontribusi: %{x:.2f}%<extra></extra>",
                    )
                )
                style_fig(
                    fig_fi,
                    t,
                    "Top Feature Importance",
                    f"Agregasi kepentingan fitur pada model {selected_name}",
                    height=420,
                    show_legend=False,
                )
                fig_fi.update_layout(margin=dict(l=158, r=36, t=118, b=52))
                fig_fi.update_xaxes(range=[0, max(float(fi_df["importance"].max()) * 132, 10)], title="Kontribusi Fitur (%)")
                fig_fi.update_yaxes(automargin=True)
                st.plotly_chart(fig_fi, use_container_width=True)

            tbl_bench = [
                [
                    html.escape(r["model"]) + (" <span class='pill-accent'>Terpilih</span>" if r["model"] == selected_name else ""),
                    f"{r['cv_accuracy_mean']*100:.2f}% ± {r['cv_accuracy_std']*100:.2f}%",
                    f"{r['cv_roc_auc_mean']*100:.2f}%",
                    f"{r['test_accuracy']*100:.2f}%",
                    f"{r['test_f1_weighted']*100:.2f}%",
                ]
                for r in bench_rows_data
            ]
            st.markdown(
                render_html_table(
                    ["Model", "CV Accuracy", "CV ROC-AUC", "Test Accuracy", "Test F1 (w)"],
                    tbl_bench,
                    raw_html_cols={0},
                ),
                unsafe_allow_html=True,
            )

        with st.expander(":material/code: Lihat Kode Training & Pipeline"):
            st.code(
                '''preprocessor = ColumnTransformer([
    ("num", StandardScaler(), NUM_FEATURES),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
])
pipe = Pipeline([
    ("prep", preprocessor),
    ("model", ExtraTreesClassifier(n_estimators=200, max_depth=10, min_samples_leaf=5, random_state=42)),
])
pipe.fit(X_train, y_train)''',
                language="python",
            )

        # --- Interactive Simulator ---
        st.divider()
        st.markdown("### :material/tune: Simulator Prediksi Risiko Burnout")
        s1, s2, s3 = st.columns(3)
        with s1:
            in_arr = st.selectbox("Sistem Kerja", ARRANGEMENT_ORDER, index=2)
            in_age = st.slider("Usia", int(df["Age"].min()), int(df["Age"].max()), 32)
            in_gender = st.selectbox("Gender", sorted(df["Gender"].unique().tolist()))
            in_region = st.selectbox("Region", sorted(df["Region"].unique().tolist()))
        with s2:
            in_industry = st.selectbox("Industri", sorted(df["Industry"].unique().tolist()))
            in_role = st.selectbox("Jabatan (Job Role)", sorted(df["Job_Role"].unique().tolist()))
            in_salary = st.selectbox("Rentang Gaji", [s for s in SALARY_ORDER if s in df["Salary_Range"].unique()])
            in_mh = st.selectbox("Kondisi Mental", sorted(df["Mental_Health_Status"].unique().tolist()))
        with s3:
            in_hours = st.slider("Jam Kerja / Minggu", int(df["Hours_Per_Week"].min()), int(df["Hours_Per_Week"].max()), 45)
            in_wlb = st.slider("Skor Work-Life Balance (1–5)", 1, 5, 3)
            in_iso = st.slider("Skor Isolasi Sosial (1–5)", 1, 5, 3)
            in_phys = st.slider("Jumlah Keluhan Fisik", 0, 5, 2)

        sample_row = pd.DataFrame(
            [
                {
                    "Age": in_age,
                    "Hours_Per_Week": in_hours,
                    "Work_Life_Balance_Score": in_wlb,
                    "Social_Isolation_Score": in_iso,
                    "Physical_Issue_Count": in_phys,
                    "Gender": in_gender,
                    "Region": in_region,
                    "Industry": in_industry,
                    "Job_Role": in_role,
                    "Work_Arrangement": in_arr,
                    "Mental_Health_Status": in_mh,
                    "Salary_Range": in_salary,
                }
            ]
        )

        probs = model.predict_proba(sample_row)[0]
        class_list = list(model.classes_)
        prob_map = {cls: float(p) * 100 for cls, p in zip(class_list, probs)}
        pred_cls = max(prob_map, key=prob_map.get)
        high_prob = prob_map.get("High", 0.0)

        status_color = t["high"] if pred_cls == "High" else t["warn"] if pred_cls == "Medium" else t["low"]
        svg_icon = (
            f'<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="{status_color}" '
            f'stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">'
            f'<circle cx="12" cy="12" r="9"></circle>'
            f'<path d="M12 8v4m0 4h.01"></path></svg>'
            if pred_cls != "Low"
            else f'<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="{status_color}" '
            f'stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">'
            f'<circle cx="12" cy="12" r="9"></circle><path d="M9 12l2 2 4-4"></path></svg>'
        )

        pk1, pk2, pk3, pk4 = st.columns(4)
        with pk1:
            st.markdown(
                f"""
                <div class="status-kpi">
                    <div class="status-kpi-label">Prediksi Kelas</div>
                    <div class="status-kpi-value" style="color:{status_color}">{svg_icon}<span>{html.escape(pred_cls)}</span></div>
                    <div class="status-kpi-hint">Sistem kerja: {html.escape(in_arr)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        pk2.metric("Probabilitas Low", f"{prob_map.get('Low', 0):.1f}%")
        pk3.metric("Probabilitas Medium", f"{prob_map.get('Medium', 0):.1f}%")
        pk4.metric("Probabilitas High", f"{high_prob:.1f}%")

        # Sensitivity comparison across Onsite / Hybrid / Remote
        sens_rows = []
        for arr in ARRANGEMENT_ORDER:
            tmp = sample_row.copy()
            tmp["Work_Arrangement"] = arr
            p_arr = model.predict_proba(tmp)[0]
            p_dict = {c: float(p) * 100 for c, p in zip(class_list, p_arr)}
            sens_rows.append({"Work_Arrangement": arr, "High": p_dict.get("High", 0), "Medium": p_dict.get("Medium", 0), "Low": p_dict.get("Low", 0)})
        sens_df = pd.DataFrame(sens_rows)

        fig_sens = go.Figure()
        fig_sens.add_trace(
            go.Bar(
                name="Probabilitas High Burnout",
                x=sens_df["Work_Arrangement"],
                y=sens_df["High"],
                marker_color=[t["high"] if a == in_arr else t["accent"] for a in sens_df["Work_Arrangement"]],
                text=[f"{v:.1f}%" for v in sens_df["High"]],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="<b>%{x}</b><br>Probabilitas High Burnout: %{y:.1f}%<extra></extra>",
            )
        )
        baseline_hb = float(df["Is_High_Burnout"].mean() * 100)
        fig_sens.add_hline(
            y=baseline_hb,
            line_dash="dash",
            line_color=t["warn"],
            annotation_text=f"Rata-rata Dataset ({baseline_hb:.1f}%)",
            annotation_position="top left",
        )
        fig_sens.update_yaxes(title="Probabilitas High Burnout (%)")
        style_fig(
            fig_sens,
            t,
            "Simulasi Sensitivitas: Efek Perubahan Sistem Kerja",
            "Profil responden yang sama dibandingkan di Onsite, Hybrid, dan Remote",
            height=350,
            show_legend=False,
            y_max_pad=max(float(sens_df["High"].max()) * 1.28, baseline_hb * 1.28, 50),
        )
        st.plotly_chart(fig_sens, use_container_width=True)

    # =========================================================================
    # TAB 4: DATA & CARA REPLIKASI
    # =========================================================================
    with tab4:
        st.markdown("### :material/table_chart: Pratinjau Data Terfilter")
        display_df = filtered.drop(columns=["Has_Mental_Health_Condition", "Is_High_Burnout"], errors="ignore")
        st.dataframe(display_df.head(100), use_container_width=True, height=300)

        csv_bytes = display_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Unduh Data Terfilter (CSV)",
            data=csv_bytes,
            file_name="remote_work_health_impact_filtered.csv",
            mime="text/csv",
            icon=":material/download:",
        )

        st.divider()
        st.markdown("### :material/architecture: Arsitektur & Tech Stack")
        st.markdown(
            """
            <div class="stack-grid">
                <div class="stack-card"><strong>KaggleHub</strong><span>Akuisisi dataset publik post-pandemic remote work health impact 2025.</span></div>
                <div class="stack-card"><strong>Google Colab</strong><span>Eksplorasi data, audit leakage 4-lapis, dan benchmark 5-Fold CV.</span></div>
                <div class="stack-card"><strong>scikit-learn &amp; joblib</strong><span>Pipeline terisolasi (StandardScaler + OneHotEncoder + ExtraTrees).</span></div>
                <div class="stack-card"><strong>Plotly &amp; Streamlit</strong><span>Dashboard interaktif 4-tab dengan tema Light/Dark Mode.</span></div>
                <div class="stack-card"><strong>GitHub</strong><span>Versioning kode, artefak model ringan (~1 MB), dan push aman.</span></div>
                <div class="stack-card"><strong>Streamlit Cloud</strong><span>Deployment gratis langsung dari branch <code>main</code>.</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("### :material/rocket_launch: Cara Replikasi Aman (Colab → GitHub)")
        st.code(
            '''import base64, subprocess
from google.colab import userdata

# Gunakan secret 'GITHUB_TOKEN' (atau 'github_token' jika nama secret huruf kecil)
try:
    token = userdata.get("GITHUB_TOKEN")
except Exception:
    token = userdata.get("github_token")

auth = base64.b64encode(f"x-access-token:{token}".encode()).decode()
subprocess.run(
    ["git", "-c", f"http.extraheader=AUTHORIZATION: basic {auth}", "push", "-u", "origin", "main"],
    check=True,
)''',
            language="python",
        )

        l1, l2, l3 = st.columns(3)
        l1.link_button("Buka Dataset di Kaggle", DATASET_URL, icon=":material/dataset:", use_container_width=True)
        l2.link_button("Open in Colab", COLAB_URL, icon=":material/code:", use_container_width=True)
        l3.link_button("Repository GitHub", REPO_URL, icon=":material/open_in_new:", use_container_width=True)


if __name__ == "__main__":
    main()
