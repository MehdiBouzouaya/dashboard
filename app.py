import streamlit as st
import numpy as np
import pandas as pd
import joblib
import os
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

st.set_page_config(
    page_title="Airbnb NYC · Price Predictor",
    page_icon="🏠",
    layout="wide"
)

# ── THEME STATE ───────────────────────────────────────────────────────────────
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = True

dark = st.session_state.dark_mode
    
# ── THEME VARIABLES ───────────────────────────────────────────────────────────
if dark:
    BG         = "#0f0f1a"
    SURFACE    = "#1a1a2e"
    SURFACE2   = "#22223a"
    BORDER     = "rgba(255,255,255,0.08)"
    TEXT       = "#f0f0ff"
    TEXT2      = "rgba(255,255,255,0.5)"
    TEXT3      = "rgba(255,255,255,0.25)"
    CARD_BG    = "#1a1a2e"
    STAT_BG    = "#22223a"
    PLOT_BG    = "rgba(0,0,0,0)"
    GRID       = "rgba(255,255,255,0.06)"
    TABLE_BG   = "#1a1a2e"
else:
    BG         = "#f5f5f7"
    SURFACE    = "#ffffff"
    SURFACE2   = "#f0f0f5"
    BORDER     = "rgba(0,0,0,0.08)"
    TEXT       = "#1a1a2e"
    TEXT2      = "rgba(0,0,0,0.5)"
    TEXT3      = "rgba(0,0,0,0.25)"
    CARD_BG    = "#1a1a2e"
    STAT_BG    = "#ffffff"
    PLOT_BG    = "rgba(0,0,0,0)"
    GRID       = "rgba(0,0,0,0.06)"
    TABLE_BG   = "#ffffff"

RED    = "#FF385C"
DARK   = "#1a1a2e"
COLORS = ["#FF385C", "#6366f1", "#f59e0b", "#00b37e", "#8b5cf6"]

# ── GLOBAL CSS ────────────────────────────────────────────────────────────────
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,700;1,400&family=Outfit:wght@300;400;500;600&display=swap');

html, body, [class*="css"], .stApp {{
    font-family: 'Outfit', sans-serif;
    background-color: {BG} !important;
    color: {TEXT} !important;
}}

.stApp {{ background-color: {BG} !important; }}

.hero {{
    background: {SURFACE};
    border-radius: 20px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
    border: 1px solid {BORDER};
}}
.hero h1 {{ font-family: 'Playfair Display', serif; font-size: 2.2rem; color: {TEXT}; margin: 0 0 0.3rem 0; }}
.hero h1 em {{ font-style: italic; color: {RED}; }}
.hero p {{ color: {TEXT2}; font-size: 0.88rem; margin: 0; }}
.metric-row {{ display: flex; gap: 1rem; margin-top: 1.2rem; flex-wrap: wrap; }}
.metric-pill {{
    background: {"rgba(255,255,255,0.06)" if dark else "rgba(0,0,0,0.04)"};
    border: 1px solid {BORDER};
    border-radius: 10px; padding: 0.5rem 1.1rem; text-align: center;
}}
.metric-pill .val {{ font-family: 'Playfair Display', serif; font-size: 1.4rem; color: {TEXT}; }}
.metric-pill .lbl {{ font-size: 0.62rem; color: {TEXT2}; letter-spacing: 0.1em; text-transform: uppercase; }}

.price-card {{
    background: linear-gradient(135deg, #1a1a2e 0%, #2d1f3d 100%);
    border-radius: 18px; padding: 2rem; text-align: center;
    color: white; margin-bottom: 1rem;
    border: 1px solid rgba(255,56,92,0.2);
}}
.price-card .plabel {{ font-size: 0.65rem; letter-spacing: 0.2em; text-transform: uppercase; color: rgba(255,255,255,0.4); margin-bottom: 0.5rem; }}
.price-card .pamount {{ font-family: 'Playfair Display', serif; font-size: 4.5rem; color: white; line-height: 1; margin-bottom: 0.15rem; }}
.price-card .pamount sup {{ font-size: 2rem; color: {RED}; vertical-align: super; }}
.price-card .pnight {{ font-size: 0.78rem; color: rgba(255,255,255,0.3); margin-bottom: 1.2rem; }}
.range-row {{ display: flex; gap: 0.75rem; justify-content: center; }}
.range-box {{ background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.1); border-radius: 10px; padding: 0.55rem 1rem; flex: 1; text-align: center; }}
.range-box .rl {{ font-size: 0.6rem; color: rgba(255,255,255,0.3); text-transform: uppercase; letter-spacing: 0.1em; }}
.range-box .rv {{ font-size: 1.05rem; font-weight: 600; color: rgba(255,255,255,0.85); }}

.section-title {{
    font-size: 0.66rem; font-weight: 600; letter-spacing: 0.16em;
    text-transform: uppercase; color: {TEXT2};
    margin: 1.2rem 0 0.75rem 0; padding-bottom: 0.4rem;
    border-bottom: 1px solid {BORDER};
}}

.stat-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.75rem; margin-bottom: 1.5rem; }}
.stat-box {{
    background: {STAT_BG}; border: 1px solid {BORDER};
    border-radius: 14px; padding: 1.1rem; text-align: center;
}}
.stat-box .s-val {{ font-family: 'Playfair Display', serif; font-size: 1.6rem; color: {TEXT}; }}
.stat-box .s-lbl {{ font-size: 0.66rem; color: {TEXT2}; text-transform: uppercase; letter-spacing: 0.08em; margin-top: 0.2rem; }}
.stat-box .s-delta {{ font-size: 0.72rem; margin-top: 0.2rem; }}
.delta-up {{ color: #00b37e; }}
.delta-dn {{ color: {RED}; }}

.kpi-row {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.75rem; margin-bottom: 1.5rem; }}
.kpi-box {{
    background: {STAT_BG}; border: 1px solid {BORDER};
    border-radius: 14px; padding: 1rem 1.2rem;
    display: flex; align-items: center; gap: 0.9rem;
}}
.kpi-icon {{ font-size: 1.5rem; }}
.kpi-text .kv {{ font-family: 'Playfair Display', serif; font-size: 1.4rem; color: {TEXT}; line-height: 1; }}
.kpi-text .kl {{ font-size: 0.65rem; color: {TEXT2}; text-transform: uppercase; letter-spacing: 0.08em; margin-top: 0.2rem; }}

.bar-container {{ margin-bottom: 0.6rem; }}
.bar-label-row {{ display: flex; justify-content: space-between; margin-bottom: 4px; }}
.bar-label-row span:first-child {{ font-size: 0.78rem; color: {TEXT}; }}
.bar-label-row span:last-child {{ font-size: 0.72rem; color: {TEXT2}; font-weight: 600; }}
.bar-track {{ background: {"rgba(255,255,255,0.08)" if dark else "#e8e8f0"}; border-radius: 999px; height: 6px; width: 100%; }}
.bar-fill {{ height: 100%; border-radius: 999px; background: linear-gradient(90deg, {RED}, #ff7a8a); }}

.compare-row {{ display: grid; grid-template-columns: 1fr 1fr; gap: 0.75rem; margin-top: 0.5rem; }}
.compare-box {{
    background: {STAT_BG}; border: 1px solid {BORDER};
    border-radius: 12px; padding: 0.9rem; text-align: center;
}}
.compare-box.winner {{ border-color: {RED}; background: {"rgba(255,56,92,0.1)" if dark else "#fff0f2"}; }}
.compare-box .cname {{ font-size: 0.72rem; color: {TEXT2}; margin-bottom: 0.3rem; }}
.compare-box .cr2 {{ font-family: 'Playfair Display', serif; font-size: 1.5rem; color: {TEXT}; }}
.compare-box .crmse {{ font-size: 0.75rem; color: {TEXT2}; margin-top: 0.1rem; }}
.compare-box.winner .cr2 {{ color: {RED}; }}
.badge-best {{ display: inline-block; background: {RED}; color: white; font-size: 0.6rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; padding: 0.15rem 0.5rem; border-radius: 999px; margin-bottom: 0.3rem; }}

.train-box {{
    background: {SURFACE}; border: 1px solid {BORDER};
    border-radius: 16px; padding: 1.5rem;
    margin-bottom: 1rem;
}}
.train-box h3 {{ font-size: 1rem; font-weight: 600; color: {TEXT}; margin: 0 0 0.4rem 0; }}
.train-box p {{ font-size: 0.82rem; color: {TEXT2}; margin: 0 0 1rem 0; }}

.advisor-note {{
    background: {"rgba(255,255,255,0.04)" if dark else "rgba(0,0,0,0.03)"};
    border: 1px solid {BORDER};
    border-left: 4px solid {RED};
    border-radius: 14px;
    padding: 0.9rem 1.05rem;
    margin: 0.6rem 0 1rem 0;
}}
.advisor-note .k {{ font-size: 0.72rem; letter-spacing: 0.14em; text-transform: uppercase; color: {TEXT2}; margin-bottom: 0.25rem; font-weight: 600; }}
.advisor-note .t {{ font-size: 0.95rem; color: {TEXT}; line-height: 1.45; margin: 0 0 0.55rem 0; }}
.advisor-note .a {{ font-size: 0.92rem; color: {TEXT2}; line-height: 1.45; margin: 0; }}

.toggle-btn {{
    background: {"rgba(255,255,255,0.08)" if dark else "rgba(0,0,0,0.06)"};
    border: 1px solid {BORDER}; border-radius: 8px;
    padding: 0.35rem 0.85rem; font-size: 0.82rem; color: {TEXT};
    cursor: pointer;
}}

div[data-testid="stTab"] {{ color: {TEXT2}; }}
.stTabs [data-baseweb="tab-list"] {{ background: transparent; gap: 4px; }}
.stTabs [data-baseweb="tab"] {{
    background: {"rgba(255,255,255,0.04)" if dark else "rgba(0,0,0,0.04)"};
    border-radius: 8px; color: {TEXT2}; font-size: 0.85rem;
    border: 1px solid {BORDER};
}}
.stTabs [aria-selected="true"] {{
    background: {RED} !important; color: white !important;
    border-color: {RED} !important;
}}

/* top navbar radio (pill links) */
div[data-testid="stRadio"] {{
    padding-top: 0.15rem;
}}
div[data-testid="stRadio"] [role="radiogroup"] {{
    gap: 8px;
}}
div[data-testid="stRadio"] label {{
    margin: 0 !important;
}}
/* hide the default radio circle */
div[data-testid="stRadio"] label > div:first-child {{
    display: none !important;
}}
/* pill styling */
div[data-testid="stRadio"] label {{
    background: {"rgba(255,255,255,0.04)" if dark else "rgba(0,0,0,0.04)"};
    border: 1px solid {BORDER};
    border-radius: 999px;
    padding: 0.38rem 0.85rem;
    color: {TEXT2};
    font-size: 0.86rem;
    transition: transform 120ms ease, background 120ms ease, border-color 120ms ease, color 120ms ease;
    user-select: none;
}}
div[data-testid="stRadio"] label:hover {{
    transform: translateY(-1px);
    border-color: {"rgba(255,255,255,0.18)" if dark else "rgba(0,0,0,0.14)"};
}}
/* selected pill (requires :has support, works in modern Chromium) */
div[data-testid="stRadio"] label:has(input:checked) {{
    background: {RED} !important;
    border-color: {RED} !important;
    color: white !important;
    box-shadow: 0 10px 25px rgba(255, 56, 92, 0.22);
}}
div[data-testid="stRadio"] label:has(input:checked) * {{
    color: white !important;
}}

.stButton > button {{
    background: linear-gradient(135deg, #FF5A5F, {RED}) !important;
    color: white !important; border: none !important;
    border-radius: 10px !important; font-weight: 600 !important;
    font-family: 'Outfit', sans-serif !important;
}}

div[data-testid="stMetric"] {{
    background: {STAT_BG}; border: 1px solid {BORDER};
    border-radius: 12px; padding: 0.75rem 1rem;
}}

.stSelectbox > div, .stNumberInput > div, .stSlider {{
    color: {TEXT} !important;
}}

footer {{ visibility: hidden; }}

/* hero card wrapping the two columns */
div[data-testid="stHorizontalBlock"]:has(div.hero-left) {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 20px;
    padding: 2rem 2.5rem !important;
    margin-bottom: 1.5rem;
    align-items: stretch;
}}
div[data-testid="stHorizontalBlock"]:has(div.hero-left) > div:nth-child(2) {{
    padding-left: 2rem !important;
}}
div[data-testid="stHorizontalBlock"]:has(div.hero-left) [data-testid="stFileUploaderDropzone"] {{
    padding: 1rem !important;
    border-radius: 12px !important;
    border-color: {BORDER} !important;
    background: {"rgba(255,255,255,0.04)" if dark else "rgba(0,0,0,0.03)"} !important;
}}
div[data-testid="stHorizontalBlock"]:has(div.hero-left) [data-testid="stFileUploaderDropzoneInstructions"] > div > span {{
    font-size: 0.82rem !important;
}}
div[data-testid="stHorizontalBlock"]:has(div.hero-left) [data-testid="stFileUploaderDropzoneInstructions"] > div > small {{
    font-size: 0.7rem !important;
}}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# ── FUNCTIONS (defined BEFORE hero so upload handler can call them) ───────────
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_resource
def load_model_from_disk():
    """
    Loads the most recently trained model.
    Backwards compatible with the old RandomForest-only filenames.
    """
    meta_path = "model/model_meta.pkl"
    model_path = "model/trained_model.pkl"
    cols_path = "model/model_columns.pkl"

    # New format
    if os.path.exists(model_path) and os.path.exists(cols_path):
        model = joblib.load(model_path)
        columns = joblib.load(cols_path)
        meta = joblib.load(meta_path) if os.path.exists(meta_path) else {}
        return model, columns, meta

    # Old format (Random Forest)
    old_model_path = "model/random_forest_model.pkl"
    if os.path.exists(old_model_path) and os.path.exists(cols_path):
        model = joblib.load(old_model_path)
        columns = joblib.load(cols_path)
        meta = {"model_type": "Random Forest"}
        return model, columns, meta

    return None, None, {}

@st.cache_data
def load_data_from_disk():
    df = pd.read_csv("AB_NYC_2019.csv")
    return clean_df(df)

def clean_df(df):
    df = df.drop_duplicates()
    df["reviews_per_month"] = df["reviews_per_month"].fillna(0)
    df["name"]      = df["name"].fillna("Unknown")
    df["host_name"] = df["host_name"].fillna("Unknown")
    df = df[df["price"] > 0]
    df["log_price"] = np.log(df["price"])
    return df

def train_model(df, model_type: str):
    df_model = pd.get_dummies(df, columns=["room_type", "neighbourhood_group"], drop_first=True)
    feature_cols = [
        "minimum_nights", "number_of_reviews", "reviews_per_month",
        "availability_365", "calculated_host_listings_count", "latitude", "longitude"
    ] + [c for c in df_model.columns if c.startswith("room_type_") or c.startswith("neighbourhood_group_")]
    feature_cols = [c for c in feature_cols if c in df_model.columns]
    X = df_model[feature_cols]
    y = df_model["log_price"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    if model_type == "Linear Regression":
        model = LinearRegression().fit(X_train, y_train)
        pred = model.predict(X_test)
    else:
        # Default: Random Forest
        model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)

    r2 = r2_score(y_test, pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))

    os.makedirs("model", exist_ok=True)
    joblib.dump(model, "model/trained_model.pkl")
    joblib.dump(X_train.columns.tolist(), "model/model_columns.pkl")
    joblib.dump({"model_type": model_type}, "model/model_meta.pkl")

    return model, X_train.columns.tolist(), r2, rmse, len(df)

# ── CHART HELPER ──────────────────────────────────────────────────────────────
def base_layout(title=""):
    return dict(
        title=dict(text=title, font=dict(size=13, color=TEXT, family="Outfit")),
        paper_bgcolor=PLOT_BG,
        plot_bgcolor=PLOT_BG,
        font=dict(family="Outfit, sans-serif", color=TEXT2, size=11),
        margin=dict(l=10, r=10, t=40, b=10),
        showlegend=True,
        legend=dict(font=dict(size=11), bgcolor="rgba(0,0,0,0)"),
    )


# ══════════════════════════════════════════════════════════════════════════════
# ── HERO ─────────────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

REQUIRED_COLS = {
    "neighbourhood_group", "room_type", "latitude", "longitude",
    "minimum_nights", "number_of_reviews", "reviews_per_month",
    "availability_365", "calculated_host_listings_count", "price"
}

model_r2, model_rmse, n_listings = 0.584, 0.452, 48847
model_type = "Random Forest"
if "trained_metrics" in st.session_state:
    model_r2 = st.session_state.trained_metrics["r2"]
    model_rmse = st.session_state.trained_metrics["rmse"]
    n_listings = st.session_state.trained_metrics["n"]
    model_type = st.session_state.trained_metrics.get("model_type", model_type)
else:
    # Prefer metadata from disk/session if available
    model_type = (
        st.session_state.get("model_meta", {}).get("model_type")
        or model_type
    )

# ── TOP NAVBAR (website-style) ───────────────────────────────────────────────
nav_left, nav_right = st.columns([2.2, 1.8], vertical_alignment="center")

with nav_left:
    st.markdown(
        f"""
        <div style="display:flex; align-items:baseline; gap:0.55rem; padding:0.25rem 0 0.4rem 0;">
          <div style="font-family:'Playfair Display',serif; font-size:1.65rem; color:{TEXT}; line-height:1;">
            Airbnb <em style="font-style:italic; color:{RED};">Price</em> Predictor
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with nav_right:
    st.radio(
        "Navigation",
        ["⚙️  Overview & Train", "📊  Business Insights", "🏠  Predictor"],
        horizontal=True,
        key="top_nav",
        label_visibility="collapsed",
    )

st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)

# ── HERO rendered as st.columns so widgets land inside the card ───────────────
_hero_left, _hero_right = st.columns([2, 1.2])

with _hero_left:
    model_badge = "Linear Regression" if model_type == "Linear Regression" else "Random Forest"
    cols_for_header = st.session_state.get("columns")
    if cols_for_header is None and os.path.exists("model/model_columns.pkl"):
        try:
            cols_for_header = joblib.load("model/model_columns.pkl")
        except Exception:
            cols_for_header = None

    metric4_val = "100" if model_badge == "Random Forest" else (f"{len(cols_for_header):,}" if cols_for_header else "—")
    metric4_lbl = "Trees" if model_badge == "Random Forest" else "Features"

    st.markdown(f"""
    <div class="hero-left">
        <p style="color:{TEXT2};font-size:0.88rem;margin:0 0 1.2rem 0;">
            {model_badge} · NYC 2019 · Upload your data and retrain anytime
        </p>
        <div class="metric-row">
            <div class="metric-pill"><div class="val">{n_listings:,}</div><div class="lbl">Listings</div></div>
            <div class="metric-pill"><div class="val">{model_r2:.3f}</div><div class="lbl">R²</div></div>
            <div class="metric-pill"><div class="val">{model_rmse:.3f}</div><div class="lbl">RMSE</div></div>
            <div class="metric-pill"><div class="val">{metric4_val}</div><div class="lbl">{metric4_lbl}</div></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

with _hero_right:
    st.markdown(
        f"""
        <div style="height:100%; display:flex; align-items:center; justify-content:flex-end; padding-right:0.25rem;">
          <div style="color:{TEXT3}; font-size:0.8rem; text-align:right; max-width:360px;">
            Tip: train a fresh model from your own CSV in <b>Overview & Train</b>, then use <b>Predictor</b> to price a listing.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ── RESOLVE MODEL & DATA ──────────────────────────────────────────────────────
if "model" in st.session_state and "columns" in st.session_state:
    model   = st.session_state.model
    columns = st.session_state.columns
    model_meta = st.session_state.get("model_meta", {})
elif os.path.exists("model/trained_model.pkl") or os.path.exists("model/random_forest_model.pkl"):
    model, columns, model_meta = load_model_from_disk()
else:
    model, columns = None, None
    model_meta = {}

if "df" in st.session_state:
    df = st.session_state.df
elif os.path.exists("AB_NYC_2019.csv"):
    df = load_data_from_disk()
else:
    df = None


# ══════════════════════════════════════════════════════════════════════════════
# ── TOP NAV (render section by selection) ─────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
active_page = st.session_state.get("top_nav", "⚙️  Overview & Train")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW & TRAIN
# ══════════════════════════════════════════════════════════════════════════════
if active_page == "⚙️  Overview & Train":
    left, right = st.columns([1.15, 1])

    with left:
        st.markdown(f'<div class="section-title">Train your model</div>', unsafe_allow_html=True)

        uploaded = st.file_uploader(
            "📂 Upload a CSV",
            type=["csv"],
            key="overview_upload",
            help="Limit 200MB per file • CSV",
        )

        model_choice = st.radio(
            "Model",
            ["Random Forest", "Linear Regression"],
            horizontal=True,
            key="model_choice",
        )

        training_eta = "~1 minute" if model_choice == "Random Forest" else "a few seconds"
        st.caption(f"Estimated training time: **{training_eta}** for **{model_choice}**.")

        if uploaded:
            try:
                df_up = pd.read_csv(uploaded)
                missing = REQUIRED_COLS - set(df_up.columns)
                if missing:
                    st.error(f"❌ Missing columns: {', '.join(sorted(missing))}")
                else:
                    st.caption(f"✅  **{len(df_up):,} rows** · {len(df_up.columns)} columns")
                    train_btn = st.button(
                        "🚀 Train Model",
                        type="primary",
                        use_container_width=True,
                        key="overview_train",
                    )
                    if train_btn:
                        with st.spinner(f"Training {model_choice}..."):
                            df_clean = clean_df(df_up.copy())
                            trained_model, trained_cols, r2, rmse, n = train_model(df_clean, model_choice)

                        st.session_state.model = trained_model
                        st.session_state.columns = trained_cols
                        st.session_state.df = df_clean
                        st.session_state.model_meta = {"model_type": model_choice}
                        st.session_state.trained_metrics = {"r2": r2, "rmse": rmse, "n": n, "model_type": model_choice}

                        load_model_from_disk.clear()
                        st.success(f"✅ Trained {model_choice} on {n:,} rows · R² {r2:.4f}")
                        st.rerun()
            except Exception as e:
                st.error(f"Error reading file: {e}")
        elif model is None and not (os.path.exists("model/trained_model.pkl") or os.path.exists("model/random_forest_model.pkl")):
            st.caption("⚠️ No model yet. Upload a CSV to get started.")

        with st.expander("Required columns", expanded=False):
            st.code(
                "neighbourhood_group, room_type, latitude, longitude, minimum_nights,\n"
                "number_of_reviews, reviews_per_month, availability_365,\n"
                "calculated_host_listings_count, price"
            )

        if "trained_metrics" in st.session_state:
            m = st.session_state.trained_metrics
            with st.expander("Training results", expanded=False):
                r1, r2, r3, r4 = st.columns(4)
                r1.metric("Model", m.get("model_type", "—"))
                r2.metric("Rows trained on", f"{m.get('n', 0):,}")
                r3.metric("R²", f"{m.get('r2', 0.0):.4f}")
                r4.metric("RMSE", f"{m.get('rmse', 0.0):.4f}")

    with right:
        st.markdown(f'<div class="section-title">Current dataset</div>', unsafe_allow_html=True)

        if df is not None:
            i1, i2, i3, i4 = st.columns(4)
            i1.metric("Rows",          f"{len(df):,}")
            i2.metric("Boroughs",      df["neighbourhood_group"].nunique())
            i3.metric("Neighbourhoods", df["neighbourhood"].nunique() if "neighbourhood" in df.columns else "—")
            i4.metric("Price range",   f"${df['price'].min():.0f} – ${df['price'].max():.0f}")

            with st.expander("Preview dataset (first 20 rows)", expanded=False):
                st.dataframe(df.head(20), use_container_width=True)
        else:
            st.info("No dataset loaded yet. Upload a CSV on the left to get started.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — PREDICTOR
# ══════════════════════════════════════════════════════════════════════════════
if active_page == "🏠  Predictor":
    if model is None:
        st.warning("⚠️ No model loaded. Go to **Overview & Train** to upload a dataset and train.")
    else:
        left, right = st.columns([1.4, 1])

        with left:
            st.markdown(f'<div class="section-title">📍 Location</div>', unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            boroughs = ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"]
            with c1:
                neighbourhood_group = st.selectbox("Borough", boroughs, key="pred_borough")
            with c2:
                room_type = st.selectbox(
                    "Room Type",
                    ["Entire home/apt", "Private room", "Shared room"],
                    key="pred_room_type",
                )

            borough_coords = {
                "Manhattan":     (40.7831, -73.9712),
                "Brooklyn":      (40.6782, -73.9442),
                "Queens":        (40.7282, -73.7949),
                "Bronx":         (40.8448, -73.8648),
                "Staten Island": (40.5795, -74.1502),
            }
            dlat, dlon = borough_coords[neighbourhood_group]
            c3, c4 = st.columns(2)
            with c3:
                latitude = st.number_input("Latitude", value=dlat, format="%.4f", step=0.001, key="pred_lat")
            with c4:
                longitude = st.number_input("Longitude", value=dlon, format="%.4f", step=0.001, key="pred_lon")

            # Mini map preview
            try:
                st.map(pd.DataFrame([{"lat": float(latitude), "lon": float(longitude)}]), zoom=11)
            except Exception:
                pass

            st.markdown(f'<div class="section-title">🛏️ Stay Details</div>', unsafe_allow_html=True)
            c5, c6 = st.columns(2)
            with c5:
                minimum_nights = st.slider("Minimum Nights", 1, 30, 2, key="pred_min_nights")
            with c6:
                availability_365 = st.slider("Availability (days/year)", 0, 365, 180, key="pred_avail")

            st.markdown(f'<div class="section-title">⭐ Reviews & Host</div>', unsafe_allow_html=True)
            c7, c8, c9 = st.columns(3)
            with c7:
                number_of_reviews = st.number_input(
                    "Total Reviews", min_value=0, max_value=600, value=20, key="pred_total_reviews"
                )
            with c8:
                reviews_per_month = st.number_input(
                    "Reviews / Month", min_value=0.0, max_value=30.0, value=1.5, step=0.1, key="pred_rpm"
                )
            with c9:
                host_listings = st.number_input(
                    "Host Listings", min_value=1, max_value=300, value=1, key="pred_host_listings"
                )

            # Small reset button at bottom
            rb1, rb2, rb3 = st.columns([6, 2.2, 6])
            with rb2:
                if st.button("Reset", key="pred_reset"):
                    for k in [
                        "pred_borough", "pred_room_type", "pred_lat", "pred_lon",
                        "pred_min_nights", "pred_avail", "pred_total_reviews",
                        "pred_rpm", "pred_host_listings", "pred_occ", "pred_fee"
                    ]:
                        if k in st.session_state:
                            del st.session_state[k]
                    st.rerun()

        with right:
            st.markdown(f'<div class="section-title">Assumptions</div>', unsafe_allow_html=True)
            a1, a2 = st.columns(2)
            with a1:
                occ_rate = st.slider("Occupancy rate", 0.10, 0.95, 0.65, 0.05, key="pred_occ")
            with a2:
                platform_fee = st.slider("Platform fee", 0.00, 0.20, 0.03, 0.01, key="pred_fee")

            input_dict = {col: 0 for col in columns}
            input_dict["minimum_nights"]                 = minimum_nights
            input_dict["number_of_reviews"]              = number_of_reviews
            input_dict["reviews_per_month"]              = reviews_per_month
            input_dict["availability_365"]               = availability_365
            input_dict["calculated_host_listings_count"] = host_listings
            input_dict["latitude"]                       = latitude
            input_dict["longitude"]                      = longitude
            if room_type == "Private room" and "room_type_Private room" in input_dict:
                input_dict["room_type_Private room"] = 1
            elif room_type == "Shared room" and "room_type_Shared room" in input_dict:
                input_dict["room_type_Shared room"] = 1
            ng_col = f"neighbourhood_group_{neighbourhood_group}"
            if ng_col in input_dict:
                input_dict[ng_col] = 1

            X_input  = pd.DataFrame([input_dict])[columns]
            log_pred = model.predict(X_input)[0]
            price    = np.exp(log_pred)
            low, high, mid = int(price * 0.82), int(price * 1.18), int(price)

            rev_week_gross = mid * 7
            rev_month_gross = mid * 30
            rev_annual_gross = mid * availability_365 * occ_rate
            rev_annual_net = rev_annual_gross * (1 - platform_fee)

            st.markdown(f"""
            <div class="price-card">
                <div class="plabel">Estimated Nightly Price</div>
                <div class="pamount"><sup>$</sup>{mid}</div>
                <div class="pnight">per night</div>
                <div class="range-row">
                    <div class="range-box"><div class="rl">Low</div><div class="rv">${low}</div></div>
                    <div class="range-box"><div class="rl">High</div><div class="rv">${high}</div></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown(f'<div class="section-title">💰 Revenue Projection</div>', unsafe_allow_html=True)
            st.markdown(f"""
            <div class="stat-grid">
                <div class="stat-box">
                    <div class="s-val">${rev_week_gross:,}</div>
                    <div class="s-lbl">Weekly gross</div>
                </div>
                <div class="stat-box">
                    <div class="s-val">${rev_month_gross:,}</div>
                    <div class="s-lbl">Monthly gross</div>
                </div>
                <div class="stat-box">
                    <div class="s-val">${int(rev_annual_net):,}</div>
                    <div class="s-lbl">Annual net</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            st.caption(f"Annual net assumes {int(occ_rate*100)}% occupancy and {int(platform_fee*100)}% platform fees.")

            with st.expander("What drives the price? (top factors)", expanded=False):
                st.markdown(f'<div class="section-title">📊 Key Drivers</div>', unsafe_allow_html=True)
                if hasattr(model, "feature_importances_"):
                    fi = pd.Series(model.feature_importances_, index=columns).sort_values(ascending=False).head(8)
                elif hasattr(model, "coef_"):
                    coef = np.ravel(model.coef_)
                    fi = pd.Series(np.abs(coef), index=columns).sort_values(ascending=False).head(8)
                else:
                    fi = pd.Series(dtype=float)

                fi_pct = (fi / fi.sum() * 100).round(1) if len(fi) else fi
                max_pct = float(fi_pct.max()) if len(fi_pct) else 0.0
                bars_html = ""
                if len(fi_pct):
                    for feat, pct in fi_pct.items():
                        label = feat.replace("neighbourhood_group_", "Borough: ").replace("room_type_", "Room: ")
                        bar_width = round((pct / max_pct) * 100, 1) if max_pct else 0
                        bars_html += (
                            f'<div class="bar-container">'
                            f'<div class="bar-label-row"><span>{label}</span><span>{pct}%</span></div>'
                            f'<div class="bar-track"><div class="bar-fill" style="width:{bar_width}%"></div></div>'
                            f'</div>'
                        )
                    st.markdown(bars_html, unsafe_allow_html=True)
                else:
                    st.info("Key drivers are not available for this model.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — BUSINESS INSIGHTS
# ══════════════════════════════════════════════════════════════════════════════
if active_page == "📊  Business Insights":
    if df is None:
        st.warning("⚠️ No data loaded. Upload a dataset in **Overview & Train**.")
    else:
        df_cap = df[df["price"] <= 500]

        total_rev_potential = int(df["price"].sum() * 0.65)
        avg_price    = int(df["price"].mean())
        median_price = int(df["price"].median())
        total_hosts  = df["host_id"].nunique() if "host_id" in df.columns else len(df)

        st.markdown(f"""
        <div class="kpi-row">
            <div class="kpi-box">
                <div class="kpi-icon">💵</div>
                <div class="kpi-text">
                    <div class="kv">${avg_price}</div>
                    <div class="kl">Avg Nightly Price</div>
                </div>
            </div>
            <div class="kpi-box">
                <div class="kpi-icon">📊</div>
                <div class="kpi-text">
                    <div class="kv">${median_price}</div>
                    <div class="kl">Median Price</div>
                </div>
            </div>
            <div class="kpi-box">
                <div class="kpi-icon">🏠</div>
                <div class="kpi-text">
                    <div class="kv">{len(df):,}</div>
                    <div class="kl">Active Listings</div>
                </div>
            </div>
            <div class="kpi-box">
                <div class="kpi-icon">👤</div>
                <div class="kpi-text">
                    <div class="kv">{total_hosts:,}</div>
                    <div class="kl">Unique Hosts</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── EXEC SUMMARY ──────────────────────────────────────────────────────
        s1, s2 = st.columns([1.2, 1])
        with s1:
            top_boro = df.groupby("neighbourhood_group")["price"].median().sort_values(ascending=False)
            top_boro_name = top_boro.index[0] if len(top_boro) else "—"
            top_boro_val = float(top_boro.iloc[0]) if len(top_boro) else 0.0
            st.markdown(
                f"""
                <div class="train-box">
                  <h3>Advisor view (what matters)</h3>
                  <p>
                    Think like an operator: your results come from <b>market selection</b> (where you buy),
                    <b>positioning</b> (what you offer), and <b>pricing discipline</b> (how you capture demand).
                  </p>
                  <p style="margin:0">
                    <b>Premium market signal:</b> {top_boro_name} has the highest median price (~${top_boro_val:.0f}).
                    Use medians as your underwriting baseline, then earn premium pricing through quality and guest experience.
                  </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with s2:
            st.markdown(
                f"""
                <div class="train-box">
                  <h3>Recommended plan</h3>
                  <p style="margin:0.25rem 0 0.6rem 0">Choose a strategy, then follow the charts in order:</p>
                  <ul style="margin:0; padding-left:1.1rem; color:{TEXT2}; font-size:0.85rem; line-height:1.6;">
                    <li><b>Premium strategy:</b> buy where medians are high, then differentiate to reach top-tier ADR.</li>
                    <li><b>Cashflow strategy:</b> prioritize strong demand signals (reviews) and stable mid-market pricing.</li>
                    <li><b>Low-risk entry:</b> avoid the most saturated zones unless your product is clearly better.</li>
                  </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # ── ROW 1: Revenue by Borough + Market Share ──────────────────────────
        col1, col2 = st.columns(2)

        with col1:
            st.markdown(f'<div class="section-title">💰 Revenue Potential by Borough</div>', unsafe_allow_html=True)
            boro = (df.groupby("neighbourhood_group").agg(
                        avg_price=("price", "mean"),
                        listings=("price", "count"),
                        median_price=("price", "median"),
                    ).round(0).reset_index().sort_values("avg_price", ascending=False))
            boro["est_annual_rev"] = (boro["avg_price"] * 365 * 0.65 * boro["listings"]).astype(int)

            fig1 = go.Figure()
            fig1.add_trace(go.Bar(
                x=boro["neighbourhood_group"], y=boro["avg_price"],
                name="Avg Price", marker_color=RED, marker_line_width=0
            ))
            fig1.add_trace(go.Scatter(
                x=boro["neighbourhood_group"], y=boro["median_price"],
                name="Median", mode="markers",
                marker=dict(color="#f59e0b", size=11, symbol="diamond")
            ))
            fig1.update_layout(**base_layout("Avg & Median Price by Borough"))
            fig1.update_yaxes(tickprefix="$", gridcolor=GRID, zeroline=False)
            fig1.update_xaxes(showgrid=False)
            st.plotly_chart(fig1, use_container_width=True)
            st.markdown(
                """
                <div class="advisor-note">
                  <div class="k">Advisor note</div>
                  <div class="t"><b>Key takeaway:</b> A higher <b>median</b> signals broad pricing strength (more reliable than the average).</div>
                  <div class="a"><b>What to do:</b> Underwrite using the median. Target high-median boroughs for premium purchases; if average ≫ median, treat it as outlier-driven and only pay up if you can deliver a clearly premium product.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col2:
            st.markdown(f'<div class="section-title">📈 Market Share by Borough</div>', unsafe_allow_html=True)
            share = df["neighbourhood_group"].value_counts().reset_index()
            share.columns = ["Borough", "Listings"]
            fig2 = go.Figure(go.Pie(
                labels=share["Borough"], values=share["Listings"],
                hole=0.52,
                marker=dict(colors=COLORS, line=dict(color=BG, width=2)),
                textfont=dict(size=12),
            ))
            fig2.update_layout(**base_layout("Listing Distribution by Borough"))
            fig2.update_layout(margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig2, use_container_width=True)
            st.markdown(
                """
                <div class="advisor-note">
                  <div class="k">Advisor note</div>
                  <div class="t"><b>Key takeaway:</b> Listing share is a proxy for <b>competition density</b>.</div>
                  <div class="a"><b>What to do:</b> For easier traction, pick lower-share boroughs with acceptable pricing. If you enter a high-share borough, plan to win with better photos, better amenities, and tighter operations.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # ── ROW 2: Pricing Strategy + Availability Impact ─────────────────────
        col3, col4 = st.columns(2)

        with col3:
            st.markdown(f'<div class="section-title">🎯 Pricing Strategy by Room Type</div>', unsafe_allow_html=True)
            room = (df.groupby("room_type").agg(
                        avg_price=("price", "mean"),
                        median_price=("price", "median"),
                        listings=("price", "count"),
                        avg_reviews=("number_of_reviews", "mean"),
                    ).round(1).reset_index().sort_values("avg_price", ascending=False))
            room["rev_per_listing"] = (room["avg_price"] * 365 * 0.65).astype(int)

            fig3 = go.Figure()
            fig3.add_trace(go.Bar(
                x=room["room_type"], y=room["avg_price"],
                name="Avg Price",
                marker_color=[RED, "#f59e0b", "#6366f1"], marker_line_width=0
            ))
            fig3.add_trace(go.Scatter(
                x=room["room_type"], y=room["median_price"],
                name="Median", mode="markers",
                marker=dict(color="#00b37e", size=11, symbol="diamond")
            ))
            fig3.update_layout(**base_layout("Avg Price by Room Type"))
            fig3.update_yaxes(tickprefix="$", gridcolor=GRID, zeroline=False)
            fig3.update_xaxes(showgrid=False)
            st.plotly_chart(fig3, use_container_width=True)
            st.markdown(
                """
                <div class="advisor-note">
                  <div class="k">Advisor note</div>
                  <div class="t"><b>Key takeaway:</b> The median is the most realistic “market rate” for each room type.</div>
                  <div class="a"><b>What to do:</b> Launch near the median to build momentum (reviews + ranking). Once occupancy is stable, raise price toward the average—after upgrading the listing experience.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col4:
            st.markdown(f'<div class="section-title">📅 How Availability Affects Revenue</div>', unsafe_allow_html=True)
            df["avail_bucket"] = pd.cut(
                df["availability_365"], bins=[0, 60, 120, 240, 365],
                labels=["0–60 days", "61–120 days", "121–240 days", "241–365 days"],
                include_lowest=True
            )
            avail = df.groupby("avail_bucket", observed=True).agg(
                avg_price=("price", "mean"),
                listings=("price", "count"),
                avg_reviews=("number_of_reviews", "mean")
            ).reset_index()

            fig4 = make_subplots(specs=[[{"secondary_y": True}]])
            fig4.add_trace(go.Bar(
                x=avail["avail_bucket"].astype(str), y=avail["avg_price"],
                name="Avg Nightly Price", marker_color=RED, marker_line_width=0
            ), secondary_y=False)
            fig4.add_trace(go.Scatter(
                x=avail["avail_bucket"].astype(str), y=avail["listings"],
                name="# Listings", mode="lines+markers",
                line=dict(color="#6366f1", width=2), marker=dict(size=7)
            ), secondary_y=True)
            layout4 = base_layout("Nightly Price & Volume by Availability Range")
            fig4.update_layout(**layout4)
            fig4.update_yaxes(tickprefix="$", gridcolor=GRID, zeroline=False, secondary_y=False)
            fig4.update_yaxes(showgrid=False, secondary_y=True)
            fig4.update_xaxes(showgrid=False)
            st.plotly_chart(fig4, use_container_width=True)
            st.markdown(
                """
                <div class="advisor-note">
                  <div class="k">Advisor note</div>
                  <div class="t"><b>Key takeaway:</b> Availability can trade off with price—some segments discount to stay booked.</div>
                  <div class="a"><b>What to do:</b> If you run high availability, protect ADR with dynamic pricing. If you run low availability, optimize peak dates (weekends/season) and charge a premium for scarcity.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # ── ROW 3: Top Neighbourhoods + Reviews vs Price ───────────────────────
        col5, col6 = st.columns(2)

        with col5:
            st.markdown(f'<div class="section-title">🏆 Top 10 Highest-Value Neighbourhoods</div>', unsafe_allow_html=True)
            top10 = (df.groupby("neighbourhood").agg(
                         avg_price=("price", "mean"),
                         listings=("price", "count"),
                         avg_reviews=("number_of_reviews", "mean")
                     ).reset_index()
                     .query("listings >= 30")
                     .sort_values("avg_price", ascending=False).head(10))
            top10["avg_price"] = top10["avg_price"].round(0)

            fig5 = go.Figure(go.Bar(
                x=top10["avg_price"],
                y=top10["neighbourhood"],
                orientation="h",
                marker=dict(
                    color=top10["avg_price"],
                    colorscale=[[0, "#ffb3c0"], [1, RED]],
                    showscale=False, line_width=0
                ),
                text=top10["avg_price"].apply(lambda x: f"${x:.0f}"),
                textposition="outside"
            ))
            layout5 = base_layout("Top 10 Neighbourhoods by Avg Price (min 30 listings)")
            fig5.update_layout(**layout5)
            fig5.update_layout(height=380, margin=dict(l=10, r=60, t=40, b=10))
            fig5.update_xaxes(visible=False, showgrid=False)
            fig5.update_yaxes(showgrid=False)
            st.plotly_chart(fig5, use_container_width=True)
            st.markdown(
                """
                <div class="advisor-note">
                  <div class="k">Advisor note</div>
                  <div class="t"><b>Key takeaway:</b> These neighborhoods support the highest price points (premium positioning).</div>
                  <div class="a"><b>What to do:</b> Use this as an acquisition shortlist. Validate regulation, seasonality, and comparable occupancy to confirm pricing is repeatable—not driven by a handful of exceptional listings.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col6:
            st.markdown(f'<div class="section-title">⭐ Review Volume vs Price (Demand Signal)</div>', unsafe_allow_html=True)
            sample = df_cap.sample(min(3000, len(df_cap)), random_state=42)
            fig6 = px.scatter(
                sample, x="number_of_reviews", y="price",
                color="neighbourhood_group",
                color_discrete_sequence=COLORS, opacity=0.45,
                trendline="lowess",
                labels={
                    "number_of_reviews": "Number of Reviews (demand proxy)",
                    "price": "Price ($)",
                    "neighbourhood_group": "Borough"
                }
            )
            fig6.update_traces(marker_size=4)
            fig6.update_layout(**base_layout("Reviews vs Price — 3,000 sample with trend"))
            fig6.update_yaxes(tickprefix="$", gridcolor=GRID, zeroline=False)
            fig6.update_xaxes(showgrid=False)
            st.plotly_chart(fig6, use_container_width=True)
            st.markdown(
                """
                <div class="advisor-note">
                  <div class="k">Advisor note</div>
                  <div class="t"><b>Key takeaway:</b> Reviews approximate booking velocity (demand).</div>
                  <div class="a"><b>What to do:</b> For cashflow, target markets with strong review volume at reasonable prices (occupancy tends to be healthier). For premium plays, expect volatility—your edge must be product quality and brand-level presentation.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ══════════════════════════════════════════════════════════════════════════════
# ── THEME TOGGLE (BOTTOM) ─────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

sp1, sp2, sp3 = st.columns([8, 1, 8])
with sp2:
    mode_label = "☀️ Light" if dark else "🌙 Dark"
    if st.button(mode_label, key="theme_toggle"):
        st.session_state.dark_mode = not st.session_state.dark_mode
        st.rerun()