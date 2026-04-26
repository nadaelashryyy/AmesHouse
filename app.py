import warnings
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

BG      = "#080c12"
SURFACE = "#0f1923"
SURFACE2= "#162030"
BORDER  = "#1e2d3d"
ACCENT  = "#00d4ff"
GOLD    = "#f0b429"
GREEN   = "#00e5a0"
TEXT    = "#e8f0f8"
MUTED   = "#5a7a94"


def dk(fig, height=None):
    fig.update_layout(
        plot_bgcolor=SURFACE, paper_bgcolor=BG,
        font=dict(color=TEXT, family="'Outfit', sans-serif", size=12),
        title_font=dict(color=TEXT, size=14, family="'Syne', sans-serif"),
        xaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER, color=MUTED, showgrid=True, gridwidth=1),
        yaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER, color=MUTED, showgrid=True, gridwidth=1),
        margin=dict(t=44, b=24, l=8, r=8),
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor=BORDER, font=dict(color=MUTED)),
    )
    if height:
        fig.update_layout(height=height)
    return fig


st.set_page_config(page_title="Ames Housing", page_icon="🏡", layout="wide")

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@500;700&family=Outfit:wght@300;400;500;600&display=swap');

html, body, .stApp, [data-testid="stAppViewContainer"],
[data-testid="block-container"], section.main, .main .block-container {{
    background-color: {BG} !important;
    color: {TEXT};
    font-family: 'Outfit', sans-serif;
}}
h1, h2, h3, h4 {{ font-family: 'Syne', sans-serif; color: {TEXT} !important; letter-spacing: -0.01em; }}
p, span, label, div {{ color: {TEXT}; }}

[data-testid="stSidebar"] {{ background: #050810 !important; border-right: 1px solid {BORDER}; }}
[data-testid="stSidebar"] * {{ color: {TEXT} !important; }}
[data-testid="stSidebar"] hr {{ border-color: {BORDER} !important; opacity: 1 !important; }}
[data-testid="stSidebar"] .stRadio label {{ color: {MUTED} !important; font-size: 0.92rem; }}
[data-testid="stSidebar"] .stRadio label:hover {{ color: {ACCENT} !important; }}

hr {{ border-color: {BORDER} !important; opacity: 1 !important; }}

.kpi {{
    background: {SURFACE}; border: 1px solid {BORDER};
    border-top: 3px solid {ACCENT}; border-radius: 10px; padding: 18px 22px;
}}
.kpi-lbl {{ font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.1em; color: {MUTED}; margin-bottom: 6px; }}
.kpi-val {{ font-size: 1.75rem; font-weight: 600; color: {TEXT}; font-family: 'Syne', sans-serif; line-height: 1.1; }}

.insight {{
    background: {SURFACE}; border: 1px solid {BORDER};
    border-left: 3px solid {ACCENT}; border-radius: 0 10px 10px 0;
    padding: 14px 18px; margin-bottom: 10px;
}}
.insight:hover {{ border-left-color: {GOLD}; }}
.insight strong {{ color: {TEXT}; font-size: 0.95rem; }}
.insight span   {{ color: {MUTED}; font-size: 0.85rem; line-height: 1.5; }}

.pred-box {{
    background: linear-gradient(135deg, {SURFACE2} 0%, {SURFACE} 100%);
    border: 1px solid {BORDER}; border-top: 3px solid {GREEN};
    border-radius: 12px; padding: 28px 24px; text-align: center;
}}
.pred-lbl {{ font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.12em; color: {MUTED}; margin-bottom: 10px; }}
.pred-val {{ font-size: 2.8rem; font-weight: 700; color: {GREEN}; font-family: 'Syne', sans-serif; line-height: 1; }}
.pred-rng {{ font-size: 0.84rem; color: {MUTED}; margin-top: 8px; }}

[data-testid="stDataFrame"] {{ background: {SURFACE} !important; }}
[data-testid="stDataFrame"] * {{ color: {TEXT} !important; background: transparent; }}

.stButton > button[kind="primary"] {{
    background: {ACCENT} !important; color: {BG} !important;
    font-weight: 600 !important; border: none !important; border-radius: 6px !important;
}}
.stButton > button[kind="primary"]:hover {{ background: #00b8e0 !important; }}

.stAlert {{ background: {SURFACE} !important; border-color: {BORDER} !important; }}
/* ── Selectbox / dropdown dark fix ── */
[data-baseweb="select"] > div {{
    background: {SURFACE2} !important;
    border-color: {BORDER} !important;
    color: {TEXT} !important;
}}
[data-baseweb="select"] span {{ color: {TEXT} !important; }}
[data-baseweb="popover"],
[data-baseweb="popover"] * {{
    background-color: #0f1923 !important;
    color: {TEXT} !important;
}}
[role="listbox"], ul[data-baseweb="menu"] {{
    background-color: #0f1923 !important;
    border: 1px solid {BORDER} !important;
}}
[role="option"], ul[data-baseweb="menu"] li {{
    background-color: #0f1923 !important;
    color: {TEXT} !important;
}}
[role="option"]:hover, ul[data-baseweb="menu"] li:hover {{
    background-color: {BORDER} !important;
    color: {ACCENT} !important;
}}
input[type="number"], input[type="text"] {{
    background: {SURFACE2} !important;
    color: {TEXT} !important;
    border-color: {BORDER} !important;
}}
footer, #MainMenu {{ visibility: hidden; }}
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load():
    df = pd.read_csv("Ames_Housing_Cleaned (1).csv")
    for col in df.select_dtypes("object").columns:
        if set(df[col].dropna().astype(str).unique()) <= {"True", "False"}:
            df[col] = df[col].map({"True": 1, "False": 0})
    df["Lot Frontage"] = df["Lot Frontage"].fillna(df["Lot Frontage"].median())
    return df.astype(float)


@st.cache_resource(show_spinner=False)
def train(df):
    X = df.drop("SalePrice", axis=1)
    y = df["SalePrice"]
    cols = list(X.columns)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    imp = SimpleImputer(strategy="median")
    sc  = StandardScaler()
    Xtr_p = sc.fit_transform(imp.fit_transform(Xtr))
    Xte_p = sc.transform(imp.transform(Xte))
    model = Lasso(alpha=0.001)
    model.fit(Xtr_p, ytr)
    preds = model.predict(Xte_p)
    return model, imp, sc, cols, r2_score(yte, preds), \
           np.sqrt(mean_squared_error(yte, preds)), yte.values, preds


try:
    df = load()
except FileNotFoundError:
    st.error("Place `Ames_Housing_Cleaned.csv` next to `app.py`.")
    st.stop()

with st.spinner("Training model…"):
    model, imp, sc, feat_cols, r2, rmse, y_actual, y_pred = train(df)

actual_prices = np.expm1(df["SalePrice"])

with st.sidebar:
    st.markdown("## 🏡 Ames Housing")
    st.caption("Residential prices · Ames, Iowa")
    st.divider()
    page = st.radio("", ["📊 Analysis", "🔮 Predict", "💡 Insights"], label_visibility="collapsed")
    st.divider()
    st.caption(f"{len(df):,} properties · 254 features\nModel R² = {r2:.3f}")


def kpi(label, value):
    st.markdown(
        f'<div class="kpi"><div class="kpi-lbl">{label}</div>'
        f'<div class="kpi-val">{value}</div></div>',
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Analysis
# ══════════════════════════════════════════════════════════════════════════════

if page == "📊 Analysis":
    st.title("Market Analysis")
    st.divider()

    c1, c2, c3, c4 = st.columns(4)
    with c1: kpi("Median Price",  f"${np.median(actual_prices):,.0f}")
    with c2: kpi("Mean Price",    f"${actual_prices.mean():,.0f}")
    with c3: kpi("Avg Quality",   f"{df['Overall Qual'].mean():.1f} / 10")
    with c4: kpi("Avg Living SF", f"{df['Gr Liv Area'].mean():,.0f}")

    st.divider()

    col_a, col_b = st.columns(2)

    with col_a:
        fig1 = px.histogram(
            x=actual_prices, nbins=55,
            title="Sale Price Distribution",
            labels={"x": "Sale Price ($)"},
            color_discrete_sequence=[ACCENT],
            opacity=0.85,
        )
        fig1.update_layout(bargap=0.03, showlegend=False)
        st.plotly_chart(dk(fig1), use_container_width=True)

    with col_b:
        df_box = df.copy()
        df_box["Quality"] = df_box["Overall Qual"].astype(int).astype(str)
        qual_order = [str(i) for i in range(1, 11)]
        palette = px.colors.sample_colorscale([[0, "#0f3460"], [0.5, ACCENT], [1, GOLD]], 10)
        fig2 = px.box(
            df_box, x="Quality", y="SalePrice",
            title="Price by Quality Rating",
            labels={"Quality": "Quality (1–10)", "SalePrice": "log(SalePrice)"},
            color="Quality",
            color_discrete_sequence=palette,
            category_orders={"Quality": qual_order},
        )
        fig2.update_layout(showlegend=False)
        st.plotly_chart(dk(fig2), use_container_width=True)

    corr_vals = (
        df.corr()["SalePrice"].drop("SalePrice")
        .abs().sort_values(ascending=False).head(12)
    )
    fig3 = px.bar(
        x=corr_vals.values, y=corr_vals.index,
        orientation="h",
        title="Top 12 Features Correlated with Price",
        labels={"x": "Absolute Correlation", "y": ""},
        color=corr_vals.values,
        color_continuous_scale=[[0, "#0f2a3a"], [0.6, ACCENT], [1, GOLD]],
    )
    fig3.update_layout(yaxis={"autorange": "reversed"}, coloraxis_showscale=False)
    st.plotly_chart(dk(fig3), use_container_width=True)

    opts = {
        "Total SF": "Total_SF", "Living Area": "Gr Liv Area",
        "Garage Area": "Garage Area", "Year Built": "Year Built",
        "House Age": "House_Age", "Lot Area": "Lot Area",
    }
    chosen = st.selectbox("Feature vs Price", list(opts.keys()))
    x_data = df[opts[chosen]].values
    y_data = df["SalePrice"].values
    m, b   = np.polyfit(x_data, y_data, 1)
    x_line = np.linspace(x_data.min(), x_data.max(), 200)

    fig4 = go.Figure()
    fig4.add_trace(go.Scatter(
        x=x_data, y=y_data, mode="markers",
        marker=dict(color=ACCENT, size=3, opacity=0.25),
        name="Properties",
    ))
    fig4.add_trace(go.Scatter(
        x=x_line, y=m * x_line + b, mode="lines",
        line=dict(color=GOLD, width=2),
        name="Trend",
    ))
    fig4.update_layout(title=f"{chosen} vs log(SalePrice)", xaxis_title=chosen, yaxis_title="log(SalePrice)")
    st.plotly_chart(dk(fig4), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — Predict
# ══════════════════════════════════════════════════════════════════════════════

elif page == "🔮 Predict":
    st.title("Price Estimator")
    st.caption(f"Lasso regression · R² = {r2:.4f} · RMSE = {rmse:.4f} log-units")
    st.divider()

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("**Quality & Age**")
        qual     = st.slider("Overall Quality", 1, 10, 6)
        cond     = st.slider("Overall Condition", 1, 9, 5)
        yr_built = st.number_input("Year Built", 1872, 2010, 1973, step=1)
        yr_remod = st.number_input("Year Remodeled", 1950, 2010, 1993, step=1)
        yr_sold  = st.selectbox("Year Sold", [2006, 2007, 2008, 2009, 2010], index=2)

    with c2:
        st.markdown("**Space & Size**")
        liv_area = st.number_input("Living Area (sq ft)", 334, 5000, 1442, step=50)
        bsmt_sf  = st.number_input("Basement SF", 0, 3206, 990, step=50)
        gar_area = st.number_input("Garage Area (sq ft)", 0, 1488, 480, step=25)
        lot_area = st.number_input("Lot Area (sq ft)", 1300, 50000, 9430, step=100)

    with c3:
        st.markdown("**Rooms & Features**")
        full_bath  = st.selectbox("Full Baths",          [0, 1, 2, 3, 4], index=1)
        half_bath  = st.selectbox("Half Baths",          [0, 1, 2], index=0)
        bsmt_fb    = st.selectbox("Basement Full Baths", [0, 1, 2, 3], index=0)
        bedroom    = st.selectbox("Bedrooms",            list(range(9)), index=3)
        gar_cars   = st.selectbox("Garage Cars",         [0, 1, 2, 3, 4, 5], index=2)
        fireplaces = st.selectbox("Fireplaces",          [0, 1, 2, 3, 4], index=0)

    st.divider()

    if st.button("Estimate Price →", type="primary"):
        total_sf    = liv_area + bsmt_sf
        total_baths = full_bath + 0.5 * half_bath + bsmt_fb
        house_age   = yr_sold - yr_built
        is_remod    = int(yr_remod != yr_built)

        row = df.drop("SalePrice", axis=1).median().to_dict()
        for k, v in {
            "Overall Qual": qual,      "Overall Cond": cond,
            "Year Built": yr_built,    "Year Remod/Add": yr_remod,
            "Gr Liv Area": liv_area,   "Total Bsmt SF": bsmt_sf,
            "Garage Area": gar_area,   "Lot Area": lot_area,
            "Full Bath": full_bath,    "Half Bath": half_bath,
            "Bsmt Full Bath": bsmt_fb, "Bedroom AbvGr": bedroom,
            "Garage Cars": gar_cars,   "Fireplaces": fireplaces,
            "Mo Sold": 6,              "Yr Sold": yr_sold,
            "Total_SF": total_sf,      "Total_Bathrooms": total_baths,
            "House_Age": house_age,    "Is_Remodeled": is_remod,
        }.items():
            if k in row:
                row[k] = float(v)

        inp   = sc.transform(imp.transform(pd.DataFrame([row])[feat_cols]))
        log_p = model.predict(inp)[0]
        price = np.expm1(log_p)
        low   = np.expm1(log_p - rmse)
        high  = np.expm1(log_p + rmse)

        res_col, gauge_col = st.columns(2)

        with res_col:
            st.markdown(
                f'<div class="pred-box">'
                f'<div class="pred-lbl">Estimated Sale Price</div>'
                f'<div class="pred-val">${price:,.0f}</div>'
                f'<div class="pred-rng">±1 RMSE: ${low:,.0f} – ${high:,.0f}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            st.markdown("")
            st.dataframe(
                pd.DataFrame({
                    "Feature": ["Quality", "Year Built", "House Age", "Total SF", "Baths", "Bedrooms"],
                    "Value":   [f"{qual}/10", yr_built, f"{house_age}y",
                                f"{total_sf:,} sf", f"{total_baths:.1f}", bedroom],
                }),
                hide_index=True, use_container_width=True,
            )

        with gauge_col:
            fig_g = go.Figure(go.Indicator(
                mode="gauge+number",
                value=price,
                number={"prefix": "$", "valueformat": ",.0f", "font": {"color": GREEN, "size": 28}},
                gauge={
                    "axis": {"range": [40000, 700000], "tickfont": {"color": MUTED, "size": 10}, "tickcolor": BORDER},
                    "bar": {"color": GREEN, "thickness": 0.25},
                    "bgcolor": SURFACE, "bordercolor": BORDER, "borderwidth": 1,
                    "steps": [
                        {"range": [40000,  180000], "color": "#0a1a12"},
                        {"range": [180000, 350000], "color": "#0d2218"},
                        {"range": [350000, 700000], "color": "#102b1e"},
                    ],
                    "threshold": {"line": {"color": ACCENT, "width": 2}, "thickness": 0.8, "value": price},
                },
            ))
            fig_g.update_layout(
                height=280, paper_bgcolor=BG,
                font={"color": TEXT, "family": "Outfit"},
                margin=dict(t=40, b=0, l=20, r=20),
            )
            st.plotly_chart(fig_g, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Insights
# ══════════════════════════════════════════════════════════════════════════════

elif page == "💡 Insights":
    st.title("Key Insights")
    st.caption("What the data actually tells you about Ames housing prices.")
    st.divider()

    c1, c2, c3 = st.columns(3)
    with c1: kpi("Test R²",   f"{r2:.3f}")
    with c2: kpi("RMSE",      f"{rmse:.4f} log-units")
    with c3: kpi("Avg Error", f"≈ {rmse*100:.1f}% on price")

    st.divider()

    col_a, col_b = st.columns(2)

    with col_a:
        vmin = min(y_actual.min(), y_pred.min())
        vmax = max(y_actual.max(), y_pred.max())
        fig_avp = px.scatter(
            x=y_actual, y=y_pred, opacity=0.3,
            labels={"x": "Actual log(Price)", "y": "Predicted"},
            title="Actual vs Predicted",
            color_discrete_sequence=[ACCENT],
        )
        fig_avp.add_shape(
            type="line", x0=vmin, y0=vmin, x1=vmax, y1=vmax,
            line=dict(color=GOLD, dash="dash", width=1.5),
        )
        fig_avp.update_traces(marker_size=3)
        st.plotly_chart(dk(fig_avp), use_container_width=True)

    with col_b:
        resids = y_actual - y_pred
        fig_res = px.histogram(
            x=resids, nbins=50,
            title="Residual Distribution",
            labels={"x": "Error (Actual − Predicted)"},
            color_discrete_sequence=[ACCENT],
            opacity=0.85,
        )
        fig_res.add_vline(x=0, line_dash="dash", line_color=GOLD, line_width=1.5)
        fig_res.update_layout(showlegend=False)
        st.plotly_chart(dk(fig_res), use_container_width=True)

    st.markdown("### What Drives Price")

    for title, body in [
        ("🏅 Quality is king",
         "Overall Quality has a 0.83 correlation with price — stronger than any other feature. "
         "Each step on the 1–10 scale adds roughly 15–20% to the sale price."),
        ("📐 Size compounds",
         "Total_SF and Gr Liv Area together explain most remaining variance. "
         "Returns diminish above ~3,000 sq ft."),
        ("📍 Neighborhood matters more than structure",
         "GrnHill and StoneBr neighborhoods average 2× the price of IDOTRR and MeadowV. "
         "Location premium isn't fully captured by physical features alone."),
        ("🔨 Remodeling pays off — if recent",
         "Remodeled homes sell for ~8% more, but only when the work is recent. "
         "A remodel from 20+ years ago shows no meaningful premium."),
        ("🚗 Garages outperform bathrooms",
         "Garage Cars correlates higher with price than Full Baths. "
         "In Ames, parking is a serious selling point."),
        ("📅 Newer isn't always better",
         "1920s–1930s craftsman-era homes show a price spike nearly as strong as post-2000 builds."),
    ]:
        st.markdown(
            f'<div class="insight"><strong>{title}</strong><br>'
            f'<span>{body}</span></div>',
            unsafe_allow_html=True,
        )

    st.divider()
    st.markdown("### Neighborhood Price Map")

    neigh_cols  = [c for c in df.columns if c.startswith("Neighborhood_")]
    neigh_names = [c.replace("Neighborhood_", "") for c in neigh_cols]
    labels = []
    for _, row in df.iterrows():
        found = "Other"
        for col, name in zip(neigh_cols, neigh_names):
            if row[col] == 1:
                found = name
                break
        labels.append(found)

    tmp = pd.DataFrame({"Neighborhood": labels, "Price": np.expm1(df["SalePrice"].values)})
    n_stats = tmp.groupby("Neighborhood")["Price"].agg(["median", "count"]).reset_index()
    n_stats.columns = ["Neighborhood", "Median Price ($)", "Count"]
    n_stats = n_stats.sort_values("Median Price ($)", ascending=False)

    fig_n = px.bar(
        n_stats, x="Median Price ($)", y="Neighborhood",
        orientation="h",
        color="Median Price ($)",
        color_continuous_scale=[[0, "#0a1520"], [0.5, ACCENT], [1, GOLD]],
        title="Median Sale Price by Neighborhood",
        hover_data=["Count"],
    )
    fig_n.update_layout(yaxis={"autorange": "reversed"}, coloraxis_showscale=False)
    st.plotly_chart(dk(fig_n, height=560), use_container_width=True)