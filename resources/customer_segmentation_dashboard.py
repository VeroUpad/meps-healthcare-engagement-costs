import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# THEME / COLOR SYSTEM
# ============================================================
# One color per segment, reused everywhere (KPIs, charts, badges)
# so a segment always looks the same no matter which page you're on.

SEGMENT_COLORS = {
    "Satisfied Lower-Value": "#2CB1BC",     # teal
    "High-Value": "#6C5CE7",                # indigo
    "Dissatisfied Lower-Value": "#E8615A",  # coral red
}

SEGMENT_ICONS = {
    "Satisfied Lower-Value": "🙂",
    "High-Value": "💎",
    "Dissatisfied Lower-Value": "⚠️",
}

CLUSTER_NAMES = {
    0: "Satisfied Lower-Value",
    1: "High-Value",
    2: "Dissatisfied Lower-Value"
}

PLOTLY_TEMPLATE = "plotly_dark"
FONT_FAMILY = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"

APP_BG = "#0F1024"
CARD_BG = "#1B1C36"
CARD_BORDER = "rgba(255, 255, 255, 0.08)"
TEXT_MAIN = "#F5F5FA"
TEXT_MUTED = "rgba(245, 245, 250, 0.65)"


# ============================================================
# GLOBAL CSS
# ============================================================

st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"], .stApp {{
        font-family: {FONT_FAMILY};
        color: {TEXT_MAIN} !important;
    }}

    .stApp {{
        background: {APP_BG};
    }}

    #MainMenu {{visibility: hidden;}}
    footer {{visibility: hidden;}}
    header[data-testid="stHeader"] {{
        background: transparent;
    }}

    .block-container {{
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1250px;
    }}

    h1, h2, h3, h4, h5, h6, p, span, label, div {{
        color: {TEXT_MAIN};
    }}

    /* ---- Hero header ---- */
    .hero {{
        background: linear-gradient(120deg, #6C5CE7 0%, #2CB1BC 100%);
        border-radius: 18px;
        padding: 2rem 2.25rem;
        color: {TEXT_MAIN};
        margin-bottom: 1.75rem;
        box-shadow: 0 10px 30px -12px rgba(108, 92, 231, 0.55);
    }}
    .hero h1 {{
        margin: 0 0 0.35rem 0;
        font-size: 1.9rem;
        font-weight: 800;
        color: {TEXT_MAIN} !important;
    }}
    .hero p {{
        margin: 0;
        font-size: 0.98rem;
        opacity: 0.92;
        max-width: 720px;
        color: {TEXT_MAIN} !important;
    }}

    /* ---- KPI cards ---- */
    .kpi-card {{
        background: {CARD_BG};
        border: 1px solid {CARD_BORDER};
        border-radius: 14px;
        padding: 1.1rem 1.25rem;
        height: 100%;
    }}
    .kpi-label {{
        font-size: 0.78rem;
        font-weight: 600;
        color: {TEXT_MUTED} !important;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.35rem;
    }}
    .kpi-value {{
        font-size: 1.55rem;
        font-weight: 800;
        color: {TEXT_MAIN} !important;
        line-height: 1.1;
    }}
    .kpi-icon {{
        font-size: 1.3rem;
        margin-bottom: 0.4rem;
    }}

    /* ---- Section headers ---- */
    .section-title {{
        font-size: 1.15rem;
        font-weight: 700;
        color: {TEXT_MAIN} !important;
        margin: 0.25rem 0 0.9rem 0;
    }}

    /* ---- Segment badge pills ---- */
    .segment-pill {{
        display: inline-block;
        padding: 0.2rem 0.7rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        color: {TEXT_MAIN} !important;
    }}

    /* ---- Insight cards ---- */
    .insight-card {{
        background: {CARD_BG};
        border: 1px solid {CARD_BORDER};
        border-radius: 14px;
        padding: 1.15rem 1.3rem;
        border-left: 6px solid var(--accent);
        margin-bottom: 1rem;
    }}
    .insight-title {{
        font-weight: 700;
        font-size: 1.02rem;
        margin-bottom: 0.4rem;
        color: {TEXT_MAIN} !important;
    }}
    .insight-body {{
        color: {TEXT_MUTED} !important;
        font-size: 0.92rem;
        line-height: 1.5;
    }}

    /* ---- Prediction result card ---- */
    .result-card {{
        border-radius: 16px;
        padding: 1.5rem 1.75rem;
        color: {TEXT_MAIN};
        margin-top: 0.5rem;
    }}
    .result-label {{
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        opacity: 0.9;
        font-weight: 600;
        color: {TEXT_MAIN} !important;
    }}
    .result-value {{
        font-size: 1.7rem;
        font-weight: 800;
        margin-top: 0.2rem;
        color: {TEXT_MAIN} !important;
    }}

    /* ---- Sidebar ---- */
    section[data-testid="stSidebar"] {{
        background: #14152B;
    }}
    section[data-testid="stSidebar"] * {{
        color: {TEXT_MAIN} !important;
    }}
    .sidebar-brand {{
        display: flex;
        align-items: center;
        gap: 0.6rem;
        padding: 0.4rem 0 1.1rem 0;
        border-bottom: 1px solid rgba(255,255,255,0.12);
        margin-bottom: 1rem;
    }}
    .sidebar-brand-title {{
        font-weight: 800;
        font-size: 1.05rem;
        line-height: 1.15;
    }}
    .sidebar-brand-sub {{
        font-size: 0.72rem;
        opacity: 0.65;
    }}

    div[data-testid="stMetricValue"], div[data-testid="stMetricLabel"] {{
        color: {TEXT_MAIN} !important;
        font-weight: 800;
    }}

    /* ---- Inputs / widgets: no white backgrounds ---- */
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div,
    input, textarea,
    .stNumberInput input,
    .stTextInput input {{
        background-color: {CARD_BG} !important;
        color: {TEXT_MAIN} !important;
        border-color: {CARD_BORDER} !important;
    }}
    div[data-baseweb="popover"] ul, div[data-baseweb="menu"] {{
        background-color: {CARD_BG} !important;
        color: {TEXT_MAIN} !important;
    }}

    /* ---- Buttons ---- */
    .stButton > button {{
        background-color: #6C5CE7;
        color: {TEXT_MAIN} !important;
        border: none;
    }}
    .stButton > button:hover {{
        background-color: #5b4bd6;
        color: {TEXT_MAIN} !important;
    }}

    /* ---- Bordered containers ---- */
    div[data-testid="stVerticalBlockBorderWrapper"] {{
        background: {CARD_BG};
        border-color: {CARD_BORDER} !important;
        border-radius: 14px;
    }}

    /* ---- Dataframes / tables ---- */
    div[data-testid="stDataFrame"], div[data-testid="stTable"] {{
        background: {CARD_BG};
        border-radius: 10px;
    }}
    div[data-testid="stDataFrame"] * {{
        color: {TEXT_MAIN} !important;
    }}

    /* ---- Alerts (info/warning/success) ---- */
    div[data-testid="stAlert"] {{
        background: {CARD_BG} !important;
        color: {TEXT_MAIN} !important;
        border: 1px solid {CARD_BORDER};
    }}
    div[data-testid="stAlert"] * {{
        color: {TEXT_MAIN} !important;
    }}

    /* ---- Tabs ---- */
    button[data-baseweb="tab"] {{
        color: {TEXT_MUTED} !important;
        background: transparent;
    }}
    button[data-baseweb="tab"][aria-selected="true"] {{
        color: {TEXT_MAIN} !important;
    }}
    div[data-baseweb="tab-highlight"] {{
        background-color: #6C5CE7 !important;
    }}
    div[data-baseweb="tab-border"] {{
        background-color: {CARD_BORDER} !important;
    }}

    hr {{
        margin: 1.4rem 0;
        border-color: {CARD_BORDER};
    }}
</style>
""", unsafe_allow_html=True)


# ============================================================
# HELPERS
# ============================================================

def kpi_card(icon, label, value):
    st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-icon">{icon}</div>
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
        </div>
    """, unsafe_allow_html=True)


def segment_pill(segment):
    color = SEGMENT_COLORS.get(segment, "#6b7280")
    icon = SEGMENT_ICONS.get(segment, "")
    return f'<span class="segment-pill" style="background:{color}">{icon} {segment}</span>'


def style_fig(fig, height=420, y_title=None):
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        font=dict(family=FONT_FAMILY, size=13, color=TEXT_MAIN),
        title_font=dict(color=TEXT_MAIN),
        legend=dict(font=dict(color=TEXT_MAIN)),
        height=height,
        margin=dict(l=20, r=20, t=60, b=20),
        title_x=0.02,
        showlegend=False,
        xaxis_title=None,
        yaxis_title=y_title,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(showgrid=False, zeroline=False, color=TEXT_MAIN)
    fig.update_yaxes(showgrid=False, zeroline=False, color=TEXT_MAIN)
    return fig


# ============================================================
# LOAD DATA AND MODELS
# ============================================================

@st.cache_data
def load_data():
    return pd.read_csv("customer_segments.csv")


@st.cache_resource
def load_models():
    preprocessor = joblib.load("models/preprocessor.pkl")
    pca = joblib.load("models/pca.pkl")
    kmeans = joblib.load("models/kmeans.pkl")
    return preprocessor, pca, kmeans


df = load_data()
preprocessor, pca, kmeans = load_models()


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:
    st.markdown("""
        <div class="sidebar-brand">
            <div style="font-size:1.6rem;">👥</div>
            <div>
                <div class="sidebar-brand-title">Segmentation</div>
                <div class="sidebar-brand-sub">Customer Analytics</div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigate",
        [
            "📊  Overview",
            "👥  Customer Segments",
            "📈  Cluster Analysis",
            "🔮  Customer Predictor"
        ],
        label_visibility="collapsed"
    )
    page = page.split("  ", 1)[1]

    st.markdown("<hr style='opacity:0.15;'>", unsafe_allow_html=True)
    st.caption(f"📁 {len(df):,} customers loaded")
    st.caption("Model: KMeans + PCA")


# ============================================================
# HERO HEADER
# ============================================================

st.markdown("""
    <div class="hero">
        <h1>👥 Customer Segmentation Dashboard</h1>
        <p>
            Segments built with <b>KMeans clustering</b> over demographic,
            financial, behavioral, and satisfaction data — explore the
            segments below or predict where a new customer falls.
        </p>
    </div>
""", unsafe_allow_html=True)


# ============================================================
# OVERVIEW PAGE
# ============================================================

if page == "Overview":

    total_customers = len(df)
    total_segments = df["cluster"].nunique()
    avg_income = df["income"].mean()
    avg_purchase = df["purchase_amount"].mean()
    avg_satisfaction = df["satisfaction_score"].mean()

    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        kpi_card("👤", "Total Customers", f"{total_customers:,}")
    with col2:
        kpi_card("🧩", "Segments", f"{total_segments}")
    with col3:
        kpi_card("💰", "Avg Income", f"{avg_income:,.0f}")
    with col4:
        kpi_card("🛒", "Avg Purchase", f"{avg_purchase:,.0f}")
    with col5:
        kpi_card("⭐", "Avg Satisfaction", f"{avg_satisfaction:.2f}")

    st.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)

    cluster_counts = (
        df["cluster"].value_counts().sort_index().reset_index()
    )
    cluster_counts.columns = ["cluster", "customers"]
    cluster_counts["segment"] = cluster_counts["cluster"].map(CLUSTER_NAMES)
    cluster_counts["percentage"] = cluster_counts["customers"] / total_customers * 100

    left, right = st.columns([1.4, 1])

    with left:
        st.markdown('<div class="section-title">Customer Distribution by Segment</div>', unsafe_allow_html=True)
        fig = px.bar(
            cluster_counts,
            x="segment",
            y="customers",
            text="customers",
            color="segment",
            color_discrete_map=SEGMENT_COLORS,
            labels={"segment": "Customer Segment", "customers": "Customers"},
        )
        fig.update_traces(
            texttemplate="%{text:,}",
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Customers: %{y:,}<extra></extra>",
            marker_line_width=0,
        )
        st.plotly_chart(style_fig(fig, y_title="Number of Customers"), use_container_width=True)

    with right:
        st.markdown('<div class="section-title">Segment Breakdown</div>', unsafe_allow_html=True)
        fig_pie = px.pie(
            cluster_counts,
            names="segment",
            values="customers",
            color="segment",
            color_discrete_map=SEGMENT_COLORS,
            hole=0.55,
        )
        fig_pie.update_traces(
            textinfo="percent",
            hovertemplate="<b>%{label}</b><br>%{value:,} customers<extra></extra>"
        )
        fig_pie.update_layout(
            template=PLOTLY_TEMPLATE,
            font=dict(family=FONT_FAMILY, size=13, color=TEXT_MAIN),
            height=420,
            margin=dict(l=10, r=10, t=20, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=-0.15, font=dict(color=TEXT_MAIN)),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    st.markdown('<div class="section-title">Segment Table</div>', unsafe_allow_html=True)
    st.dataframe(
        cluster_counts[["cluster", "segment", "customers", "percentage"]]
        .style.format({"percentage": "{:.2f}%"})
        .set_properties(**{"background-color": CARD_BG, "color": TEXT_MAIN}),
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# CUSTOMER SEGMENTS PAGE
# ============================================================

elif page == "Customer Segments":

    st.markdown('<div class="section-title">Browse Customers</div>', unsafe_allow_html=True)

    fcol1, fcol2 = st.columns([1, 2])
    with fcol1:
        selected_segment = st.selectbox(
            "Segment",
            ["All"] + list(SEGMENT_COLORS.keys())
        )

    if selected_segment == "All":
        filtered_df = df.copy()
    else:
        filtered_df = df[df["segment"] == selected_segment]

    with fcol2:
        st.markdown("<div style='padding-top:1.85rem'>" + segment_pill(selected_segment if selected_segment != "All" else "All customers").replace(
            f'style="background:{SEGMENT_COLORS.get(selected_segment, "#6b7280")}"',
            f'style="background:{SEGMENT_COLORS.get(selected_segment, "#6b7280")}"'
        ) + f" &nbsp; <b>{len(filtered_df):,}</b> customers</div>", unsafe_allow_html=True)

    st.dataframe(
        filtered_df,
        use_container_width=True,
        height=520,
        hide_index=True
    )


# ============================================================
# CLUSTER ANALYSIS PAGE
# ============================================================

elif page == "Cluster Analysis":

    profile = (
        df.groupby(["cluster", "segment"])
        .agg(
            customers=("id", "count"),
            avg_age=("age", "mean"),
            avg_income=("income", "mean"),
            avg_purchase=("purchase_amount", "mean"),
            avg_satisfaction=("satisfaction_score", "mean")
        )
        .reset_index()
    )
    profile["customer_percentage"] = profile["customers"] / len(df) * 100

    st.markdown('<div class="section-title">Cluster Profile</div>', unsafe_allow_html=True)
    st.dataframe(
        profile.style.format({
            "avg_age": "{:.2f}",
            "avg_income": "{:,.2f}",
            "avg_purchase": "{:,.2f}",
            "avg_satisfaction": "{:.2f}",
            "customer_percentage": "{:.2f}%"
        }).set_properties(**{"background-color": CARD_BG, "color": TEXT_MAIN}),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    st.markdown('<div class="section-title">Metrics by Segment</div>', unsafe_allow_html=True)

    tab_income, tab_purchase, tab_satisfaction = st.tabs(
        ["💰 Average Income", "🛒 Average Purchase", "⭐ Average Satisfaction"]
    )

    with tab_income:
        fig_income = px.bar(
            profile, x="segment", y="avg_income", text="avg_income",
            color="segment", color_discrete_map=SEGMENT_COLORS,
            labels={"segment": "Customer Segment", "avg_income": "Average Income"},
        )
        fig_income.update_traces(
            texttemplate="%{text:,.0f}", textposition="outside",
            hovertemplate="<b>%{x}</b><br>Average Income: %{y:,.0f}<extra></extra>",
            marker_line_width=0
        )
        st.plotly_chart(style_fig(fig_income, y_title="Average Income"), use_container_width=True)

    with tab_purchase:
        fig_purchase = px.bar(
            profile, x="segment", y="avg_purchase", text="avg_purchase",
            color="segment", color_discrete_map=SEGMENT_COLORS,
            labels={"segment": "Customer Segment", "avg_purchase": "Average Purchase Amount"},
        )
        fig_purchase.update_traces(
            texttemplate="%{text:,.0f}", textposition="outside",
            hovertemplate="<b>%{x}</b><br>Average Purchase: %{y:,.0f}<extra></extra>",
            marker_line_width=0
        )
        st.plotly_chart(style_fig(fig_purchase, y_title="Average Purchase Amount"), use_container_width=True)

    with tab_satisfaction:
        fig_satisfaction = px.bar(
            profile, x="segment", y="avg_satisfaction", text="avg_satisfaction",
            color="segment", color_discrete_map=SEGMENT_COLORS,
            labels={"segment": "Customer Segment", "avg_satisfaction": "Satisfaction Score"},
        )
        fig_satisfaction.update_traces(
            texttemplate="%{text:.2f}", textposition="outside",
            hovertemplate="<b>%{x}</b><br>Satisfaction: %{y:.2f}<extra></extra>",
            marker_line_width=0
        )
        st.plotly_chart(style_fig(fig_satisfaction, y_title="Satisfaction Score"), use_container_width=True)

    st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)
    st.markdown('<div class="section-title">💡 Business Interpretation</div>', unsafe_allow_html=True)

    insights = [
        (
            "Satisfied Lower-Value",
            "These customers have relatively lower purchase values but comparatively "
            "high satisfaction. The main opportunity is increasing customer value "
            "through cross-selling, upselling, bundles, and personalized recommendations."
        ),
        (
            "High-Value",
            "These customers have substantially higher income and purchase amounts. "
            "Retention, loyalty benefits, personalization, and customer experience "
            "should be important considerations."
        ),
        (
            "Dissatisfied Lower-Value",
            "These customers have relatively lower purchase values and the lowest "
            "satisfaction. Customer feedback and service recovery should be considered "
            "before focusing heavily on increasing their spending."
        ),
    ]

    for segment, text in insights:
        color = SEGMENT_COLORS[segment]
        icon = SEGMENT_ICONS[segment]
        st.markdown(f"""
            <div class="insight-card" style="--accent: {color};">
                <div class="insight-title">{icon} {segment} Customers</div>
                <div class="insight-body">{text}</div>
            </div>
        """, unsafe_allow_html=True)


# ============================================================
# CUSTOMER PREDICTOR PAGE
# ============================================================

elif page == "Customer Predictor":

    st.markdown(
        '<div class="section-title">🔮 Predict a Customer\'s Segment</div>',
        unsafe_allow_html=True
    )
    st.caption("Enter customer details and the KMeans model will assign a segment.")

    with st.container(border=True):
        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input("Age", min_value=1, max_value=100, value=30)
            gender = st.selectbox("Gender", sorted(df["gender"].unique()))
            income = st.number_input("Income", min_value=0, value=int(df["income"].median()), step=1000)
            education = st.selectbox("Education", sorted(df["education"].unique()))
            region = st.selectbox("Region", sorted(df["region"].unique()))
            loyalty_status = st.selectbox("Loyalty Status", sorted(df["loyalty_status"].unique()))

        with col2:
            purchase_frequency = st.selectbox("Purchase Frequency", sorted(df["purchase_frequency"].unique()))
            purchase_amount = st.number_input("Purchase Amount", min_value=0, value=int(df["purchase_amount"].median()), step=100)
            product_category = st.selectbox("Product Category", sorted(df["product_category"].unique()))
            promotion_usage = st.selectbox(
                "Promotion Usage", [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )
            satisfaction_score = st.number_input("Satisfaction Score", min_value=0, value=int(df["satisfaction_score"].median()), step=1)

        predict_clicked = st.button("Predict Customer Segment", type="primary", use_container_width=True)

    if predict_clicked:

        input_data = pd.DataFrame({
            "age": [age],
            "income": [income],
            "gender": [gender],
            "education": [education],
            "region": [region],
            "loyalty_status": [loyalty_status],
            "purchase_frequency": [purchase_frequency],
            "purchase_amount": [purchase_amount],
            "product_category": [product_category],
            "promotion_usage": [promotion_usage],
            "satisfaction_score": [satisfaction_score]
        })

        input_processed = preprocessor.transform(input_data)
        input_pca = pca.transform(input_processed)
        predicted_cluster = kmeans.predict(input_pca)[0]
        predicted_segment = CLUSTER_NAMES[predicted_cluster]
        color = SEGMENT_COLORS[predicted_segment]
        icon = SEGMENT_ICONS[predicted_segment]

        st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

        rcol1, rcol2 = st.columns([2, 1])
        with rcol1:
            st.markdown(f"""
                <div class="result-card" style="background:{color};">
                    <div class="result-label">Predicted Segment</div>
                    <div class="result-value">{icon} {predicted_segment}</div>
                </div>
            """, unsafe_allow_html=True)
        with rcol2:
            kpi_card("🧩", "Cluster ID", str(predicted_cluster))

        st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

        recommendations = {
            0: ("info", "Focus on cross-selling, upselling, product bundles, and personalized "
                         "recommendations while maintaining the customer's existing satisfaction."),
            1: ("info", "Focus on retention, loyalty benefits, personalized experiences, and "
                         "monitoring customer satisfaction."),
            2: ("warning", "Focus on understanding dissatisfaction, collecting customer feedback, "
                            "and improving the customer experience before aggressively pursuing upselling."),
        }
        box_type, message = recommendations[predicted_cluster]
        st.markdown("**Recommended Strategy**")
        if box_type == "info":
            st.info(message)
        else:
            st.warning(message)