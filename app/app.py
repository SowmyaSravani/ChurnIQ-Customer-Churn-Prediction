import streamlit as st
import pandas as pd
import numpy as np
import joblib
import seaborn as sns
import shap
import matplotlib.pyplot as plt
import textwrap

from pathlib import Path

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="ChurnIQ | Customer Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "churn_model.pkl"
SHAP_PATH = BASE_DIR / "models" / "shap_explainer.pkl"
ROC_PATH = BASE_DIR / "reports" / "roc_curve_data.npz"

# =========================================================
# MODEL LOADING
# =========================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_resource
def load_explainer():
    return joblib.load(SHAP_PATH)


try:
    model = load_model()
    explainer = load_explainer()
    model_loaded = True
    model_error = None
except Exception as exc:
    model_loaded = False
    model_error = str(exc)

# =========================================================
# HTML HELPER
# =========================================================

def render_html(content):
    st.markdown(
        textwrap.dedent(content).strip(),
        unsafe_allow_html=True
    )

# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

:root {
    --bg: #080b14;
    --sidebar: #0c1120;
    --surface: #111827;
    --border: rgba(148,163,184,.15);
    --text: #f4f6fc;
    --muted: #98a5bb;
    --purple: #a78bfa;
    --green: #34d399;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background:
        radial-gradient(
            ellipse at 78% 0%,
            rgba(109,40,217,.10),
            transparent 32%
        ),
        var(--bg);
    color: var(--text);
}

[data-testid="stHeader"] {
    background: rgba(8,11,20,.88);
}

.block-container {
    max-width: 1500px;
    padding-top: 2.1rem;
    padding-bottom: 3rem;
}

h1, h2, h3, h4 {
    color: var(--text) !important;
    font-family: 'Manrope', sans-serif !important;
}

p, label {
    color: var(--muted);
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #0d1424,
        #0a101d
    );
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.5rem;
}

.brand-wrap {
    padding: 8px 8px 26px;
}

.brand {
    color: #c4b5fd;
    font: 800 27px 'Manrope', sans-serif;
    letter-spacing: -1.3px;
}

.brand-mark {
    color: #a78bfa;
}

.brand-subtitle {
    color: #75839b;
    font-size: 9px;
    letter-spacing: 2.3px;
    margin-top: 5px;
}

.sidebar-label {
    color: #66758d;
    font-size: 9px;
    font-weight: 700;
    letter-spacing: 2px;
    margin: 18px 0 10px 7px;
}

[data-testid="stSidebar"] [role="radiogroup"] {
    gap: 6px;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 10px;
    padding: 9px 11px;
}

[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: rgba(167,139,250,.08);
}

[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background: rgba(139,92,246,.18);
    border: 1px solid rgba(167,139,250,.25);
}

[data-testid="stSidebar"] [role="radiogroup"] label p {
    color: #cbd5e1 !important;
    font-size: 13px;
    font-weight: 600;
}

[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {
    display: none;
}

.status-card {
    margin: 25px 4px 0;
    padding: 16px;
    border: 1px solid var(--border);
    border-radius: 13px;
    background: rgba(17,24,39,.78);
}

.status-heading {
    color: #72819a;
    font-size: 9px;
    font-weight: 700;
    letter-spacing: 1.8px;
    margin-bottom: 12px;
}

.status-live {
    color: var(--green);
    font-size: 12px;
    font-weight: 700;
}

.status-sub {
    color: #718099;
    font-size: 10px;
    margin-top: 6px;
}

/* HERO */

.hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(
        115deg,
        #171d32,
        #121a2b 58%,
        #21183b
    );
    border: 1px solid rgba(167,139,250,.20);
    border-radius: 19px;
    padding: 32px 36px;
    margin-bottom: 27px;
    box-shadow: 0 18px 50px rgba(0,0,0,.16);
}

.hero-eyebrow,
.section-eyebrow {
    color: #b7a2ff;
    font-size: 9px;
    font-weight: 800;
    letter-spacing: 2.1px;
    text-transform: uppercase;
}

.hero-title {
    color: #fff;
    font: 800 clamp(27px,3vw,36px) 'Manrope', sans-serif;
    letter-spacing: -1.5px;
    margin: 12px 0 8px;
}

.hero-copy {
    color: #aab6ca;
    font-size: 13px;
    line-height: 1.75;
    max-width: 760px;
}

.section-eyebrow {
    margin: 4px 0 12px;
}

/* METRIC CARDS */

.metric-card {
    height: 100%;
    min-height: 132px;
    padding: 19px 20px;
    border: 1px solid var(--border);
    border-radius: 15px;
    background: linear-gradient(
        145deg,
        #161f31,
        #0f1726
    );
    box-shadow: 0 8px 24px rgba(0,0,0,.12);
}

.metric-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
}

.metric-name {
    color: #91a0b8;
    font-size: 9px;
    font-weight: 800;
    letter-spacing: 1.35px;
}

.metric-icon {
    color: #b9a6ff;
    font-size: 15px;
    background: rgba(139,92,246,.13);
    border-radius: 8px;
    padding: 5px 8px;
}

.metric-value {
    color: #f7f7ff;
    font: 800 27px 'Manrope', sans-serif;
    margin-top: 13px;
}

.metric-caption {
    color: #7f8da5;
    font-size: 10px;
    margin-top: 4px;
}

/* PANELS */

.panel {
    border: 1px solid var(--border);
    border-radius: 15px;
    background: linear-gradient(
        145deg,
        #131c2c,
        #0f1726
    );
    padding: 21px 22px;
    margin-bottom: 15px;
}

.panel-title {
    color: #f1f3fa;
    font: 700 14px 'Manrope', sans-serif;
    margin-bottom: 8px;
}

.panel-copy {
    color: #91a0b7;
    font-size: 12px;
    line-height: 1.75;
}

.step-row {
    display: flex;
    gap: 12px;
    align-items: flex-start;
    margin: 15px 0;
}

.step-number {
    color: #c4b5fd;
    background: rgba(139,92,246,.14);
    border: 1px solid rgba(167,139,250,.18);
    border-radius: 8px;
    padding: 5px 8px;
    font-size: 10px;
    font-weight: 800;
}

.step-title {
    color: #e8e7f5;
    font-size: 12px;
    font-weight: 700;
}

.step-copy {
    color: #8796ad;
    font-size: 11px;
    margin-top: 3px;
    line-height: 1.5;
}

.footer {
    color: #66758d;
    font-size: 10px;
    text-align: center;
    padding: 26px 0 8px;
}

/* INPUTS */

.stButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(100deg,#7c3aed,#8b5cf6);
    color: white !important;
    border: 1px solid rgba(196,181,253,.35);
    border-radius: 10px;
    min-height: 43px;
    font-weight: 700;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #6d28d9;
    border-color: #c4b5fd;
}

.stTextInput input,
.stNumberInput input,
[data-baseweb="select"] > div {
    background: #111a2a !important;
    color: #eef2ff !important;
    border-color: #334155 !important;
    border-radius: 9px !important;
}

[data-testid="stMetric"] {
    background: #141d2d;
    border: 1px solid var(--border);
    border-radius: 13px;
    padding: 15px 17px;
}

[data-testid="stMetricLabel"] {
    color: #9aa8bd !important;
}

[data-testid="stMetricValue"] {
    color: #d7ccff !important;
}

[data-testid="stExpander"] {
    border: 1px solid var(--border);
    border-radius: 12px;
    background: rgba(17,24,39,.65);
}

hr {
    border-color: var(--border);
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# REUSABLE UI FUNCTIONS
# =========================================================

def render_hero(label, title, description):
    render_html(f"""
        <section class="hero">
            <div class="hero-eyebrow">{label}</div>
            <div class="hero-title">{title}</div>
            <div class="hero-copy">{description}</div>
        </section>
    """)


def render_metric(title, value, caption, icon="✦"):
    render_html(f"""
        <div class="metric-card">
            <div class="metric-top">
                <div class="metric-name">{title}</div>
                <div class="metric-icon">{icon}</div>
            </div>
            <div class="metric-value">{value}</div>
            <div class="metric-caption">{caption}</div>
        </div>
    """)


def render_panel(title, description):
    render_html(f"""
        <div class="panel">
            <div class="panel-title">{title}</div>
            <div class="panel-copy">{description}</div>
        </div>
    """)


def render_step(number, title, description):
    render_html(f"""
        <div class="step-row">
            <div class="step-number">{number}</div>
            <div>
                <div class="step-title">{title}</div>
                <div class="step-copy">{description}</div>
            </div>
        </div>
    """)


def render_footer():
    render_html("""
        <div class="footer">
            CHURNIQ · TURNING CUSTOMER DATA INTO ACTIONABLE INSIGHTS
        </div>
    """)


def get_retention_recommendations(data):
    recommendations = []

    if data["Contract"].iloc[0] == "Month-to-month":
        recommendations.append(
            "Offer an incentive to move the customer to a longer-term contract."
        )

    if data["tenure"].iloc[0] <= 12:
        recommendations.append(
            "Provide onboarding assistance and early-stage customer engagement."
        )

    if (
        data["InternetService"].iloc[0] != "No"
        and data["OnlineSecurity"].iloc[0] == "No"
    ):
        recommendations.append(
            "Offer an online security package or a free security trial."
        )

    if (
        data["InternetService"].iloc[0] != "No"
        and data["TechSupport"].iloc[0] == "No"
    ):
        recommendations.append(
            "Promote a technical support plan to improve customer experience."
        )

    if data["MonthlyCharges"].iloc[0] > 80:
        recommendations.append(
            "Review pricing and offer a suitable plan or loyalty discount."
        )

    if data["PaymentMethod"].iloc[0] == "Electronic check":
        recommendations.append(
            "Encourage automatic payment methods for smoother payments."
        )

    if not recommendations:
        recommendations.append(
            "Continue regular engagement and monitor customer satisfaction."
        )

    return recommendations


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    render_html("""
        <div class="brand-wrap">
            <div class="brand">
                <span class="brand-mark">◈</span> ChurnIQ
            </div>
            <div class="brand-subtitle">
                CUSTOMER INTELLIGENCE
            </div>
        </div>
        <div class="sidebar-label">WORKSPACE</div>
    """)

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Predict Churn",
            "Model Performance",
            "About"
        ],
        label_visibility="collapsed"
    )

    status_text = "Model Loaded" if model_loaded else "Model Unavailable"
    status_color = "#34d399" if model_loaded else "#fb7185"

    render_html(f"""
        <div class="status-card">
            <div class="status-heading">SYSTEM STATUS</div>
            <div class="status-live" style="color:{status_color}">
                ● {status_text}
            </div>
            <div class="status-sub">
                Churn Prediction Engine
            </div>
        </div>
        <div style="
            margin:26px 7px 0;
            color:#64748b;
            font-size:10px;
            line-height:1.8;
        ">
            ChurnIQ · AI/ML Portfolio Project<br>
            Version 1.1
        </div>
    """)

# =========================================================
# CHECK MODEL
# =========================================================

if not model_loaded:
    st.error("Unable to load the model or SHAP explainer.")
    st.code(model_error)
    st.info(
        "Check models/churn_model.pkl and models/shap_explainer.pkl."
    )
    st.stop()
    # =========================================================
# PAGE 1: DASHBOARD
# =========================================================


if page == "Dashboard":

    # Dashboard-specific styling
    st.markdown("""
    <style>
    .dash-hero {
        position: relative;
        overflow: hidden;
        padding: 38px 38px;
        border-radius: 22px;
        background:
            radial-gradient(circle at 90% 20%,
                rgba(139,92,246,.28), transparent 30%),
            linear-gradient(120deg,#171e35,#111a2c 65%,#21173d);
        border: 1px solid rgba(167,139,250,.28);
        margin-bottom: 28px;
    }

    .dash-tag {
        color: #c4b5fd;
        font-size: 10px;
        font-weight: 800;
        letter-spacing: 2.5px;
    }

    .dash-title {
        color: #fff;
        font-size: clamp(30px,4vw,43px);
        font-weight: 800;
        letter-spacing: -1.8px;
        margin: 15px 0 10px;
        font-family: 'Manrope',sans-serif;
    }

    .dash-description {
        color: #b2bfd3;
        font-size: 13px;
        line-height: 1.8;
        max-width: 650px;
    }

    .dash-chip {
        display: inline-block;
        margin-top: 20px;
        padding: 7px 12px;
        border-radius: 20px;
        color: #d8caff;
        background: rgba(139,92,246,.17);
        border: 1px solid rgba(167,139,250,.25);
        font-size: 10px;
        font-weight: 700;
        letter-spacing: .5px;
    }

    .dash-section {
        color: #b9a4ff;
        font-size: 10px;
        font-weight: 800;
        letter-spacing: 2px;
        margin: 27px 0 13px;
    }

    .dash-insight {
        background: linear-gradient(145deg,#182338,#111a29);
        border: 1px solid rgba(148,163,184,.16);
        border-radius: 17px;
        padding: 23px;
        min-height: 185px;
    }

    .dash-insight-label {
        color: #a78bfa;
        font-size: 9px;
        font-weight: 800;
        letter-spacing: 1.7px;
        margin-bottom: 12px;
    }

    .dash-insight-title {
        color: #f4f4fc;
        font-size: 17px;
        font-weight: 750;
        margin-bottom: 10px;
    }

    .dash-insight-text {
        color: #9aa9bf;
        font-size: 12px;
        line-height: 1.8;
    }

    .dash-workflow {
        background: linear-gradient(145deg,#151e30,#101827);
        border: 1px solid rgba(148,163,184,.15);
        border-radius: 16px;
        padding: 20px;
        min-height: 155px;
        height: 100%;
    }

    .dash-workflow-number {
        color: #b9a4ff;
        font-size: 11px;
        font-weight: 800;
        margin-bottom: 15px;
    }

    .dash-workflow-title {
        color: #f3f3fb;
        font-size: 15px;
        font-weight: 750;
        margin-bottom: 8px;
    }

    .dash-workflow-text {
        color: #94a3b8;
        font-size: 11px;
        line-height: 1.7;
    }

    .dash-performance {
        background: linear-gradient(120deg,#211b3b,#151d31);
        border: 1px solid rgba(167,139,250,.23);
        border-radius: 17px;
        padding: 22px;
    }

    .dash-performance-title {
        color: #f4f2ff;
        font-size: 14px;
        font-weight: 750;
        margin-bottom: 7px;
    }

    .dash-performance-copy {
        color: #9ba9c0;
        font-size: 11px;
        line-height: 1.7;
    }

    .dash-big-number {
        color: #c4b5fd;
        font-size: 30px;
        font-weight: 800;
        margin: 9px 0 3px;
    }

    .dash-mini-label {
        color: #8998b0;
        font-size: 9px;
        letter-spacing: 1.3px;
        font-weight: 700;
    }

    .dash-footer {
        text-align: center;
        color: #65748c;
        font-size: 9px;
        letter-spacing: 2px;
        padding: 30px 0 5px;
    }
    </style>
    """, unsafe_allow_html=True)

    # HERO
    render_html("""
        <div class="dash-hero">
            <div class="dash-tag">
                ◈ CHURNIQ / CUSTOMER INTELLIGENCE PLATFORM
            </div>
            <div class="dash-title">
                Understand. Predict. Retain.
            </div>
            <div class="dash-description">
                Transform customer data into meaningful insights.
                Identify customers at risk, understand the factors
                behind their behavior, and discover opportunities
                to improve customer retention.
            </div>
            <div class="dash-chip">
                ✦ MACHINE LEARNING POWERED ANALYTICS
            </div>
        </div>
    """)

    # KEY METRICS
    render_html("""
        <div class="dash-section">
            01 &nbsp; / &nbsp; MODEL AT A GLANCE
        </div>
    """)

    cols = st.columns(4, gap="medium")

    with cols[0]:
        render_metric(
            "MODEL ACCURACY",
            "75.42%",
            "Validation accuracy",
            "◎"
        )

    with cols[1]:
        render_metric(
            "CHURN RECALL",
            "79.93%",
            "Actual churners identified",
            "↗"
        )

    with cols[2]:
        render_metric(
            "ROC-AUC",
            "84.83%",
            "Validation ROC-AUC",
            "⌁"
        )

    with cols[3]:
        render_metric(
            "F1 SCORE",
            "63.31%",
            "Validation F1 score",
            "✦"
        )

    # INTELLIGENCE SECTION
    render_html("""
        <div class="dash-section">
            02 &nbsp; / &nbsp; CUSTOMER INTELLIGENCE
        </div>
    """)

    left, right = st.columns([1.15, 0.85], gap="medium")

    with left:
        render_html("""
            <div class="dash-insight">
                <div class="dash-insight-label">
                    ◈ THE BUSINESS CHALLENGE
                </div>
                <div class="dash-insight-title">
                    Every customer matters.
                </div>
                <div class="dash-insight-text">
                    Losing customers affects revenue, growth,
                    and long-term business relationships.
                    ChurnIQ uses customer information to estimate
                    churn risk and help businesses act proactively.
                    <br><br>
                    Instead of waiting for customers to leave,
                    businesses can identify potential risks
                    and focus on customer retention.
                </div>
            </div>
        """)

    with right:
        render_html("""
            <div class="dash-performance">
                <div class="dash-insight-label">
                    ✦ MODEL SPOTLIGHT
                </div>
                <div class="dash-performance-title">
                    Identifying At-Risk Customers
                </div>
                <div class="dash-big-number">79.93%</div>
                <div class="dash-mini-label">
                    VALIDATION CHURN RECALL
                </div>
                <div class="dash-performance-copy"
                     style="margin-top:12px">
                    The model identified approximately 80% of
                    actual churn cases in the validation set.
                    This makes recall an important metric for
                    evaluating customer retention potential.
                </div>
            </div>
        """)

    # WORKFLOW
    render_html("""
        <div class="dash-section">
            03 &nbsp; / &nbsp; HOW CHURNIQ WORKS
        </div>
    """)

    w1, w2, w3 = st.columns(3, gap="medium")

    with w1:
        render_html("""
            <div class="dash-workflow">
                <div class="dash-workflow-number">01 &nbsp; ◈</div>
                <div class="dash-workflow-title">
                    Predict
                </div>
                <div class="dash-workflow-text">
                    Analyze customer information and estimate
                    the probability of churn using a trained
                    machine learning model.
                </div>
            </div>
        """)

    with w2:
        render_html("""
            <div class="dash-workflow">
                <div class="dash-workflow-number">02 &nbsp; ◈</div>
                <div class="dash-workflow-title">
                    Explain
                </div>
                <div class="dash-workflow-text">
                    Understand the factors influencing individual
                    predictions through SHAP explainability.
                </div>
            </div>
        """)

    with w3:
        render_html("""
            <div class="dash-workflow">
                <div class="dash-workflow-number">03 &nbsp; ◈</div>
                <div class="dash-workflow-title">
                    Retain
                </div>
                <div class="dash-workflow-text">
                    Explore practical retention recommendations
                    based on individual customer characteristics.
                </div>
            </div>
        """)

    # CUSTOMER USAGE TRENDS
    render_html("""
        <div class="dash-section">
            05 &nbsp; / &nbsp; CUSTOMER USAGE TRENDS
        </div>
        <div class="dash-insight-text" style="margin-bottom:16px;">
            Explore real customer behavior, billing patterns, service adoption,
            and retention trends from the Telco Customer Churn dataset.
        </div>
    """)

    dataset_path = BASE_DIR / "dataset" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

    if dataset_path.exists():
        usage_df = pd.read_csv(dataset_path)
        usage_df["TotalCharges"] = pd.to_numeric(
            usage_df["TotalCharges"], errors="coerce"
        )

        total_customers = len(usage_df)
        average_tenure = usage_df["tenure"].mean()
        average_monthly_charges = usage_df["MonthlyCharges"].mean()
        overall_churn_rate = usage_df["Churn"].eq("Yes").mean() * 100

        usage_kpis = st.columns(4, gap="medium")
        with usage_kpis[0]:
            render_metric("CUSTOMERS ANALYZED", f"{total_customers:,}", "Dataset records", "◎")
        with usage_kpis[1]:
            render_metric("AVERAGE TENURE", f"{average_tenure:.1f} mo", "Customer relationship length", "◷")
        with usage_kpis[2]:
            render_metric("AVG. MONTHLY BILL", f"${average_monthly_charges:.2f}", "Monthly charges", "$ ")
        with usage_kpis[3]:
            render_metric("OVERALL CHURN", f"{overall_churn_rate:.1f}%", "Customers marked as churned", "↗")

        st.write("")
        trend_left, trend_right = st.columns(2, gap="large")

        with trend_left:
            with st.container(border=True):
                render_html("""
                    <div class="panel-title">Customer Tenure Distribution</div>
                    <div class="panel-copy">Number of customers across tenure bands, measured in months.</div>
                """)
                tenure_bins = pd.cut(
                    usage_df["tenure"],
                    bins=[-1, 12, 24, 36, 48, 60, 72],
                    labels=["0–12", "13–24", "25–36", "37–48", "49–60", "61–72"]
                )
                tenure_counts = tenure_bins.value_counts(sort=False).rename_axis("Tenure band")
                st.bar_chart(tenure_counts, color="#9B87F5", height=260)

        with trend_right:
            with st.container(border=True):
                render_html("""
                    <div class="panel-title">Monthly Charges Distribution</div>
                    <div class="panel-copy">Customer counts grouped by monthly billing range.</div>
                """)
                charge_bins = pd.cut(
                    usage_df["MonthlyCharges"],
                    bins=[0, 25, 50, 75, 100, 125],
                    labels=["$0–25", "$25–50", "$50–75", "$75–100", "$100–125"],
                    include_lowest=True
                )
                charge_counts = charge_bins.value_counts(sort=False).rename_axis("Monthly charge")
                st.bar_chart(charge_counts, color="#38BDF8", height=260)

        trend_left, trend_right = st.columns(2, gap="large")

        with trend_left:
            with st.container(border=True):
                render_html("""
                    <div class="panel-title">Service Adoption</div>
                    <div class="panel-copy">How many customers have subscribed to each service.</div>
                """)
                service_columns = [
                    "PhoneService", "OnlineSecurity", "OnlineBackup",
                    "DeviceProtection", "TechSupport", "StreamingTV",
                    "StreamingMovies"
                ]
                service_counts = pd.Series({
                    col: int(usage_df[col].eq("Yes").sum())
                    for col in service_columns
                }, name="Customers")
                service_counts.index = [
                    "Phone", "Online security", "Online backup",
                    "Device protection", "Tech support",
                    "Streaming TV", "Streaming movies"
                ]
                st.bar_chart(service_counts, color="#A78BFA", height=300)

        with trend_right:
            with st.container(border=True):
                render_html("""
                    <div class="panel-title">Churn Rate by Contract</div>
                    <div class="panel-copy">Percentage of customers who churned within each contract group.</div>
                """)
                contract_churn = (
                    usage_df.groupby("Contract")["Churn"]
                    .apply(lambda values: values.eq("Yes").mean() * 100)
                    .sort_values(ascending=False)
                )
                st.bar_chart(contract_churn, color="#F0ABFC", height=300)

        highest_churn_contract = contract_churn.idxmax()
        highest_churn_rate = contract_churn.max()
        render_html(f"""
            <div class="dash-performance" style="margin-top:16px;">
                <div class="dash-insight-label">✦ DATA-DRIVEN RETENTION INSIGHT</div>
                <div class="dash-performance-title">Contract type highlights a retention opportunity</div>
                <div class="dash-performance-copy">
                    The <b style="color:#d8caff;">{highest_churn_contract}</b> segment has the
                    highest observed churn rate in this dataset at
                    <b style="color:#d8caff;">{highest_churn_rate:.1f}%</b>.
                    This is a descriptive pattern in the dataset, not proof that contract type
                    alone causes churn.
                </div>
            </div>
        """)
    else:
        st.warning(
            "Customer usage trends could not be loaded. Make sure the dataset exists at "
            "dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv."
        )

    # FINAL PERFORMANCE SUMMARY
    render_html("""
        <div class="dash-section">
            04 &nbsp; / &nbsp; MODEL SNAPSHOT
        </div>
        <div class="dash-insight">
            <div class="dash-insight-title">
                Built for explainable customer analytics.
            </div>
            <div class="dash-insight-text">
                ChurnIQ combines balanced Logistic Regression,
                customer-level probability predictions, SHAP
                explanations, and model evaluation into one
                interactive application.
                <br><br>
                Model evaluation metrics shown here are from
                validation data at a classification threshold of 0.5.
            </div>
        </div>
        <div class="dash-footer">
            CHURNIQ &nbsp; · &nbsp; CUSTOMER INTELLIGENCE
            &nbsp; · &nbsp; AI / ML PROJECT
        </div>
    """)


# =========================================================
# =========================================================
# PAGE 2: PREDICT CHURN
# =========================================================

elif page == "Predict Churn":

    render_hero(
        "PREDICTION ENGINE / CUSTOMER RISK",
        "Customer Churn Prediction",
        "Enter customer details to estimate churn likelihood, "
        "understand model decisions, and explore retention actions."
    )

    render_html("""
        <div class="section-eyebrow">CUSTOMER PROFILE</div>
    """)

    with st.form("customer_form"):

        st.markdown("#### Personal Details")

        c1, c2, c3 = st.columns(3)

        with c1:
            gender = st.selectbox("Gender", ["Female", "Male"])

        with c2:
            senior = st.selectbox(
                "Senior Citizen",
                [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

        with c3:
            partner = st.selectbox("Partner", ["Yes", "No"])

        c1, c2 = st.columns(2)

        with c1:
            dependents = st.selectbox("Dependents", ["Yes", "No"])

        with c2:
            tenure = st.number_input(
                "Tenure (Months)",
                min_value=0,
                max_value=72,
                value=12
            )

        st.divider()
        st.markdown("#### Service Information")

        c1, c2, c3 = st.columns(3)

        with c1:
            phone = st.selectbox("Phone Service", ["Yes", "No"])

        with c2:
            multiple = st.selectbox(
                "Multiple Lines",
                ["Yes", "No", "No phone service"]
            )

        with c3:
            internet = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

        c1, c2, c3 = st.columns(3)

        with c1:
            security = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"]
            )

        with c2:
            backup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"]
            )

        with c3:
            protection = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"]
            )

        c1, c2, c3 = st.columns(3)

        with c1:
            support = st.selectbox(
                "Tech Support",
                ["Yes", "No", "No internet service"]
            )

        with c2:
            tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"]
            )

        with c3:
            movies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No", "No internet service"]
            )

        st.divider()
        st.markdown("#### Billing Information")

        c1, c2, c3 = st.columns(3)

        with c1:
            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"]
            )

        with c2:
            paperless = st.selectbox(
                "Paperless Billing",
                ["Yes", "No"]
            )

        with c3:
            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

        c1, c2 = st.columns(2)

        with c1:
            monthly = st.number_input(
                "Monthly Charges ($)",
                min_value=0.0,
                max_value=200.0,
                value=70.0,
                step=1.0
            )

        with c2:
            total = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                value=840.0,
                step=1.0
            )

        submitted = st.form_submit_button(
            "Analyze Customer →",
            use_container_width=True
        )

    if submitted:

        input_data = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple,
            "InternetService": internet,
            "OnlineSecurity": security,
            "OnlineBackup": backup,
            "DeviceProtection": protection,
            "TechSupport": support,
            "StreamingTV": tv,
            "StreamingMovies": movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total
        }])

        try:

            probability = float(
                model.predict_proba(input_data)[0][1]
            )

            prediction = int(probability >= 0.5)

            st.divider()

            render_html("""
                <div class="section-eyebrow">PREDICTION RESULTS</div>
            """)

            result_left, result_right = st.columns(2, gap="large")

            with result_left:

                st.metric(
                    "Estimated Churn Probability",
                    f"{probability * 100:.1f}%"
                )

                st.progress(probability)

                st.caption("Classification threshold: 50%")

            with result_right:

                if prediction == 1:
                    st.error("Higher Churn Risk · Predicted Churn")
                    st.write(
                        "The model estimates that this customer "
                        "is more likely to churn."
                    )
                else:
                    st.success("Lower Churn Risk · Predicted No Churn")
                    st.write(
                        "The model estimates that this customer "
                        "is less likely to churn."
                    )

            st.markdown("#### Recommended Retention Actions")

            recommendations = get_retention_recommendations(input_data)

            for recommendation in recommendations:
                st.markdown(f"- {recommendation}")

            st.divider()
            st.markdown("#### Why Did the Model Make This Prediction?")

            preprocessor = model.named_steps["preprocessor"]

            transformed_input = preprocessor.transform(input_data)

            feature_names = preprocessor.get_feature_names_out()

            transformed_df = pd.DataFrame(
                transformed_input,
                columns=feature_names
            )

            shap_explanation = explainer(transformed_df)

            shap_values = np.asarray(shap_explanation.values)

            if shap_values.ndim == 3:
                shap_values = shap_values[0, :, 0]
            else:
                shap_values = shap_values[0]

            shap_importance = pd.DataFrame({
                "Feature": feature_names,
                "SHAP Value": shap_values
            })

            shap_importance["Absolute Impact"] = (
                shap_importance["SHAP Value"].abs()
            )

            shap_importance = shap_importance.sort_values(
                "Absolute Impact",
                ascending=False
            )

            st.caption("Top features influencing this prediction")

            st.dataframe(
                shap_importance[
                    ["Feature", "SHAP Value"]
                ].head(5).reset_index(drop=True),
                use_container_width=True,
                hide_index=True
            )

            st.markdown("#### SHAP Waterfall Explanation")

            try:

                shap.plots.waterfall(
                    shap_explanation[0],
                    max_display=10,
                    show=False
                )

                fig = plt.gcf()
                fig.patch.set_facecolor("#111827")

                for ax in fig.axes:
                    ax.set_facecolor("#111827")
                    ax.tick_params(colors="#cbd5e1")
                    ax.xaxis.label.set_color("#cbd5e1")
                    ax.yaxis.label.set_color("#cbd5e1")

                st.pyplot(
                    fig,
                    clear_figure=True,
                    use_container_width=True
                )

                plt.close("all")

            except Exception as shap_error:
                st.warning(
                    f"Could not display SHAP waterfall plot: {shap_error}"
                )

            st.caption(
                "SHAP values explain model output in log-odds space. "
                "They represent model contributions, not causal effects."
            )

        except Exception as exc:

            st.error("Prediction could not be completed.")
            st.exception(exc)

    render_footer()


# =========================================================
# PAGE 3: MODEL PERFORMANCE
# =========================================================

elif page == "Model Performance":

    render_hero(
        "MODEL EVALUATION / PERFORMANCE ANALYTICS",
        "Model Performance",
        "Evaluate the predictive capability of the ChurnIQ "
        "machine learning model using classification metrics "
        "and visual performance analysis."
    )

    # METRICS
    render_html("""
        <div class="section-eyebrow">
            VALIDATION PERFORMANCE
        </div>
    """)

    metric_cols = st.columns(5, gap="medium")

    performance_metrics = [
        ("ACCURACY", "75.42%"),
        ("PRECISION", "52.41%"),
        ("RECALL", "79.93%"),
        ("F1 SCORE", "63.31%"),
        ("ROC-AUC", "84.83%")
    ]

    for col, (label, value) in zip(
        metric_cols,
        performance_metrics
    ):
        with col:
            render_metric(
                label,
                value,
                "Validation set",
                "✦"
            )

    st.write("")

    # CONFUSION MATRIX
    left, right = st.columns(2, gap="large")

    with left:

        with st.container(border=True):

            render_html("""
                <div class="panel-title">
                    Confusion Matrix
                </div>
                <div class="panel-copy">
                    Actual versus predicted customer churn classes.
                </div>
            """)

            confusion_matrix = np.array([
                [611, 217],
                [60, 239]
            ])

            fig, ax = plt.subplots(figsize=(6, 4))

            fig.patch.set_facecolor("#111827")
            ax.set_facecolor("#111827")

            sns.heatmap(
                confusion_matrix,
                annot=True,
                fmt="d",
                cmap="Purples",
                cbar=False,
                linewidths=1,
                linecolor="#293449",
                xticklabels=["No Churn", "Churn"],
                yticklabels=["No Churn", "Churn"],
                annot_kws={"size": 14, "weight": "bold"},
                ax=ax
            )

            ax.set_xlabel(
                "Predicted Label",
                color="#cbd5e1"
            )

            ax.set_ylabel(
                "Actual Label",
                color="#cbd5e1"
            )

            ax.tick_params(colors="#cbd5e1")

            st.pyplot(
                fig,
                clear_figure=True,
                use_container_width=True
            )

            plt.close(fig)

    with right:

        with st.container(border=True):

            render_html("""
                <div class="panel-title">
                    ROC Curve
                </div>
                <div class="panel-copy">
                    Trade-off between true positive rate and false positive rate.
                </div>
            """)

            roc_path = BASE_DIR / "reports" / "roc_curve_data.npz"

            if roc_path.exists():

                roc_data = np.load(roc_path)

                fpr = roc_data["fpr"]
                tpr = roc_data["tpr"]

                fig, ax = plt.subplots(figsize=(6, 4))

                fig.patch.set_facecolor("#111827")
                ax.set_facecolor("#111827")

                ax.plot(
                    fpr,
                    tpr,
                    linewidth=2.5,
                    color="#A78BFA",
                    label="ROC Curve"
                )

                ax.plot(
                    [0, 1],
                    [0, 1],
                    linestyle="--",
                    color="#64748b",
                    label="Random Classifier"
                )

                ax.set_xlabel(
                    "False Positive Rate",
                    color="#cbd5e1"
                )

                ax.set_ylabel(
                    "True Positive Rate",
                    color="#cbd5e1"
                )

                ax.tick_params(colors="#cbd5e1")

                ax.legend(
                    facecolor="#1e293b",
                    labelcolor="#e2e8f0"
                )

                ax.grid(
                    alpha=0.15,
                    color="#94a3b8"
                )

                st.pyplot(
                    fig,
                    clear_figure=True,
                    use_container_width=True
                )

                plt.close(fig)

            else:
                st.warning(
                    "ROC curve data not found. "
                    "Check the reports folder."
                )

    # METRIC EXPLANATION
    st.write("")

    with st.container(border=True):

        st.markdown("### Understanding the Metrics")

        st.markdown("""
        | Metric | Meaning |
        |---|---|
        | Accuracy | Percentage of all predictions that are correct. |
        | Precision | Of predicted churners, how many actually churned. |
        | Recall | Of actual churners, how many the model identified. |
        | F1 Score | Harmonic mean of precision and recall. |
        | ROC-AUC | Measures how well the model separates the classes. |
        """)

    with st.expander("Understand the evaluation metrics"):

        st.markdown("""
        - **Accuracy:** Percentage of all predictions that are correct.
        - **Precision:** Of predicted churners, how many actually churned.
        - **Recall:** Of actual churners, how many the model identified.
        - **F1 Score:** Harmonic mean of precision and recall.
        - **ROC-AUC:** Measures how well the model separates the classes.
        """)

    st.info(
        "These metrics are from the validation set used during threshold "
        "selection, not an independent final test evaluation."
    )

    render_footer()
    # =========================================================
# PAGE 4: ABOUT
# =========================================================

elif page == "About":

    render_hero(
        "ABOUT THE PROJECT / CHURNIQ",
        "Customer Intelligence, Made Actionable",
        "An end-to-end machine learning application designed to estimate "
        "customer churn risk, explain model decisions, and support "
        "data-informed retention."
    )

    st.markdown("### Project Overview")

    st.write(
        "ChurnIQ analyzes customer demographics, service subscriptions, "
        "contract information, and billing details to estimate the "
        "likelihood of customer churn. It combines machine learning, "
        "model explainability, and retention suggestions in an interactive "
        "Streamlit application."
    )

    st.write("")

    left, right = st.columns(2, gap="large")

    with left:

        render_panel(
            "Technology Stack",
            "Python · Pandas · NumPy · Scikit-learn · SHAP · "
            "Matplotlib · Streamlit · Joblib"
        )

        st.markdown("""
        **Machine Learning Workflow**

        - Data preprocessing and feature transformation
        - Balanced Logistic Regression
        - Probability-based classification
        - Model interpretation using SHAP
        """)

    with right:

        render_panel(
            "Core Capabilities",
            "Customer churn prediction, individual explanations, "
            "model evaluation, and customer retention recommendations."
        )

        st.markdown("""
        **Application Modules**

        - Interactive customer prediction
        - SHAP feature contribution analysis
        - Confusion matrix and ROC curve
        - Retention recommendations
        """)

    st.divider()

    st.markdown("### Dataset")

    st.write(
        "The project uses the IBM Telco Customer Churn dataset, "
        "containing 7,043 customer records and information about "
        "customer services, contracts, and billing."
    )

    stats = st.columns(3)

    with stats[0]:
        st.metric("Customer Records", "7,043")

    with stats[1]:
        st.metric("Input Features", "19")

    with stats[2]:
        st.metric("Target Classes", "2")

    st.divider()

    st.markdown("### Project Objective")

    st.write(
        "Demonstrate an end-to-end machine learning workflow, "
        "from preprocessing and model evaluation to deployment, "
        "interpretability, and actionable business recommendations."
    )

    render_footer()