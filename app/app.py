
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import confusion_matrix, classification_report

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="ChurnIQ | Customer Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# FILE PATHS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "churn_model.pkl"
SHAP_PATH = BASE_DIR / "models" / "shap_explainer.pkl"
ROC_PATH = BASE_DIR / "reports" / "roc_curve_data.npz"

# =========================================================
# LOAD MODEL AND EXPLAINER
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
except Exception as e:
    model_loaded = False
    model_error = str(e)

# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #090d18;
    color: #edf0f7;
}

[data-testid="stHeader"] {
    background: rgba(9,13,24,0.95);
}

[data-testid="stSidebar"] {
    background: #0d1321;
    border-right: 1px solid #202a3b;
}

[data-testid="stSidebar"] * {
    color: #dce2ef;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

h1, h2, h3 {
    color: #f4f5fb !important;
    font-weight: 700 !important;
}

p, label {
    color: #aab4c7;
}

.brand {
    font-size: 27px;
    font-weight: 800;
    color: #a78bfa;
    letter-spacing: -1px;
}

.brand-subtitle {
    font-size: 9px;
    color: #8390a6;
    letter-spacing: 2px;
    margin-top: 4px;
}

.sidebar-label {
    color: #64748b;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 2px;
    margin-top: 30px;
    margin-bottom: 10px;
}

.hero {
    background: linear-gradient(120deg, #171c32, #111827 65%, #19152f);
    border: 1px solid #30304f;
    border-radius: 18px;
    padding: 34px;
    margin-bottom: 25px;
}

.hero-label {
    color: #a78bfa;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 2px;
    margin-bottom: 12px;
}

.hero-title {
    color: #ffffff;
    font-size: 34px;
    font-weight: 800;
    letter-spacing: -1px;
    margin-bottom: 10px;
}

.hero-description {
    color: #aab4c7;
    font-size: 14px;
    max-width: 650px;
    line-height: 1.7;
}

.section-label {
    color: #a78bfa;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 2px;
    margin-bottom: 8px;
}

.metric-card {
    background: #111827;
    border: 1px solid #273247;
    border-radius: 14px;
    padding: 20px;
    min-height: 125px;
}

.metric-title {
    color: #8e9bb0;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 1px;
}

.metric-value {
    color: #f5f3ff;
    font-size: 29px;
    font-weight: 800;
    margin-top: 12px;
}

.metric-caption {
    color: #8793a8;
    font-size: 11px;
    margin-top: 5px;
}

.panel {
    background: #111827;
    border: 1px solid #273247;
    border-radius: 14px;
    padding: 22px;
    margin-bottom: 18px;
}

.panel-title {
    color: #f1f5f9;
    font-size: 16px;
    font-weight: 700;
    margin-bottom: 7px;
}

.panel-description {
    color: #8996aa;
    font-size: 12px;
    line-height: 1.6;
}

.status-card {
    background: #111827;
    border: 1px solid #273247;
    border-radius: 12px;
    padding: 16px;
    margin-top: 22px;
}

.status-title {
    color: #718096;
    font-size: 9px;
    font-weight: 700;
    letter-spacing: 2px;
    margin-bottom: 10px;
}

.status-indicator {
    color: #4ade80;
    font-size: 12px;
    font-weight: 600;
}

div.stButton > button {
    background: #7c3aed;
    color: white;
    border: 1px solid #8b5cf6;
    border-radius: 9px;
    padding: 10px 20px;
    font-weight: 600;
    transition: 0.2s;
}

div.stButton > button:hover {
    background: #6d28d9;
    border-color: #a78bfa;
    color: white;
}

.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"] {
    background: #111827;
    color: #f1f5f9;
    border-color: #334155;
}

div[data-testid="stMetric"] {
    background: #111827;
    border: 1px solid #273247;
    padding: 17px;
    border-radius: 12px;
}

div[data-testid="stMetricLabel"] {
    color: #94a3b8;
}

div[data-testid="stMetricValue"] {
    color: #c4b5fd;
}

.stTabs [data-baseweb="tab"] {
    color: #aab4c7;
}

.stTabs [aria-selected="true"] {
    color: #c4b5fd !important;
}

hr {
    border-color: #263247;
}

.footer {
    color: #64748b;
    font-size: 11px;
    text-align: center;
    padding: 25px 0 10px 0;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# HELPER FUNCTIONS
# =========================================================

def metric_card(title, value, caption):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">{title}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-caption">{caption}</div>
    </div>
    """, unsafe_allow_html=True)


def hero(label, title, description):
    st.markdown(f"""
    <div class="hero">
        <div class="hero-label">{label}</div>
        <div class="hero-title">{title}</div>
        <div class="hero-description">{description}</div>
    </div>
    """, unsafe_allow_html=True)


def panel(title, description=""):
    st.markdown(f"""
    <div class="panel">
        <div class="panel-title">{title}</div>
        <div class="panel-description">{description}</div>
    </div>
    """, unsafe_allow_html=True)


def get_retention_recommendations(data):
    recommendations = []

    if data["Contract"].iloc[0] == "Month-to-month":
        recommendations.append(
            "Offer a discount or incentive to move the customer to a longer-term contract."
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
            "Encourage automatic payment methods for a smoother payment experience."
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

    st.markdown("""
    <div style="padding: 15px 5px 20px 5px;">
        <div class="brand">◈ ChurnIQ</div>
        <div class="brand-subtitle">CUSTOMER INTELLIGENCE</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="sidebar-label">WORKSPACE</div>',
        unsafe_allow_html=True
    )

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

    st.markdown("""
    <div class="status-card">
        <div class="status-title">SYSTEM STATUS</div>
        <div class="status-indicator">● Model Loaded</div>
        <div style="color:#718096;font-size:10px;margin-top:7px;">
            Churn Prediction Engine
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="margin-top:30px;color:#64748b;font-size:10px;">
        ChurnIQ · AI/ML Portfolio Project<br>
        Version 1.0
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# MODEL CHECK
# =========================================================

if not model_loaded:
    st.error("Unable to load the model or SHAP explainer.")
    st.code(model_error)
    st.info("Check that the model and explainer files exist in the models folder.")
    st.stop()


# =========================================================
# PAGE 1: DASHBOARD
# =========================================================

if page == "Dashboard":

    hero(
        "CUSTOMER INTELLIGENCE / OVERVIEW",
        "Customer Analytics",
        "Predict customer churn, understand model decisions, "
        "and identify opportunities for customer retention."
    )

    st.markdown(
        '<div class="section-label">MODEL OVERVIEW</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        metric_card("MODEL TYPE", "Logistic", "Balanced Logistic Regression")

    with col2:
        metric_card("ACCURACY", "75.42%", "Validation accuracy")

    with col3:
        metric_card("CHURN RECALL", "79.93%", "Validation churn recall")

    with col4:
        metric_card("ROC-AUC", "84.83%", "Validation ROC-AUC")

    st.write("")

    left, right = st.columns([1.4, 1])

    with left:
        panel(
            "Understanding Customer Churn",
            "Customer churn occurs when customers stop using a company's "
            "products or services. Identifying potential churners helps "
            "businesses take proactive retention measures."
        )

        st.markdown("""
        <div class="panel">
            <div class="panel-title">What ChurnIQ Does</div>
            <div class="panel-description">
                <br>
                <b style="color:#c4b5fd;">01 · Predict</b><br>
                Estimates the probability that a customer may leave.
                <br><br>
                <b style="color:#c4b5fd;">02 · Explain</b><br>
                Uses SHAP to explain the features influencing predictions.
                <br><br>
                <b style="color:#c4b5fd;">03 · Recommend</b><br>
                Suggests customer retention actions based on customer details.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with right:
        panel(
            "Model Highlights",
            "Current validation performance at a classification threshold of 0.5."
        )

        st.metric("Precision", "52.41%")
        st.metric("F1 Score", "63.31%")
        st.metric("ROC-AUC", "84.83%")

        st.caption(
            "These are validation metrics, not independent final test results."
        )

    st.markdown("""
    <div class="footer">
        ChurnIQ · Turning customer data into actionable insights
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# PAGE 2: PREDICT CHURN
# =========================================================

elif page == "Predict Churn":

    hero(
        "PREDICTION ENGINE",
        "Customer Churn Prediction",
        "Enter customer information to estimate churn risk "
        "and understand the factors behind the prediction."
    )

    st.markdown(
        '<div class="section-label">CUSTOMER INFORMATION</div>',
        unsafe_allow_html=True
    )

    with st.form("customer_form"):

        st.subheader("Personal Details")

        c1, c2, c3 = st.columns(3)

        with c1:
            gender = st.selectbox("Gender", ["Female", "Male"])

        with c2:
            senior = st.selectbox("Senior Citizen", [0, 1])

        with c3:
            partner = st.selectbox("Partner", ["Yes", "No"])

        c1, c2 = st.columns(2)

        with c1:
            dependents = st.selectbox("Dependents", ["Yes", "No"])

        with c2:
            tenure = st.number_input(
                "Tenure (months)",
                min_value=0,
                max_value=72,
                value=12
            )

        st.divider()
        st.subheader("Service Information")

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
        st.subheader("Billing Information")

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
                value=70.0
            )

        with c2:
            total = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                value=float(monthly * tenure)
            )

        submitted = st.form_submit_button(
            "Analyze Customer",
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
            probability = model.predict_proba(input_data)[0][1]
            prediction = int(probability >= 0.5)

            st.divider()
            st.markdown(
                '<div class="section-label">PREDICTION RESULTS</div>',
                unsafe_allow_html=True
            )

            r1, r2 = st.columns(2)

            with r1:
                st.metric(
                    "Churn Probability",
                    f"{probability * 100:.2f}%"
                )

            with r2:
                if prediction == 1:
                    st.error("HIGHER CHURN RISK — Predicted Churn")
                else:
                    st.success("LOWER CHURN RISK — Predicted No Churn")

            st.progress(float(probability))

            st.caption(
                "The probability is the model's estimated churn likelihood. "
                "The classification threshold is 50%."
            )

            st.subheader("Retention Recommendations")

            recommendations = get_retention_recommendations(input_data)

            for item in recommendations:
                st.markdown(f"- {item}")

            # ---------------------------------------------
            # SHAP EXPLANATION
            # ---------------------------------------------

            st.divider()
            st.subheader("Why Did the Model Make This Prediction?")

            preprocessor = model.named_steps["preprocessor"]

            transformed_input = preprocessor.transform(input_data)

            feature_names = preprocessor.get_feature_names_out()

            transformed_df = pd.DataFrame(
                transformed_input,
                columns=feature_names
            )

            shap_explanation = explainer(transformed_df)

            shap_values = shap_explanation.values[0]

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

            st.markdown("**Top 5 influencing features**")

            st.dataframe(
                shap_importance[
                    ["Feature", "SHAP Value"]
                ].head(5).reset_index(drop=True),
                use_container_width=True,
                hide_index=True
            )

            st.markdown("**SHAP Waterfall Explanation**")

            fig = None

            try:
                plt.figure(figsize=(10, 6))
                shap.plots.waterfall(
                    shap_explanation[0],
                    max_display=10,
                    show=False
                )
                fig = plt.gcf()
                st.pyplot(fig, clear_figure=True)
                plt.close("all")

            except Exception as shap_error:
                st.warning(
                    f"Could not display the waterfall plot: {shap_error}"
                )

            st.caption(
                "SHAP values explain the model output in log-odds space. "
                "They describe model contributions, not causal effects."
            )

        except Exception as e:
            st.error("Prediction failed.")
            st.exception(e)


# =========================================================
# PAGE 3: MODEL PERFORMANCE
# =========================================================

elif page == "Model Performance":

    hero(
        "MODEL EVALUATION",
        "Model Performance",
        "Evaluate the classification model using validation metrics, "
        "a confusion matrix, classification report, and ROC curve."
    )

    st.markdown(
        '<div class="section-label">VALIDATION METRICS</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3, c4, c5 = st.columns(5)

    with c1:
        metric_card("ACCURACY", "75.42%", "Correct predictions")

    with c2:
        metric_card("PRECISION", "52.41%", "Churn precision")

    with c3:
        metric_card("RECALL", "79.93%", "Churn recall")

    with c4:
        metric_card("F1 SCORE", "63.31%", "Precision-recall balance")

    with c5:
        metric_card("ROC-AUC", "84.83%", "Class separation")

    st.write("")

    left, right = st.columns(2)

    with left:

        panel(
            "Confusion Matrix",
            "Validation predictions at the 0.5 classification threshold."
        )

        cm = np.array([
            [611, 217],
            [60, 239]
        ])

        fig, ax = plt.subplots(figsize=(6, 4))

        ax.imshow(cm, cmap="Purples")

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])

        ax.set_xticklabels(["No Churn", "Churn"])
        ax.set_yticklabels(["No Churn", "Churn"])

        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title("Confusion Matrix")

        for i in range(2):
            for j in range(2):
                ax.text(
                    j, i, str(cm[i, j]),
                    ha="center",
                    va="center",
                    color="black",
                    fontsize=13,
                    fontweight="bold"
                )

        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            "TN = 611 | FP = 217 | FN = 60 | TP = 239"
        )

    with right:

        panel(
            "ROC Curve",
            "Shows the trade-off between true positive rate "
            "and false positive rate."
        )

        if ROC_PATH.exists():

            roc_data = np.load(ROC_PATH)

            fpr = roc_data["fpr"]
            tpr = roc_data["tpr"]

            fig, ax = plt.subplots(figsize=(6, 4))

            ax.plot(
                fpr,
                tpr,
                label="ChurnIQ ROC-AUC = 0.8483",
                linewidth=2
            )

            ax.plot(
                [0, 1],
                [0, 1],
                linestyle="--",
                label="Random Classifier"
            )

            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.set_title("ROC Curve")
            ax.legend()
            ax.grid(alpha=0.2)

            st.pyplot(fig)
            plt.close(fig)

        else:
            st.warning(
                "ROC data file not found. "
                "Check reports/roc_curve_data.npz."
            )

    st.divider()

    st.subheader("Classification Report")

    report = pd.DataFrame({
        "Class": ["No Churn", "Churn", "Macro Average", "Weighted Average"],
        "Precision": [0.91, 0.52, 0.72, 0.81],
        "Recall": [0.74, 0.80, 0.77, 0.75],
        "F1 Score": [0.82, 0.63, 0.72, 0.77]
    })

    st.dataframe(
        report.style.format({
            "Precision": "{:.2f}",
            "Recall": "{:.2f}",
            "F1 Score": "{:.2f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    with st.expander("Understand the evaluation metrics"):

        st.markdown("""
        - **Accuracy:** Percentage of all predictions that are correct.
        - **Precision:** Of customers predicted to churn, how many actually churned.
        - **Recall:** Of actual churners, how many the model identified.
        - **F1 Score:** Harmonic mean of precision and recall.
        - **ROC-AUC:** Measures how well the model separates churners from non-churners.
        """)

    st.info(
        "These metrics come from the validation set used during threshold "
        "selection. They should not be presented as independent final test "
        "performance."
    )


# =========================================================
# PAGE 4: ABOUT
# =========================================================

elif page == "About":

    hero(
        "ABOUT THE PROJECT",
        "About ChurnIQ",
        "An end-to-end machine learning application designed "
        "to predict customer churn and support data-driven retention decisions."
    )

    st.subheader("Project Overview")

    st.write("""
    ChurnIQ is a customer churn prediction system built using Python
    and machine learning. It analyzes customer demographics, service
    subscriptions, contract information, and billing details to estimate
    the likelihood of customer churn.
    """)

    st.divider()

    c1, c2 = st.columns(2)

    with c1:
        panel(
            "Technology Stack",
            "Python · Pandas · NumPy · Scikit-learn · SHAP · "
            "Matplotlib · Streamlit · Joblib"
        )

        st.markdown("""
        **Machine Learning**
        - Logistic Regression
        - Class balancing
        - Feature preprocessing
        - Probability-based classification
        """)

    with c2:
        panel(
            "Core Features",
            "Interactive customer prediction, model interpretability, "
            "performance evaluation, and retention recommendations."
        )

        st.markdown("""
        **Application Features**
        - Customer churn prediction
        - SHAP feature explanations
        - Confusion matrix and ROC curve
        - Retention recommendation engine
        """)

    st.divider()

    st.subheader("Dataset")

    st.write("""
    The project uses the IBM Telco Customer Churn dataset, containing
    7,043 customer records and information about customer services,
    contracts, and billing.
    """)

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric("Customer Records", "7,043")

    with c2:
        st.metric("Input Features", "19")

    with c3:
        st.metric("Target Classes", "2")

    st.divider()

    st.subheader("Project Objective")

    st.write("""
    The objective is to demonstrate an end-to-end machine learning
    workflow, from data preprocessing and model evaluation to deployment,
    interpretability, and actionable business recommendations.
    """)

    st.markdown("""
    <div class="footer">
        ChurnIQ · Customer Intelligence Platform<br>
        Built as an AI/ML portfolio project
    </div>
    """, unsafe_allow_html=True)
