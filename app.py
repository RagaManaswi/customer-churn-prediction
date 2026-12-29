import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import io

from pathlib import Path


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)
# =========================================================
# CUSTOM DARK THEME
# =========================================================
st.markdown("""
<style>

/* =================================
   GLOBAL THEME
================================= */

.stApp {
    background: linear-gradient(135deg, #0b1120, #111827);
    color: #f1f5f9;
}

[data-testid="stAppViewContainer"] {
    background: transparent;
}

[data-testid="stMain"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* =================================
   TEXT
================================= */

h1, h2, h3, h4, h5 {
    color: #e2e8f0 !important;
}

p, li, label, span {
    color: #cbd5e1;
}

[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li {
    color: #cbd5e1 !important;
}

/* =================================
   SIDEBAR
================================= */

[data-testid="stSidebar"] {
    background: #111827 !important;
    border-right: 1px solid #334155;
}

[data-testid="stSidebar"] * {
    color: #e2e8f0;
}

/* =================================
   METRIC CARDS
================================= */

[data-testid="stMetric"] {
    background: #1e293b !important;
    border: 1px solid #334155;
    padding: 18px;
    border-radius: 14px;
}

[data-testid="stMetricLabel"] {
    color: #94a3b8 !important;
}

[data-testid="stMetricValue"] {
    color: #a78bfa !important;
}

[data-testid="stMetricDelta"] {
    color: #cbd5e1 !important;
}

/* =================================
   INPUT FIELDS
================================= */

.stTextInput input,
.stNumberInput input,
.stTextArea textarea {
    background-color: #1e293b !important;
    color: #f8fafc !important;
    border: 1px solid #475569 !important;
    border-radius: 8px !important;
    -webkit-text-fill-color: #f8fafc !important;
}

/* =================================
   SELECT BOXES
================================= */

[data-baseweb="select"] > div {
    background-color: #1e293b !important;
    border-color: #475569 !important;
    color: #f8fafc !important;
}

[data-baseweb="select"] input {
    color: #f8fafc !important;
    -webkit-text-fill-color: #f8fafc !important;
}

[data-baseweb="select"] span {
    color: #f8fafc !important;
}

/* Dropdown menu */
[data-baseweb="popover"] {
    background-color: #1e293b !important;
}

[data-baseweb="menu"] {
    background-color: #1e293b !important;
}

[data-baseweb="menu"] li {
    background-color: #1e293b !important;
    color: #f8fafc !important;
}

[data-baseweb="menu"] li:hover {
    background-color: #334155 !important;
}

/* =================================
   RADIO BUTTONS
================================= */

[data-testid="stRadio"] label {
    color: #e2e8f0 !important;
}

/* =================================
   FORMS
================================= */

[data-testid="stForm"] {
    background-color: #111c30 !important;
    border: 1px solid #334155;
    border-radius: 15px;
    padding: 25px;
}

/* =================================
   ALERTS
================================= */

[data-testid="stAlert"] {
    background-color: #1e293b !important;
    border: 1px solid #475569 !important;
    border-radius: 12px;
}

[data-testid="stAlert"] p,
[data-testid="stAlert"] span {
    color: #e2e8f0 !important;
}

/* =================================
   BUTTONS
================================= */

.stButton > button,
.stFormSubmitButton > button,
.stDownloadButton > button {
    background: linear-gradient(90deg, #7c3aed, #4f46e5) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 10px 20px;
    font-weight: 600;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover,
.stDownloadButton > button:hover {
    background: linear-gradient(90deg, #6d28d9, #4338ca) !important;
    color: white !important;
    transform: translateY(-2px);
}

/* =================================
   EXPANDERS
================================= */

[data-testid="stExpander"] {
    background-color: #1e293b !important;
    border: 1px solid #334155 !important;
    border-radius: 10px;
}

[data-testid="stExpander"] summary {
    color: #f8fafc !important;
}

/* =================================
   TABS
================================= */

[data-testid="stTabs"] button {
    color: #cbd5e1 !important;
}

[data-testid="stTabs"] button[aria-selected="true"] {
    color: #a78bfa !important;
}

/* =================================
   PROGRESS BAR
================================= */

[data-testid="stProgressBar"] > div {
    background-color: #334155 !important;
}

[data-testid="stProgressBar"] > div > div {
    background-color: #8b5cf6 !important;
}

/* =================================
   DIVIDERS AND FOOTER
================================= */

hr {
    border-color: #334155 !important;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)
# =========================================================
# PATH CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "gradient_boosting_tuned.joblib"

PREDICTION_THRESHOLD = 0.47
HIGH_RISK_THRESHOLD = 0.60


# =========================================================
# LOAD MODEL
# =========================================================

@st.cache_resource
def load_model():

    return joblib.load(MODEL_PATH)


try:

    if not MODEL_PATH.exists():

        st.error(
            f"Model file not found: {MODEL_PATH}"
        )

        st.stop()

    model = load_model()

except Exception as e:

    st.error(f"Unable to load model: {e}")

    st.stop()


# =========================================================
# LOAD SHAP EXPLAINER
# =========================================================

@st.cache_resource
def load_shap_explainer():

    classifier = model.named_steps["classifier"]

    explainer = shap.TreeExplainer(classifier)

    return explainer


# =========================================================
# FEATURE ENGINEERING
# =========================================================

def engineer_features(df):

    df = df.copy()

    # Average charges
    df["AverageCharges"] = np.where(
        df["tenure"] > 0,
        df["TotalCharges"] / df["tenure"],
        0
    )

    # Number of subscribed services
    service_columns = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]

    df["ServicesCount"] = (
        df[service_columns] == "Yes"
    ).sum(axis=1)

    # Tenure groups
    df["TenureGroup"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 36, 72],
        labels=["New", "Medium", "Long-term"]
    )

    # Month-to-month indicator
    df["IsMonthToMonth"] = (
        df["Contract"] == "Month-to-month"
    ).astype(int)

    return df

# =========================================================
# BATCH CSV VALIDATION
# =========================================================

REQUIRED_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges"
]

CATEGORICAL_VALUES = {
    "gender": ["Female", "Male"],
    "SeniorCitizen": ["0", "1"],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["Yes", "No", "No internet service"],
    "OnlineBackup": ["Yes", "No", "No internet service"],
    "DeviceProtection": ["Yes", "No", "No internet service"],
    "TechSupport": ["Yes", "No", "No internet service"],
    "StreamingTV": ["Yes", "No", "No internet service"],
    "StreamingMovies": ["Yes", "No", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
}


def validate_batch_data(df):

    df = df.copy()

    # Check required columns
    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df.empty:
        raise ValueError("The uploaded CSV contains no customer records.")

    # Keep only required model features, preserving CustomerID if present
    customer_ids = (
        df["customerID"].copy()
        if "customerID" in df.columns
        else pd.Series(
            range(1, len(df) + 1),
            name="CustomerID"
        )
    )

    df = df[REQUIRED_COLUMNS].copy()

    # Clean categorical values
    for col, allowed_values in CATEGORICAL_VALUES.items():

        df[col] = df[col].astype("string").str.strip()

        invalid_values = (
            df[col].isna()
            | ~df[col].isin(allowed_values)
        )

        if invalid_values.any():
            examples = df.loc[invalid_values, col].head(5).tolist()

            raise ValueError(
                f"Invalid values in '{col}'. "
                f"Examples: {examples}. "
                f"Allowed values: {allowed_values}"
            )

    # Convert numeric columns
    numeric_columns = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    # Handle blank TotalCharges for new customers
    blank_total = df["TotalCharges"].isna()

    valid_new_customer = (
        blank_total & (df["tenure"] == 0)
    )

    df.loc[valid_new_customer, "TotalCharges"] = 0

    # Reject remaining missing numeric values
    if df[numeric_columns].isna().any().any():
        raise ValueError(
            "Numeric columns contain missing or invalid values."
        )

    # Validate ranges
    if not df["tenure"].between(0, 72).all():
        raise ValueError("Tenure must be between 0 and 72 months.")

    if (df["MonthlyCharges"] < 0).any():
        raise ValueError("MonthlyCharges cannot be negative.")

    if (df["MonthlyCharges"] > 200).any():
        raise ValueError("MonthlyCharges cannot exceed 200.")

    if (df["TotalCharges"] < 0).any():
        raise ValueError("TotalCharges cannot be negative.")

    # Validate service combinations
    invalid_phone = (
        (df["PhoneService"] == "No")
        & (df["MultipleLines"] != "No phone service")
    )

    if invalid_phone.any():
        raise ValueError(
            "Customers without phone service must have "
            "'No phone service' in MultipleLines."
        )

    internet_columns = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]

    no_internet = df["InternetService"] == "No"

    for col in internet_columns:

        invalid_internet = (
            no_internet
            & (df[col] != "No internet service")
        )

        if invalid_internet.any():
            raise ValueError(
                f"Customers without internet must have "
                f"'No internet service' in {col}."
            )

    df["SeniorCitizen"] = df["SeniorCitizen"].astype(str)

    return df, customer_ids
# =========================================================
# PREDICTION
# =========================================================

def predict_churn(customer_data):

    processed_data = engineer_features(customer_data)

    probability = model.predict_proba(
        processed_data
    )[0, 1]

    prediction = int(
        probability >= PREDICTION_THRESHOLD
    )

    return probability, prediction


# =========================================================
# RISK CLASSIFICATION
# =========================================================

def classify_risk(probability):

    if probability >= HIGH_RISK_THRESHOLD:

        return "High Risk"

    elif probability >= PREDICTION_THRESHOLD:

        return "Medium Risk"

    else:

        return "Low Risk"


# =========================================================
# RETENTION RECOMMENDATIONS
# =========================================================

def get_recommendations(customer, risk):

    recommendations = []

    if customer["Contract"].iloc[0] == "Month-to-month":

        recommendations.append(
            "Offer an incentive to switch to a longer-term contract."
        )

    if customer["tenure"].iloc[0] <= 12:

        recommendations.append(
            "Provide onboarding support and early customer engagement."
        )

    if customer["TechSupport"].iloc[0] == "No":

        recommendations.append(
            "Consider offering a technical support package."
        )

    if customer["OnlineSecurity"].iloc[0] == "No":

        recommendations.append(
            "Offer an online security service bundle."
        )

    if customer["MonthlyCharges"].iloc[0] > 70:

        recommendations.append(
            "Review the customer's monthly bill and suggest suitable pricing plans."
        )

    if customer["PaymentMethod"].iloc[0] == "Electronic check":

        recommendations.append(
            "Encourage automatic payment methods."
        )

    if not recommendations:

        recommendations.append(
            "Maintain regular engagement and monitor customer satisfaction."
        )

    if risk == "High Risk":

        recommendations.insert(
            0,
            "Prioritize this customer for immediate retention outreach."
        )

    elif risk == "Medium Risk":

        recommendations.insert(
            0,
            "Schedule proactive follow-up to understand potential concerns."
        )

    return recommendations


# =========================================================
# SHAP EXPLANATION
# =========================================================

def explain_prediction(customer_data):

    # Apply the trained preprocessing pipeline
    preprocessor = model.named_steps["preprocessor"]

    transformed_data = preprocessor.transform(
        customer_data
    )

    feature_names = preprocessor.get_feature_names_out()

    # Convert to dense array if necessary
    if hasattr(transformed_data, "toarray"):

        transformed_data = transformed_data.toarray()

    transformed_df = pd.DataFrame(
        transformed_data,
        columns=feature_names
    )

    # Get cached SHAP explainer
    explainer = load_shap_explainer()

    # Calculate SHAP values
    shap_values = explainer.shap_values(
        transformed_df,
        check_additivity=False
    )

    # Handle different SHAP output formats
    if isinstance(shap_values, list):

        values = shap_values[1][0]

    elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:

        values = shap_values[0, :, 1]

    else:

        values = shap_values[0]

    # Get baseline value
    base_value = explainer.expected_value

    if isinstance(base_value, (list, np.ndarray)):

        base_value = np.asarray(base_value).flatten()[-1]

    # Create SHAP Explanation object
    explanation = shap.Explanation(
        values=values,
        base_values=base_value,
        data=transformed_df.iloc[0].values,
        feature_names=feature_names
    )

    return explanation


# =========================================================
# AUTOMATIC SCROLLING
# =========================================================

# =========================================================
# AUTOMATIC SCROLLING
# =========================================================

def scroll_to_results():

    st.components.v1.html(
        """
        <script>
        function scrollToPrediction() {

            const parentDoc = window.parent.document;

            const target = parentDoc.querySelector(
                '#prediction-results'
            );

            if (target) {

                target.scrollIntoView({
                    behavior: 'smooth',
                    block: 'start'
                });

                return true;
            }

            return false;
        }

        let attempts = 0;

        const interval = setInterval(function() {

            attempts++;

            if (scrollToPrediction() || attempts >= 20) {
                clearInterval(interval);
            }

        }, 200);

        </script>
        """,
        height=1
    )

# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.title("📊 Customer Churn")

st.sidebar.write(
    "An ML-powered application to estimate customer churn probability."
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Project Overview",
        "Customer Prediction",
        "Batch CSV Prediction"
    ]
)

st.sidebar.divider()

st.sidebar.caption("Model: Gradient Boosting")
st.sidebar.caption("Imbalance Handling: SMOTE")
st.sidebar.caption("Decision Threshold: 0.47")


# =========================================================
# PROJECT OVERVIEW
# =========================================================

if page == "Project Overview":

    st.title("Customer Churn Prediction")

    st.subheader(
        "Predict customer churn using Machine Learning"
    )

    st.write(
        """
        Customer churn occurs when customers stop using a company's
        products or services.

        This application uses a trained machine learning model to
        estimate the probability that a customer will leave the service.
        """
    )

    st.divider()

    # MODEL OVERVIEW
    st.header("Model Overview")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Selected Model",
            "Gradient Boosting"
        )

    with col2:

        st.metric(
            "Imbalance Handling",
            "SMOTE"
        )

    with col3:

        st.metric(
            "Decision Threshold",
            "0.47"
        )

    st.divider()

    # RISK CLASSIFICATION
    st.header("Risk Classification")

    risk_col1, risk_col2, risk_col3 = st.columns(3)

    with risk_col1:

        st.success("Low Risk")

        st.write(
            "Churn probability below 47%."
        )

    with risk_col2:

        st.warning("Medium Risk")

        st.write(
            "Churn probability from 47% to below 60%."
        )

    with risk_col3:

        st.error("High Risk")

        st.write(
            "Churn probability of 60% or higher."
        )

    st.info(
        """
        The prediction threshold is 0.47.

        Customers with a predicted churn probability of 47% or higher
        are classified as potential churners.

        Risk levels provide an additional grouping of these probabilities.
        """
    )

    st.divider()

    # PROJECT CAPABILITIES
    st.header("Project Capabilities")

    cap1, cap2 = st.columns(2)

    with cap1:

        st.markdown("### Customer Analysis")

        st.write(
            """
            - Customer tenure analysis
            - Contract and payment information
            - Service subscription analysis
            - Monthly and total charges
            """
        )

    with cap2:

        st.markdown("### Machine Learning")

        st.write(
            """
            - Customer churn probability prediction
            - Risk classification
            - Retention recommendations
            - SHAP-based model explanations
            """
        )

    st.divider()

    # MODEL EVALUATION
    st.header("Model Evaluation")

    st.write(
        """
        The selected Gradient Boosting model was evaluated on an
        independent test dataset.

        The threshold was selected using out-of-fold predictions
        generated from the training data.
        """
    )

    metric_col1, metric_col2, metric_col3 = st.columns(3)

    with metric_col1:

        st.metric(
            "Test Accuracy",
            "77.29%"
        )

    with metric_col2:

        st.metric(
            "Test Precision",
            "55.82%"
        )

    with metric_col3:

        st.metric(
            "Test Recall",
            "69.25%"
        )

    metric_col4, metric_col5, metric_col6 = st.columns(3)

    with metric_col4:

        st.metric(
            "Test F1 Score",
            "61.81%"
        )

    with metric_col5:

        st.metric(
            "ROC-AUC",
            "84.15%"
        )

    with metric_col6:

        st.metric(
            "PR-AUC",
            "64.80%"
        )

    st.caption(
        "Metrics correspond to the selected model at the 0.47 threshold."
    )


# =========================================================
# CUSTOMER PREDICTION
# =========================================================

elif page == "Customer Prediction":

    st.title("Customer Churn Prediction")

    st.write(
        "Enter the customer's details below to estimate their churn risk."
    )

    st.divider()

    with st.form("customer_prediction_form"):

        # PERSONAL INFORMATION
        st.header("1. Customer Information")

        col1, col2, col3 = st.columns(3)

        with col1:

            gender = st.selectbox(
                "Gender",
                ["Female", "Male"]
            )

        with col2:

            senior_citizen = st.selectbox(
                "Senior Citizen",
                ["0", "1"]
            )

        with col3:

            partner = st.selectbox(
                "Has Partner?",
                ["Yes", "No"]
            )

        col1, col2 = st.columns(2)

        with col1:

            dependents = st.selectbox(
                "Has Dependents?",
                ["Yes", "No"]
            )

        with col2:

            tenure = st.number_input(
                "Tenure (months)",
                min_value=0,
                max_value=72,
                value=12
            )

        st.divider()

        # PHONE SERVICES
        st.header("2. Phone Services")

        col1, col2 = st.columns(2)

        with col1:

            phone_service = st.selectbox(
                "Phone Service",
                ["Yes", "No"]
            )

        with col2:

            if phone_service == "Yes":

                multiple_lines = st.selectbox(
                    "Multiple Lines",
                    ["Yes", "No"]
                )

            else:

                multiple_lines = "No phone service"

                st.selectbox(
                    "Multiple Lines",
                    ["No phone service"],
                    disabled=True
                )

        st.divider()

        # INTERNET SERVICES
        st.header("3. Internet Services")

        internet_service = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        if internet_service != "No":

            col1, col2, col3 = st.columns(3)

            with col1:

                online_security = st.selectbox(
                    "Online Security",
                    ["Yes", "No"]
                )

                online_backup = st.selectbox(
                    "Online Backup",
                    ["Yes", "No"]
                )

            with col2:

                device_protection = st.selectbox(
                    "Device Protection",
                    ["Yes", "No"]
                )

                tech_support = st.selectbox(
                    "Tech Support",
                    ["Yes", "No"]
                )

            with col3:

                streaming_tv = st.selectbox(
                    "Streaming TV",
                    ["Yes", "No"]
                )

                streaming_movies = st.selectbox(
                    "Streaming Movies",
                    ["Yes", "No"]
                )

        else:

            online_security = "No internet service"
            online_backup = "No internet service"
            device_protection = "No internet service"
            tech_support = "No internet service"
            streaming_tv = "No internet service"
            streaming_movies = "No internet service"

            st.info(
                "Internet-related services are automatically set to "
                "'No internet service'."
            )

        st.divider()

        # ACCOUNT INFORMATION
        st.header("4. Account Information")

        col1, col2 = st.columns(2)

        with col1:

            contract = st.selectbox(
                "Contract Type",
                [
                    "Month-to-month",
                    "One year",
                    "Two year"
                ]
            )

            paperless_billing = st.selectbox(
                "Paperless Billing",
                ["Yes", "No"]
            )

        with col2:

            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

            monthly_charges = st.number_input(
                "Monthly Charges",
                min_value=0.0,
                max_value=200.0,
                value=70.0,
                step=1.0
            )

        total_charges = st.number_input(
            "Total Charges",
            min_value=0.0,
            max_value=10000.0,
            value=float(tenure * monthly_charges),
            step=10.0
        )

        st.divider()

        submitted = st.form_submit_button(
            "Predict Customer Churn",
            use_container_width=True
        )

    # =====================================================
    # GENERATE PREDICTION
    # =====================================================

    if submitted:

        customer_data = pd.DataFrame({

            "gender": [gender],

            "SeniorCitizen": [senior_citizen],

            "Partner": [partner],

            "Dependents": [dependents],

            "tenure": [tenure],

            "PhoneService": [phone_service],

            "MultipleLines": [multiple_lines],

            "InternetService": [internet_service],

            "OnlineSecurity": [online_security],

            "OnlineBackup": [online_backup],

            "DeviceProtection": [device_protection],

            "TechSupport": [tech_support],

            "StreamingTV": [streaming_tv],

            "StreamingMovies": [streaming_movies],

            "Contract": [contract],

            "PaperlessBilling": [paperless_billing],

            "PaymentMethod": [payment_method],

            "MonthlyCharges": [monthly_charges],

            "TotalCharges": [total_charges]

        })

        try:

            probability, prediction = predict_churn(
                customer_data
            )

            risk = classify_risk(probability)

            # ---------------------------------------------
            # PREDICTION RESULTS
            # ---------------------------------------------

            st.markdown(
                '<div id="prediction-results"></div>',
                unsafe_allow_html=True
            )

            st.header("Prediction Results")

            result_col1, result_col2 = st.columns(2)

            with result_col1:

                st.metric(
                    "Churn Probability",
                    f"{probability * 100:.2f}%"
                )

                st.progress(float(probability))

            with result_col2:

                st.metric(
                    "Risk Classification",
                    risk
                )

                if prediction == 1:

                    st.error("Potential Churner")

                else:

                    st.success("Potentially Retained Customer")

            # ---------------------------------------------
            # INTERPRETATION
            # ---------------------------------------------

            st.subheader("Prediction Interpretation")

            if risk == "High Risk":

                st.error(
                    "This customer has a high predicted churn probability. "
                    "Immediate retention action is recommended."
                )

            elif risk == "Medium Risk":

                st.warning(
                    "This customer has a moderate predicted churn probability. "
                    "Proactive engagement may help reduce churn risk."
                )

            else:

                st.success(
                    "This customer has a relatively low predicted churn probability."
                )

            # ---------------------------------------------
            # CUSTOMER SUMMARY
            # ---------------------------------------------

            st.divider()

            st.subheader("Customer Summary")

            summary_col1, summary_col2, summary_col3 = st.columns(3)

            with summary_col1:

                st.metric(
                    "Tenure",
                    f"{tenure} months"
                )

            with summary_col2:

                st.metric(
                    "Monthly Charges",
                    f"${monthly_charges:.2f}"
                )

            with summary_col3:

                st.metric(
                    "Total Charges",
                    f"${total_charges:.2f}"
                )

            st.write(f"**Contract:** {contract}")

            st.write(f"**Internet Service:** {internet_service}")

            st.write(f"**Payment Method:** {payment_method}")

            # ---------------------------------------------
            # RETENTION RECOMMENDATIONS
            # ---------------------------------------------

            st.divider()

            st.subheader("Suggested Retention Actions")

            recommendations = get_recommendations(
                customer_data,
                risk
            )

            for recommendation in recommendations:

                st.markdown(
                    f"- {recommendation}"
                )

            # ---------------------------------------------
            # SHAP EXPLANATION
            # ---------------------------------------------

            st.divider()

            st.header("Why This Prediction?")

            st.write(
                """
                SHAP (SHapley Additive exPlanations) explains how
                individual customer features influence the model's output.

                Positive SHAP values push the prediction towards churn,
                while negative values push it away from churn.
                """
            )

            with st.spinner("Generating SHAP explanation..."):

                explanation = explain_prediction(
                    engineer_features(customer_data)
                )

            st.subheader("Individual Customer Explanation")

            # Render the SHAP waterfall plot in a dedicated Matplotlib figure.
            # SHAP creates/manages its own axes, so do not create an empty
            # figure before calling shap.plots.waterfall().
            try:
                plt.close("all")

                shap.plots.waterfall(
                    explanation,
                    max_display=10,
                    show=False
                )

                # SHAP's waterfall plot is drawn on Matplotlib's current figure.
                fig = plt.gcf()

                if not fig.axes:
                    raise RuntimeError(
                        "SHAP did not create a Matplotlib plot. "
                        "Please check the SHAP explanation values."
                    )

                # Force Matplotlib to finish drawing before Streamlit renders it.
                fig.canvas.draw()

                st.pyplot(
                    fig,
                    clear_figure=True,
                    use_container_width=True
                )

            except Exception as shap_error:
                st.error("The prediction was generated, but the SHAP plot could not be displayed.")
                st.exception(shap_error)

            finally:
                # Prevent figures from accumulating across Streamlit reruns.
                plt.close("all")

            st.caption(
                "SHAP values explain contributions to the model's raw output "
                "(not direct percentage changes in churn probability)."
            )

            # ---------------------------------------------
            # CSV DOWNLOAD
            # ---------------------------------------------

            st.divider()

            st.subheader("Download Prediction")

            result_data = customer_data.copy()

            result_data["ChurnProbability"] = probability

            result_data["PredictedChurn"] = prediction

            result_data["RiskClassification"] = risk

            csv = result_data.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="Download Prediction as CSV",
                data=csv,
                file_name="customer_churn_prediction.csv",
                mime="text/csv",
                use_container_width=True
            )

            # ---------------------------------------------
            # AUTOMATIC SCROLL
            # ---------------------------------------------

            scroll_to_results()

        except Exception as e:

            st.error(
                f"An error occurred while generating the prediction: {e}"
            )
# =========================================================
# BATCH CSV PREDICTION
# =========================================================

elif page == "Batch CSV Prediction":

    st.title("Batch Customer Churn Prediction")

    st.write(
        """
        Upload a CSV containing multiple customer records.
        The application will estimate churn probability and
        classify each customer according to their risk level.
        """
    )

    st.divider()

    st.header("Upload Customer Data")

    st.info(
        """
        Your CSV must contain the 19 original customer features
        used during model training.

        An optional customerID column can also be included.
        """
    )

    # Downloadable input template
    template = pd.DataFrame({
        "gender": ["Female"],
        "SeniorCitizen": [0],
        "Partner": ["Yes"],
        "Dependents": ["No"],
        "tenure": [12],
        "PhoneService": ["Yes"],
        "MultipleLines": ["No"],
        "InternetService": ["DSL"],
        "OnlineSecurity": ["No"],
        "OnlineBackup": ["Yes"],
        "DeviceProtection": ["No"],
        "TechSupport": ["No"],
        "StreamingTV": ["Yes"],
        "StreamingMovies": ["No"],
        "Contract": ["Month-to-month"],
        "PaperlessBilling": ["Yes"],
        "PaymentMethod": ["Electronic check"],
        "MonthlyCharges": [70.0],
        "TotalCharges": [840.0]
    })

    st.download_button(
        label="Download Sample CSV Template",
        data=template.to_csv(index=False).encode("utf-8"),
        file_name="customer_churn_template.csv",
        mime="text/csv"
    )

    st.divider()

    uploaded_file = st.file_uploader(
        "Upload Customer CSV",
        type=["csv"],
        key="batch_csv_uploader"
    )

    if uploaded_file is not None:

        try:

            raw_data = pd.read_csv(uploaded_file)

            st.subheader("Uploaded Data Preview")

            st.write(
                f"Total customer records: {len(raw_data)}"
            )

            st.dataframe(
                raw_data.head(10),
                use_container_width=True
            )

            st.divider()

            if st.button(
                "Generate Batch Predictions",
                use_container_width=True
            ):

                with st.spinner(
                    "Validating customer data and generating predictions..."
                ):

                    validated_data, customer_ids = (
                        validate_batch_data(raw_data)
                    )

                    # Apply the exact feature engineering used in training
                    processed_data = engineer_features(
                        validated_data
                    )

                    # Predict probabilities for all customers
                    probabilities = model.predict_proba(
                        processed_data
                    )[:, 1]

                    # Apply the selected threshold
                    predictions = (
                        probabilities >= PREDICTION_THRESHOLD
                    ).astype(int)

                    # Classify risk
                    risk_levels = [
                        classify_risk(prob)
                        for prob in probabilities
                    ]

                    # Construct results
                    results = validated_data.copy()

                    results.insert(
                        0,
                        "CustomerID",
                        customer_ids.values
                    )

                    results["ChurnProbability"] = (
                        probabilities
                    )

                    results["PredictedChurn"] = predictions

                    results["Prediction"] = np.where(
                        predictions == 1,
                        "Churn",
                        "No Churn"
                    )

                    results["RiskClassification"] = (
                        risk_levels
                    )

                st.success(
                    "Batch predictions generated successfully!"
                )

                # -----------------------------------------
                # SUMMARY METRICS
                # -----------------------------------------

                st.header("Batch Prediction Summary")

                total_customers = len(results)

                predicted_churners = int(
                    (results["PredictedChurn"] == 1).sum()
                )

                predicted_retained = (
                    total_customers - predicted_churners
                )

                high_risk = int(
                    (results["RiskClassification"] == "High Risk").sum()
                )

                medium_risk = int(
                    (results["RiskClassification"] == "Medium Risk").sum()
                )

                low_risk = int(
                    (results["RiskClassification"] == "Low Risk").sum()
                )

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Total Customers",
                    total_customers
                )

                col2.metric(
                    "Predicted Churners",
                    predicted_churners
                )

                col3.metric(
                    "Predicted Retained",
                    predicted_retained
                )

                col4, col5, col6 = st.columns(3)

                col4.metric(
                    "High Risk",
                    high_risk
                )

                col5.metric(
                    "Medium Risk",
                    medium_risk
                )

                col6.metric(
                    "Low Risk",
                    low_risk
                )

                st.divider()

                # -----------------------------------------
                # PREDICTION DISTRIBUTION
                # -----------------------------------------

                st.header("Risk Distribution")

                risk_distribution = pd.DataFrame({
                    "Risk Level": [
                        "High Risk",
                        "Medium Risk",
                        "Low Risk"
                    ],
                    "Customers": [
                        high_risk,
                        medium_risk,
                        low_risk
                    ]
                })

                st.bar_chart(
                    risk_distribution.set_index("Risk Level")
                )

                st.divider()

                # -----------------------------------------
                # COMPLETE PREDICTION RESULTS
                # -----------------------------------------

                st.header("Customer Prediction Results")

                display_results = results.copy()

                display_results["ChurnProbability"] = (
                    display_results["ChurnProbability"] * 100
                ).round(2)

                display_results = display_results.rename(
                    columns={
                        "ChurnProbability": "Churn Probability (%)"
                    }
                )

                st.dataframe(
                    display_results,
                    use_container_width=True,
                    hide_index=True
                )

                # -----------------------------------------
                # HIGH-RISK CUSTOMERS
                # -----------------------------------------

                st.divider()

                st.header("High-Risk Customers")

                high_risk_customers = results[
                    results["RiskClassification"] == "High Risk"
                ].copy()

                if not high_risk_customers.empty:

                    high_risk_display = high_risk_customers[
                        [
                            "CustomerID",
                            "tenure",
                            "Contract",
                            "MonthlyCharges",
                            "RiskClassification",
                            "ChurnProbability"
                        ]
                    ].copy()

                    high_risk_display["ChurnProbability"] *= 100

                    high_risk_display = high_risk_display.rename(
                        columns={
                            "ChurnProbability": "Churn Probability (%)"
                        }
                    )

                    st.dataframe(
                        high_risk_display,
                        use_container_width=True,
                        hide_index=True
                    )

                else:

                    st.success(
                        "No high-risk customers were identified."
                    )

                # -----------------------------------------
                # DOWNLOAD RESULTS
                # -----------------------------------------

                st.divider()

                st.header("Download Batch Predictions")

                csv_output = results.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    label="Download All Predictions as CSV",
                    data=csv_output,
                    file_name="batch_churn_predictions.csv",
                    mime="text/csv",
                    use_container_width=True
                )

        except Exception as e:

            st.error(
                f"Unable to process the uploaded CSV: {e}"
            )

# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "Customer Churn Prediction | Machine Learning Project"
)