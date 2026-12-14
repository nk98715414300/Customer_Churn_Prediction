import streamlit as st
import pandas as pd
import joblib

# load saved model
model_data = joblib.load("customer_churn_model.pkl")

loaded_model = model_data["model"]
saved_threshold = model_data["thresholds"]

# page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom dashboard styling
st.markdown("""
<style>
    .main {
        background-color: #f5f7fb;
    }
    
    h1 {
        color: #1e293b;
        font-weight: 700;
    }
    
    h2, h3 {
        color: #334155;
    }
    
    div.stButton > button {
        background-color: #2563eb;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 10px 24px;
        font-weight: bold;
    }
    
    div.stButton > button:hover {
        background-color: #1d4ed8;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.title("Customer Churn Analytics Dashboard")
st.markdown(
    "Analyze customer information and estimate "
    "the likelihood of customer churn."
)

st.divider()

# Customer details form
st.subheader("Enter Customer Details")

with st.form("customer_form"):

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("Senior Citizen", [0, 1])
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.number_input("Tenure (months)", 0, 100, 12)
        phone = st.selectbox("Phone Service", ["Yes", "No"])
        multiple = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
        internet = st.selectbox("Internet Service", ["DSL", "Fibere optic", "No"])
        security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
        backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])

        with col2:
            protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
            support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
            tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
            movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
            contract = st.selectbox("Contract", ["month-to-month", "one year", "two year"])
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer(automatic)", "Credit card(automatic)"])
            monthly = st.number_input("Monthly Charges", min_value=0.0, value=70.0)
            total = st.number_input("Total Charges", min_value=0.0, value=840.0)

        submitted = st.form_submit_button("Predict Churn")

if submitted:

    customer = {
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
    }

    customer_df = pd.DataFrame([customer])

    probability = loaded_model.predict_proba(customer_df)[0][1]

    if probability < 0.30:
        risk_level = "Low Risk"
    elif probability < 0.60:
        risk_level = "Medium Risk"
    else:
        risk_level = "High Risk"
        
    st.divider()
    st.subheader("Prediction Result")

    st.metric(
        label="Churn Probability",
        value=f"{probability:.2%}"
    )

    # Visual probability bar
    st.progress(float(probability))
    st.subheader("Customer Risk Level")
    st.write(risk_level)

    # Compare probability with threshold

    if probability >= saved_threshold:
        st.error("Customer may Churn")
    else:
        st.success("Customer may Stay")

    
    st.write(
        f"Prediction Threshold: {saved_threshold:.2%}"
    )

    st.info(
        "This is an ML-based estimate, not a guarantee "
                "of customer behaviour."
    )