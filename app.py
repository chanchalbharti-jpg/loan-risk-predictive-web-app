# ============================================================
# 04_predictive_model_web_app.py
# Simple Streamlit Web App for Predictive Model
# ============================================================

import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Loan Risk Prediction App", page_icon="🤖", layout="wide")

# ------------------------------------------------------------
# Simple login details
# ------------------------------------------------------------
USER_ID = "admin"
PASSWORD = "project123"


# ------------------------------------------------------------
# Login screen
# ------------------------------------------------------------
if "login" not in st.session_state:
    st.session_state.login = False

if st.session_state.login == False:
    st.title("🤖 Loan Risk Prediction Login")

    user = st.text_input("User ID")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        if user == USER_ID and password == PASSWORD:
            st.session_state.login = True
            st.rerun()
        else:
            st.error("Wrong user ID or password")

    st.stop()


# ------------------------------------------------------------
# Main app
# ------------------------------------------------------------
st.title("🤖 Predictive Model Web App")
st.write("Upload customer data and predict the Approved_Flag category.")

# Load trained model
model_file = joblib.load("model_pipeline.pkl")
pipeline = model_file["pipeline"]
label_encoder = model_file["label_encoder"]
feature_columns = model_file["feature_columns"]

# Show model performance
col1, col2, col3 = st.columns(3)
col1.metric("Accuracy", round(model_file["accuracy"], 4))
col2.metric("Macro F1", round(model_file["macro_f1"], 4))
col3.metric("Macro AUC", round(model_file["macro_auc"], 4))


# ------------------------------------------------------------
# Upload prediction file
# File should contain the model feature columns.
# It may contain PROSPECTID and Approved_Flag also; that is okay.
# ------------------------------------------------------------
uploaded_file = st.file_uploader("Upload Merged Customer Data CSV or Excel", type=["csv", "xlsx"])

if uploaded_file is not None:

    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

    st.subheader("Uploaded Data Preview")
    st.dataframe(df.head())

    missing_cols = [col for col in feature_columns if col not in df.columns]

    if missing_cols:
        st.error("Uploaded file is missing required columns:")
        st.write(missing_cols)
    else:
        X = df[feature_columns]

        pred_encoded = pipeline.predict(X)
        pred_label = label_encoder.inverse_transform(pred_encoded)
        confidence = pipeline.predict_proba(X).max(axis=1)

        result = df.copy()
        result["Predicted_Approved_Flag"] = pred_label
        result["Prediction_Confidence"] = confidence

        st.success("Prediction completed successfully.")

        st.subheader("Prediction Result")
        st.dataframe(result.head(50))

        csv_data = result.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Prediction Result CSV",
            data=csv_data,
            file_name="loan_prediction_result.csv",
            mime="text/csv"
        )

else:
    st.info("Please upload a merged customer data file for prediction.")


# Sidebar
st.sidebar.write("Logged in as: admin")
if st.sidebar.button("Logout"):
    st.session_state.login = False
    st.rerun()
