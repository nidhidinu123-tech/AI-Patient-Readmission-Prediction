import streamlit as st
import requests
import joblib
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parents[1]

# Load categorical values used during model training
categories = joblib.load(
    BASE_DIR / "models" / "categorical_categories.joblib"
)

# Page configuration
st.set_page_config(
    page_title="Patient Readmission Prediction",
    page_icon="🏥",
    layout="wide"
)

# Application title
st.title("🏥 AI-Powered Patient Readmission Risk Prediction")

st.write(
    "Predict the likelihood of hospital readmission "
    "using machine learning."
)

# API URL
API_URL =  "http://backend:8001/predict"

st.info("Patient Readmission Prediction System")
st.header("Patient Information")

# Patient information form
with st.form("patient_form"):

    # Demographic Information
    st.subheader("Demographic Information")

    col1, col2 = st.columns(2)

    with col1:
        race = st.selectbox(
            "Race",
            ["Caucasian", "AfricanAmerican", "Asian",
             "Hispanic", "Other", "Unknown"]
        )

        gender = st.selectbox(
            "Gender",
            ["Female", "Male", "Unknown/Invalid"]
        )

        age = st.selectbox(
            "Age Group",
            ["[0-10)", "[10-20)", "[20-30)", "[30-40)",
             "[40-50)", "[50-60)", "[60-70)", "[70-80)",
             "[80-90)", "[90-100)"]
        )

    with col2:
        time_in_hospital = st.number_input(
            "Time in Hospital (days)",
            min_value=1,
            max_value=14,
            value=1
        )

        num_lab_procedures = st.number_input(
            "Number of Lab Procedures",
            min_value=0,
            value=1
        )

        num_procedures = st.number_input(
            "Number of Procedures",
            min_value=0,
            value=1
        )

        num_medications = st.number_input(
            "Number of Medications",
            min_value=0,
            value=1
        )

    # Additional Numerical Information
    st.subheader("Additional Numerical Information")

    col3, col4 = st.columns(2)

    with col3:
        number_outpatient = st.number_input(
            "Number of Outpatient Visits",
            min_value=0,
            value=0
        )

        number_emergency = st.number_input(
            "Number of Emergency Visits",
            min_value=0,
            value=0
        )

    with col4:
        number_inpatient = st.number_input(
            "Number of Inpatient Visits",
            min_value=0,
            value=0
        )

        number_diagnoses = st.number_input(
            "Number of Diagnoses",
            min_value=1,
            value=1
        )

    # Additional Categorical Medical Information
    st.subheader("Additional Medical Information")

    categorical_inputs = {}

    for column, options in categories.items():

        if column not in ["race", "gender", "age"]:

            categorical_inputs[column] = st.selectbox(
                column.replace("_", " ").title(),
                options=list(options)
            )

    # Admission Information
    st.subheader("Admission Information")

    col5, col6, col7 = st.columns(3)

    with col5:
        admission_type_id = st.number_input(
            "Admission Type ID",
            min_value=1,
            value=1
        )

    with col6:
        discharge_disposition_id = st.number_input(
            "Discharge Disposition ID",
            min_value=1,
            value=1
        )

    with col7:
        admission_source_id = st.number_input(
            "Admission Source ID",
            min_value=1,
            value=1
        )

    # Submit button
    submitted = st.form_submit_button(
        "Predict Readmission Risk"
    )

# Process prediction after form submission
if submitted:

    # Collect all patient information
    patient_data = {
        "race": race,
        "gender": gender,
        "age": age,

        **categorical_inputs,

        "time_in_hospital": time_in_hospital,
        "num_lab_procedures": num_lab_procedures,
        "num_procedures": num_procedures,
        "num_medications": num_medications,
        "number_outpatient": number_outpatient,
        "number_emergency": number_emergency,
        "number_inpatient": number_inpatient,
        "number_diagnoses": number_diagnoses,

        "admission_type_id": admission_type_id,
        "discharge_disposition_id": discharge_disposition_id,
        "admission_source_id": admission_source_id
    }

    try:
        response = requests.post(
            API_URL,
            json=patient_data,
            timeout=30
        )

        if response.status_code == 200:

            result = response.json()

            st.success("Prediction completed successfully!")

            st.subheader("Readmission Prediction")

            st.write(
                "Predicted Readmission:",
                result["predicted_readmission"]
            )

            st.subheader("Class Probabilities")

            probabilities = result["class_probabilities"]

            for class_name, probability in probabilities.items():

                st.write(
                    f"{class_name}: {probability * 100:.2f}%"
                )

                st.progress(float(probability))

        else:
            st.error(
                f"API Error: {response.status_code}"
            )
            st.write(response.text)

    except requests.exceptions.ConnectionError:
        st.error(
            "Could not connect to the FastAPI backend. "
            "Please make sure the backend server is running."
        )

    except requests.exceptions.Timeout:
        st.error("The prediction request timed out.")

    except Exception as e:
        st.error(f"An unexpected error occurred: {e}")

