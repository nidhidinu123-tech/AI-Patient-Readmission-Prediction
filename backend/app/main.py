
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from pathlib import Path
import joblib
import pandas as pd
import numpy as np

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = BASE_DIR / "models"

# --------------------------------------------------
# 2. Load saved model and preprocessing files
# --------------------------------------------------

model = joblib.load(MODEL_DIR / "best_model.joblib")
scaler = joblib.load(MODEL_DIR / "scaler.joblib")

feature_columns = joblib.load(
    MODEL_DIR / "feature_columns.joblib"
)

categorical_categories = joblib.load(
    MODEL_DIR / "categorical_categories.joblib"
)

numerical_columns = joblib.load(
    MODEL_DIR / "numerical_columns.joblib"
)

label_encoder = joblib.load(
    MODEL_DIR / "label_encoder.joblib"
)

# --------------------------------------------------
# 3. Create FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="Patient Readmission Prediction API",
    description="AI-powered patient readmission risk prediction",
    version="1.0.0"
)

# --------------------------------------------------
# 4. Input validation
# --------------------------------------------------


class PatientData(BaseModel):

    admission_type_id: int
    discharge_disposition_id: int
    admission_source_id: int

    time_in_hospital: float
    num_lab_procedures: float
    num_procedures: float
    num_medications: float
    number_outpatient: float
    number_emergency: float
    number_inpatient: float
    number_diagnoses: float

    race: str
    gender: str
    age: str
    payer_code: str
    medical_specialty: str

    diag_1: str
    diag_2: str
    diag_3: str

    max_glu_serum: str
    A1Cresult: str

    metformin: str
    repaglinide: str
    nateglinide: str
    chlorpropamide: str
    glimepiride: str
    acetohexamide: str
    glipizide: str
    glyburide: str
    tolbutamide: str
    pioglitazone: str
    rosiglitazone: str
    acarbose: str
    miglitol: str
    troglitazone: str
    tolazamide: str
    examide: str
    citoglipton: str
    insulin: str

    glyburide_metformin: str = Field(alias="glyburide-metformin")
    glipizide_metformin: str = Field(alias="glipizide-metformin")
    glimepiride_pioglitazone: str = Field(alias="glimepiride-pioglitazone")
    metformin_rosiglitazone: str = Field(alias="metformin-rosiglitazone")
    metformin_pioglitazone: str = Field(alias="metformin-pioglitazone")

    change: str
    diabetesMed: str



# --------------------------------------------------
# 5. Health endpoint
# --------------------------------------------------

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "message": "Patient Readmission API is running"
    }


# --------------------------------------------------
# 6. Model information endpoint
# --------------------------------------------------

@app.get("/model-info")
def model_info():

    return {
        "model_name": type(model).__name__,
        "total_features": len(feature_columns),
        "classes": label_encoder.classes_.tolist(),
        "numerical_columns": numerical_columns
    }


# --------------------------------------------------
# 7. Prediction endpoint
# --------------------------------------------------

@app.post("/predict")
def predict_readmission(patient: PatientData):

    try:

        # Convert input into dictionary
        patient_data = patient.model_dump()

        # Restore original dataset column names
        rename_columns = {
            "glyburide_metformin": "glyburide-metformin",
            "glipizide_metformin": "glipizide-metformin",
            "glimepiride_pioglitazone": "glimepiride-pioglitazone",
            "metformin_rosiglitazone": "metformin-rosiglitazone",
            "metformin_pioglitazone": "metformin-pioglitazone"
        }

        patient_data = {
            rename_columns.get(key, key): value
            for key, value in patient_data.items()
        }

        # Create DataFrame
        input_df = pd.DataFrame([patient_data])

        # Convert numerical columns to numeric
        input_df[numerical_columns] = input_df[
            numerical_columns
        ].apply(pd.to_numeric)

        # Scale numerical columns
        input_df[numerical_columns] = scaler.transform(
            input_df[numerical_columns]
        )

        # One-hot encode categorical columns
        categorical_columns = list(categorical_categories.keys())

        input_encoded = pd.get_dummies(
            input_df,
            columns=categorical_columns
        )

        # Align with original training feature columns
        input_encoded = input_encoded.reindex(
            columns=feature_columns,
            fill_value=0
        )

        # Ensure correct feature order
        input_encoded = input_encoded.astype(float)

        # Final feature count validation
        if input_encoded.shape[1] != model.n_features_in_:
            raise ValueError(
                "Feature count does not match trained model."
            )

        # Generate prediction
        prediction = model.predict(input_encoded)[0]

        # Convert encoded prediction to original label
        predicted_label = label_encoder.inverse_transform(
            [int(prediction)]
        )[0]

        # Generate class probabilities
        probabilities = model.predict_proba(input_encoded)[0]

        class_probabilities = {
            label_encoder.inverse_transform([int(class_id)])[0]:
            round(float(probability), 4)
            for class_id, probability in zip(
                model.classes_,
                probabilities
            )
        }

        return {
            "predicted_readmission": predicted_label,
            "class_probabilities": class_probabilities
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
