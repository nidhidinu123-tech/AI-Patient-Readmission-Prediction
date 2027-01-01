import mlflow
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parents[1]

# MLflow tracking database
TRACKING_URI = f"sqlite:///{(BASE_DIR / 'mlflow.db').as_posix()}"

# Configure MLflow
mlflow.set_tracking_uri(TRACKING_URI)

# Create or select experiment
mlflow.set_experiment("Patient_Readmission_Prediction")

print("MLflow tracking configured successfully!")
print("Tracking URI:", mlflow.get_tracking_uri())

print(
    "Experiment:",
    mlflow.get_experiment_by_name(
        "Patient_Readmission_Prediction"
    ).name
)