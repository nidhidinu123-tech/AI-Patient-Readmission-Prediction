import mlflow
import mlflow.xgboost
import joblib

from pathlib import Path


# 1. Project directory
BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_DIR = BASE_DIR / "models"


# 2. MLflow configuration
TRACKING_URI = f"sqlite:///{(BASE_DIR / 'mlflow.db').as_posix()}"

mlflow.set_tracking_uri(TRACKING_URI)

mlflow.set_experiment("Patient_Readmission_Prediction")


# 3. Load trained XGBoost model
model_path = MODEL_DIR / "best_model.joblib"

model = joblib.load(model_path)


# 4. Evaluation metrics
accuracy = 0.535603
macro_f1 = 0.458620


# 5. Start MLflow run
with mlflow.start_run(run_name="XGBoost"):

    # Log parameters
    mlflow.log_param("model_name", "XGBoost")
    mlflow.log_param("n_estimators", 100)
    mlflow.log_param("max_depth", 6)
    mlflow.log_param("learning_rate", 0.1)

    # Log metrics
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("macro_f1_score", macro_f1)

    # Log tags
    mlflow.set_tag("selection_metric", "macro_f1_score")
    mlflow.set_tag("metric_source", "previous_notebook_evaluation")

    # Log trained model
    mlflow.xgboost.log_model(
        xgb_model=model,
        name="model"
    )

    run_id = mlflow.active_run().info.run_id

    print("XGBoost model logged successfully!")
    print("Run ID:", run_id)


# 6. Register best model
model_uri = f"runs:/{run_id}/model"

registered_model = mlflow.register_model(
    model_uri=model_uri,
    name="Patient_Readmission_Best_Model"
)


# 7. Final output
print("\n===================================")
print("MODEL REGISTERED SUCCESSFULLY")
print("===================================")

print("Model: XGBoost")
print("Accuracy:", accuracy)
print("Macro F1-score:", macro_f1)
print("Registered Model:", registered_model.name)
print("Model Version:", registered_model.version)