# AI-Powered Patient Readmission Risk Prediction and Clinical Analytics Platform

## Project Overview

This project develops an end-to-end machine learning platform to predict hospital readmission risk among diabetic patients.

It uses patient admission records to classify readmission outcomes into three categories:

- **NO** – No readmission
- **>30** – Readmitted after 30 days
- **<30** – Readmitted within 30 days

The platform integrates machine learning, model tracking, API development, interactive visualization, and Docker deployment.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- MLflow
- FastAPI
- Streamlit
- Docker
- Git and GitHub

## Machine Learning Models

The project explores multiple classification algorithms:

- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- XGBoost

Models are evaluated using accuracy, precision, recall, F1-score, and confusion matrices. Macro F1-score is used to compare performance across the three classes.

## Project Features

## Application Screenshot

![Patient Readmission Prediction Streamlit Application](images/streamlit_app.png)

- Data preprocessing and exploratory data analysis
- Machine learning model training and evaluation
- MLflow experiment tracking
- Best model selection
- FastAPI prediction backend
- Streamlit interactive user interface
- Docker-based deployment

## Project Structure

```text
Patient_Readmission_Prediction/
│
├── backend/
│   ├── Dockerfile
│   └── app/
│       └── main.py
│
├── frontend/
│   ├── Dockerfile
│   └── app.py
│
├── models/
├── src/
├── Patient_Readmission_Prediction.ipynb
├── sample_patient.json
├── requirements.txt
├── docker-compose.yml
└── README.md
```

## Running the Application

### Prerequisites

- Docker Desktop
- Git

### Run with Docker Compose

Clone the repository:

```bash
git clone https://github.com/nidhidinu123-tech/AI-Patient-Readmission-Prediction.git
```

Navigate into the project folder:

```bash
cd AI-Patient-Readmission-Prediction
```

Start the application:

```bash
docker compose up --build
```

### Access the Applications

- **Streamlit Frontend:** http://localhost:8501
- **FastAPI Backend:** http://localhost:8001
- **FastAPI Documentation:** http://localhost:8001/docs

## Dataset

The project uses the Diabetes 130-US Hospitals dataset.

The original dataset is not included in this repository.

## Disclaimer

This project is developed for educational and research purposes. Predictions are not intended to replace professional medical judgment or clinical diagnosis.

## Author

**Nidhi Dinu**

GitHub: [nidhidinu123-tech](https://github.com/nidhidinu123-tech)