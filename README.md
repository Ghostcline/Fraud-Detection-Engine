# Fraud Detection Engine

### An End-to-End Machine Learning System for Intelligent Credit Card Fraud Detection

<p align="center">
  <strong>From raw transaction data to model training, evaluation, decision optimization, REST API deployment, and interactive monitoring.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-orange" />
  <img src="https://img.shields.io/badge/Model-Random%20Forest-green" />
  <img src="https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi" />
  <img src="https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit" />
  <img src="https://img.shields.io/badge/Deployment-Docker-2496ED?logo=docker" />
  <img src="https://img.shields.io/badge/Tests-12%20Passed-brightgreen" />
</p>

<p align="center">
  <a href="#project-overview">Overview</a> •
  <a href="#system-architecture">Architecture</a> •
  <a href="#machine-learning-pipeline">ML Pipeline</a> •
  <a href="#model-performance">Results</a> •
  <a href="#dashboard-preview">Dashboard</a> •
  <a href="#api-documentation">API</a> •
  <a href="#getting-started">Getting Started</a>
</p>

---

## Project Overview

Fraud Detection Engine is an end-to-end machine learning application designed to identify potentially fraudulent credit card transactions.

The project goes beyond training a classification model. It implements a complete workflow covering data exploration, preprocessing, model experimentation, hyperparameter optimization, decision-threshold tuning, model evaluation, API development, automated testing, containerization, and an interactive dashboard.

A major challenge in fraud detection is the extreme imbalance between legitimate and fraudulent transactions. A model can achieve extremely high accuracy while failing to identify the transactions that matter most.

This project addresses that challenge by focusing on **Average Precision, Precision, Recall, F1-score, and business-oriented decision evaluation**, rather than relying on accuracy alone.

### Project Objectives

- Build a complete fraud detection pipeline.
- Investigate and handle highly imbalanced transaction data.
- Compare multiple classification algorithms.
- Optimize model hyperparameters using cross-validation.
- Select a model based on validation performance.
- Optimize the classification threshold based on a simplified cost analysis.
- Evaluate the final model on an independent test set.
- Build a reusable prediction engine.
- Expose predictions through a REST API.
- Containerize the API using Docker.
- Develop an interactive dashboard for transaction monitoring and model evaluation.
- Implement automated tests for core model and API functionality.

---

## System Architecture

The system is organized into two main stages: **Machine Learning Development** and **Application & Deployment**.

The ML workflow produces a selected model, which is then integrated into a reusable prediction engine and exposed through the API. The Streamlit dashboard communicates with the API to provide an interactive interface.

```mermaid
flowchart TB
    subgraph ML["MACHINE LEARNING DEVELOPMENT"]
        A["Transaction Dataset"] --> B["Exploratory Data Analysis"]
        B --> C["Data Preprocessing"]
        C --> D["Stratified Data Splitting"]
        D --> E["Model Training & Comparison"]
        E --> F["Hyperparameter Optimization"]
        F --> G["Threshold Optimization"]
        G --> H["Final Selected Model"]
    end

    subgraph APP["APPLICATION & DEPLOYMENT"]
        H --> I["Prediction Engine"]
        I --> J["FastAPI REST API"]
        J <--> K["Streamlit Dashboard"]
        K --> L["Transaction Prediction & Monitoring"]
    end

    subgraph QUALITY["QUALITY & DELIVERY"]
        M["Pytest Automated Tests"] -.-> J
        N["Docker Containerization"] -.-> J
    end
```

### Main Components

| Component | Responsibility |
|---|---|
| Notebooks | Data exploration, experimentation, and evaluation |
| `src/` | Reusable ML training, preprocessing, and prediction logic |
| `api/` | REST API and request validation |
| `dashboard/` | Interactive monitoring and transaction analysis |
| `tests/` | Automated model and API tests |
| Docker | Containerized API execution |

---

## Machine Learning Pipeline

The machine learning workflow was developed through a structured experimentation process.

### 1. Exploratory Data Analysis

The initial analysis investigated:

- Dataset structure and feature distributions.
- Missing values and duplicate records.
- Target class distribution.
- Feature correlations.
- Relationships between transaction features and fraud labels.
- Potential data quality issues.

The analysis identified a severe class imbalance, making conventional accuracy an insufficient measure of model quality.

### 2. Data Preprocessing

The preprocessing workflow includes:

- Data cleaning.
- Duplicate-record handling.
- Feature and target separation.
- Stratified training, validation, and test splitting.
- Consistent feature structure for model training and prediction.

The resulting dataset was divided into:

| Dataset | Samples |
|---|---:|
| Training | 198,608 |
| Validation | 42,559 |
| Test | 42,559 |

Stratification was used to preserve the target distribution across the splits.

### 3. Model Comparison

Four classification algorithms were evaluated against a Dummy Classifier baseline:

- Dummy Classifier
- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

**Average Precision (AP)** was used as a primary comparison metric because it is particularly informative for highly imbalanced classification problems.

### 4. Hyperparameter Optimization

Random Forest and XGBoost underwent hyperparameter tuning to improve their validation performance.

The best-performing Random Forest configuration was:

```python
RandomForestClassifier(
    n_estimators=700,
    min_samples_leaf=1,
    max_features="log2",
    max_depth=None,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)
```

The tuned Random Forest achieved a cross-validation Average Precision of **0.847015**.

### 5. Model Selection

The tuned Random Forest was selected based on its validation Average Precision.

The selection was made using validation results, keeping the test set independent for final evaluation.

---

## Model Performance

### Validation Model Comparison

| Model | Validation Average Precision |
|---|---:|
| Dummy Classifier | 0.001668 |
| Logistic Regression | 0.687661 |
| Decision Tree | 0.523810 |
| Random Forest | 0.852839 |
| XGBoost | 0.796638 |
| **Tuned Random Forest** | **0.858308** |
| Tuned XGBoost | 0.847252 |

The tuned Random Forest achieved the highest validation Average Precision among the evaluated models.

### Final Test Evaluation

The selected Random Forest was evaluated on the independent test set using a classification threshold of **0.24**.

| Metric | Test Result |
|---|---:|
| Average Precision | 0.808851 |
| ROC-AUC | 0.964078 |
| Precision | 0.8485 |
| Recall | 0.7887 |
| F1-score | 0.8176 |

### Confusion Matrix

```text
                 Predicted
                 Legitimate   Fraud

Actual Legitimate   42,478      10
Actual Fraud            15      56
```

The model successfully identified 56 fraudulent transactions while missing 15 fraudulent cases in the test set.

The results demonstrate why fraud detection requires evaluating both false positives and false negatives instead of relying on overall accuracy.

---

## Decision Threshold Optimization

A classification model produces a probability score. The classification threshold determines how that score becomes a final decision.

Instead of automatically using the default threshold of 0.50, this project investigated different thresholds to understand their impact on:

- Precision
- Recall
- F1-score
- True Positives
- False Positives
- False Negatives
- True Negatives

A threshold of **0.24** was selected using a simplified cost-based evaluation on the validation set.

### Why Threshold Optimization Matters

- A lower threshold can identify more fraudulent transactions but may increase false alarms.
- A higher threshold can reduce false alarms but may allow more fraudulent transactions to pass undetected.

The appropriate threshold depends on the operational costs of missed fraud and manual transaction reviews.

### Simplified Cost Analysis

The project uses the following illustrative assumptions:

- A missed fraudulent transaction contributes its transaction amount to estimated loss.
- Each false positive incurs an assumed manual review cost of RM10.

| Evaluation | Missed Fraud Amount | False Positives | Estimated Cost |
|---|---:|---:|---:|
| Validation | RM640.78 | 4 | RM680.78 |
| Test | RM3,238.80 | 10 | RM3,338.80 |

**Important:** This is a simplified cost proxy, not a real banking loss model. Actual fraud losses, recoveries, transaction disputes, and investigation costs can differ significantly.

The validation threshold was kept fixed during final test evaluation.

---

## Dashboard Preview

The interactive Streamlit dashboard combines model evaluation, transaction analysis, and transaction monitoring in one interface.

### Dashboard Overview

![Dashboard Overview](docs/images/dashboard-overview.png)

### Model Evaluation

**Model Performance**

![Model Performance](docs/images/model-performance.png)

**Confusion Matrix**

![Confusion Matrix](docs/images/confusion-matrix.png)

**Evaluation Curves**

![Evaluation Curves](docs/images/evaluation-curves.png)

**Feature Importance**

![Feature Importance](docs/images/feature-importance.png)

### Transaction Analyzer

The Transaction Analyzer allows users to submit transaction features and receive fraud predictions with estimated probabilities.

**Fraud Prediction**

![Fraud Prediction](docs/images/fraud-prediction.png)

**Legitimate Prediction**

![Legitimate Prediction](docs/images/legitimate-prediction.png)

**Transaction Input**

![Transaction Analyzer Input](docs/images/transaction-analyzer-1.png)

**Transaction Input Details**

![Transaction Analyzer Details](docs/images/transaction-analyzer-2.png)

### Transaction History

The dashboard also provides a history of analyzed transactions for monitoring and review.

![Transaction History](docs/images/transaction-history.png)

---

## API Documentation

The prediction engine is exposed through a FastAPI application.

### Available Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Check API health |
| POST | `/predict` | Predict whether a transaction is fraudulent |
| GET | `/docs` | Interactive Swagger API documentation |

### Example Prediction Response

```json
{
  "fraud_probability": 0.90,
  "prediction": 1,
  "decision": "Fraud"
}
```

The probability is the model's estimated fraud score, while the final classification uses the configured decision threshold.

### Input Validation

The API validates incoming transaction data before prediction.

Validation includes:

- Exactly 30 expected features.
- Correct feature order.
- Numeric input values.
- No missing values.
- No infinite or invalid numerical values.

Invalid requests are rejected through API validation rather than being passed directly to the model.

### API Documentation Preview

**Request Body**

![API Request Body](docs/images/api-request-body.png)

**API Responses**

![API Responses](docs/images/api-responses.png)

---

## Docker Deployment

The FastAPI application can be packaged and executed inside a Docker container.

### Build the Docker Image

```bash
docker build -t fraud-detection-api .
```

### Run the Container

```bash
docker run -p 8000:8000 fraud-detection-api
```

### Access the API

```text
http://localhost:8000
```

Interactive API documentation:

```text
http://localhost:8000/docs
```

**Note:** The trained model artifact is excluded from Git tracking. It must be generated or obtained locally before building the Docker image, because the Dockerfile requires the model directory during the build.

---

## Automated Testing

Automated tests were implemented using Pytest to verify core functionality.

The test suite covers model and API behavior, including prediction functionality and input validation.

Run the tests:

```bash
pytest -v
```

**Latest test result:**

```text
12 passed, 1 warning
```

---

## Getting Started

### Prerequisites

- Python 3.13
- Git
- Docker (optional, for containerized API execution)

### 1. Clone the Repository

```bash
git clone https://github.com/Ghostcline/Fraud-Detection-Engine.git

cd Fraud-Detection-Engine
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the Required Artifacts

The dataset and generated model artifacts are not tracked in Git.

Before running the application, prepare the required local files:

```text
data/
├── data_splits.pkl
└── ...

models/
└── fraud_detection_model.pkl
```

The training script expects `data/data_splits.pkl` and saves the trained Random Forest model to `models/fraud_detection_model.pkl`.

To train the model after preparing the data splits:

```bash
python -m src.train
```

### 5. Run the FastAPI Application

```bash
uvicorn api.main:app --reload
```

Open the interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

### 6. Run the Streamlit Dashboard

Open a separate terminal, activate the same virtual environment, and run:

```bash
streamlit run dashboard/app.py
```

The dashboard communicates with the FastAPI service, so the API should be running when using transaction prediction features.

---

## Project Structure

```text
Fraud-Detection-Engine/
│
├── api/
│   ├── main.py
│   └── schemas.py
│
├── dashboard/
│   ├── app.py
│   └── create_demo_data.py
│
├── data/
│   └── (local datasets and generated splits)
│
├── docs/
│   └── images/
│       ├── api-request-body.png
│       ├── api-responses.png
│       ├── confusion-matrix.png
│       ├── dashboard-overview.png
│       ├── evaluation-curves.png
│       ├── feature-importance.png
│       ├── fraud-prediction.png
│       ├── legitimate-prediction.png
│       ├── model-performance.png
│       ├── transaction-analyzer-1.png
│       ├── transaction-analyzer-2.png
│       └── transaction-history.png
│
├── models/
│   └── (locally generated model artifacts)
│
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Preprocessing.ipynb
│   ├── 03_Model_Training.ipynb
│   ├── 04_Model_Evaluation.ipynb
│   └── 05_Threshold_Tuning.ipynb
│
├── src/
│   ├── __init__.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── preprocessing.py
│   └── train.py
│
├── tests/
│   ├── test_api.py
│   └── test_model.py
│
├── .gitignore
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Data Visualization | Matplotlib, Seaborn |
| Model Persistence | Joblib |
| Backend | FastAPI |
| API Validation | Pydantic |
| Dashboard | Streamlit |
| Testing | Pytest |
| Containerization | Docker |
| Version Control | Git, GitHub |

---

## Engineering Decisions

Several decisions were made to make the project more than a simple model-training exercise.

**1. Average Precision over Accuracy**

Accuracy can be misleading in highly imbalanced classification. Average Precision provides a more informative view of positive-class retrieval performance.

**2. Validation-Based Model Selection**

The test set was kept separate from model selection to provide a more independent final evaluation.

**3. Threshold Optimization**

The classification threshold was selected using validation data rather than assuming 0.50 was optimal.

**4. Reusable Prediction Logic**

Prediction functionality was separated from the API implementation, making it easier to reuse and test.

**5. Input Validation**

Incoming transactions are validated before inference to reduce the risk of malformed or invalid input reaching the model.

**6. Containerized Deployment**

Docker provides a consistent environment for running the API.

---

## Limitations & Future Improvements

Although the project implements a complete workflow, several improvements could make it more suitable for real-world deployment.

- Evaluate on larger and more diverse transaction datasets.
- Investigate temporal validation and concept drift.
- Introduce more realistic business cost models.
- Add model monitoring and prediction logging.
- Implement model versioning and experiment tracking.
- Add authentication and production-grade API security.
- Explore explainability techniques such as SHAP.
- Add automated CI workflows.
- Improve the dashboard with persistent transaction history.

The current system is an educational and portfolio engineering project, not a production banking fraud detection service.

---

## Author

**GitHub:** [@Ghostcline](https://github.com/Ghostcline)

**Project Repository:** [Fraud Detection Engine](https://github.com/Ghostcline/Fraud-Detection-Engine)

---

<p align="center">
  <strong>Built to demonstrate practical Machine Learning Engineering — from experimentation to deployment.</strong>
</p>