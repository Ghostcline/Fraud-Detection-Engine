# Fraud Detection Engine

\<p align="center">   \<strong>End-to-End Machine Learning Fraud Detection System\</strong>   \<br/>   Detecting suspicious credit card transactions through machine learning, optimized decision thresholds, and a deployable prediction API. \</p>

\<p align="center">   \<img src="[https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white](https://img.shields.io/badge/Python-3.13-3776AB?logo=python\&logoColor=white)" />   \<img src="[https://img.shields.io/badge/Scikit--Learn-ML-F7931E?logo=scikitlearn&logoColor=white](https://img.shields.io/badge/Scikit--Learn-ML-F7931E?logo=scikitlearn\&logoColor=white)" />   \<img src="[https://img.shields.io/badge/XGBoost-Model%20Comparison-EC6B23](https://img.shields.io/badge/XGBoost-Model%20Comparison-EC6B23)" />   \<img src="[https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi\&logoColor=white)" />   \<img src="[https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit\&logoColor=white)" />   \<img src="[https://img.shields.io/badge/Docker-Containerized-2496ED?logo=docker&logoColor=white](https://img.shields.io/badge/Docker-Containerized-2496ED?logo=docker\&logoColor=white)" />   \<img src="[https://img.shields.io/badge/Tests-12%20Passed-success?logo=pytest](https://img.shields.io/badge/Tests-12%20Passed-success?logo=pytest)" /> \</p>

---

## Overview

Fraud Detection Engine is an end-to-end machine learning application built to identify potentially fraudulent credit card transactions.

Rather than stopping at model training, this project takes the machine learning workflow further by implementing a complete application around the selected model.

It covers data exploration, preprocessing, model development, hyperparameter tuning, evaluation, threshold optimization, cost-oriented decision analysis, API development, automated testing, containerization, and an interactive dashboard.

**The goal:** demonstrate the engineering process of transforming a machine learning experiment into a structured and deployable application.

## Key Features

- Exploratory Data Analysis and transaction analysis.
- Leakage-aware preprocessing and stratified data splitting.
- Comparison of multiple machine learning classification algorithms.
- Hyperparameter tuning using cross-validation.
- Evaluation using Average Precision, ROC-AUC, Precision, Recall, and F1-score.
- Classification threshold optimization using a simplified cost model.
- Reusable transaction prediction engine.
- FastAPI REST API with input validation.
- Interactive Streamlit analytics dashboard.
- Automated API and model tests using Pytest.
- Docker containerization for the API.

## Project Screenshots

### Dashboard Overview



### Model Performance



### Confusion Matrix



### Evaluation Curves



### Feature Importance



### Transaction Analysis

**Fraud Prediction**



**Legitimate Prediction**



**Transaction Analyzer**





### Transaction History



### API Documentation

**Swagger UI**



**Prediction Request Body**



**API Responses**



---

## Machine Learning Pipeline

### 1. Dataset

The project uses the Credit Card Fraud Detection dataset.

The original dataset contains:

| Property                |   Value |
| ----------------------- | ------: |
| Transactions            | 284,807 |
| Input Features          |      30 |
| Target Variable         | `Class` |
| Legitimate Transactions | 284,315 |
| Fraudulent Transactions |     492 |

The input features include:

- `Time`
- `Amount`
- `V1` through `V28`

The `V1`–`V28` features are anonymized principal component analysis (PCA) transformations.

The target variable is binary:

- `0` — Legitimate transaction.
- `1` — Fraudulent transaction.

### 2. Exploratory Data Analysis

The dataset presents a highly imbalanced classification problem.

| Class | Description | Percentage |
| ----- | ----------- | ---------: |
| 0     | Legitimate  |   99.8273% |
| 1     | Fraudulent  |    0.1727% |

The analysis included:

- Class distribution.
- Missing values.
- Duplicate rows.
- Feature distributions.
- Correlation analysis.
- Fraud versus legitimate transaction comparisons.

Duplicate rows were removed during data preparation. Since the dataset does not provide a unique transaction identifier, identical rows cannot be conclusively established as repeated real-world transactions.

### 3. Data Preparation

The dataset was prepared using a structured preprocessing workflow.

Key steps:

- Duplicate row removal.
- Separating input features and target labels.
- Stratified train, validation, and test splitting.
- Feature scaling for Logistic Regression.
- Keeping learned preprocessing operations within the training workflow to reduce data leakage.

The resulting dataset split:

| Split      | Records |
| ---------- | ------: |
| Training   | 198,608 |
| Validation |  42,559 |
| Testing    |  42,559 |

The validation set was used for model selection and threshold optimization. The test set was reserved for final evaluation.

### 4. Model Development

The following classification models were trained and compared:

- Dummy Classifier
- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

Average Precision was selected as the primary model comparison metric because of the severe class imbalance.

#### Validation Model Comparison

| Model                   | Average Precision |
| ----------------------- | ----------------: |
| Dummy Classifier        |          0.001668 |
| Logistic Regression     |          0.687661 |
| Decision Tree           |          0.523810 |
| Random Forest           |          0.852839 |
| XGBoost                 |          0.796638 |
| **Tuned Random Forest** |      **0.858308** |
| Tuned XGBoost           |          0.847252 |

The tuned Random Forest achieved the highest validation Average Precision and was selected as the final model.

### 5. Hyperparameter Optimization

Random Forest and XGBoost were tuned using cross-validation.

The selected Random Forest configuration:

```python
{
    "n_estimators": 700,
    "min_samples_leaf": 1,
    "max_features": "log2",
    "max_depth": None
}
```

| Evaluation       | Average Precision |
| ---------------- | ----------------: |
| Cross-Validation |          0.847015 |
| Validation       |          0.858308 |

Model selection was based on validation performance rather than the final test results.

### 6. Threshold Optimization

A default classification threshold of `0.50` is not necessarily optimal for fraud detection.

The project evaluates the trade-off between:

- **False Negatives:** Fraudulent transactions incorrectly classified as legitimate.
- **False Positives:** Legitimate transactions incorrectly flagged as fraudulent.

A threshold of `0.24` was selected using validation data and a simplified cost-based evaluation.

The decision rule:

```python
prediction = int(fraud_probability >= 0.24)
```

The cost proxy used:

```text
Estimated Cost =
Missed Fraud Amount + (False Positives × Review Cost)
```

The analysis assumed RM10 per false positive for manual review and treated the full amount of a missed fraudulent transaction as a proxy for loss.

These are simplified experimental assumptions, not actual banking loss calculations.

---

## Model Evaluation

### Validation Results

Selected Random Forest at threshold `0.24`:

| Metric          |  Result |
| --------------- | ------: |
| Precision       |  93.44% |
| Recall          |  80.28% |
| F1-Score        | \~86.4% |
| True Positives  |      57 |
| False Positives |       4 |
| False Negatives |      14 |
| True Negatives  |  42,484 |

### Final Test Results

The selected model was evaluated on the held-out test set.

| Metric            |   Result |
| ----------------- | -------: |
| Average Precision |   0.8089 |
| ROC-AUC           |   0.9641 |
| Precision         | \~84.85% |
| Recall            | \~78.87% |
| F1-Score          |   \~0.82 |

Test confusion matrix:

```text
[[42478    10]
 [   15    56]]
```

At the selected threshold:

- 56 fraudulent transactions were correctly detected.
- 15 fraudulent transactions were missed.
- 10 legitimate transactions were incorrectly flagged.

The test set contained 71 fraudulent transactions, so these results should be interpreted in the context of the relatively small number of positive test examples.

### Cost-Oriented Test Analysis

| Component                              |      Result |
| -------------------------------------- | ----------: |
| Missed Fraud Amount                    | RM 3,238.80 |
| False Positives                        |          10 |
| Assumed Review Cost per False Positive |       RM 10 |
| Estimated Total Cost                   | RM 3,338.80 |

This analysis demonstrates how classification decisions can be evaluated from an operational cost perspective, beyond traditional model metrics.

---

## System Architecture

The application separates machine learning development, prediction logic, API delivery, and visualization.

```mermaid
flowchart TD
    A[Credit Card Dataset] --> B[Exploratory Data Analysis]
    B --> C[Preprocessing and Data Splitting]
    C --> D[Model Training and Hyperparameter Tuning]
    D --> E[Model Evaluation]
    E --> F[Threshold Optimization]
    F --> G[Trained Random Forest Model]

    G --> H[Prediction Engine]
    H --> I[FastAPI Backend]
    I --> J[REST API]

    J --> K[Streamlit Transaction Analyzer]
    G --> L[Dashboard Model Analytics]
    L --> K

    I --> M[Docker Container]
```

### Main Components

| Component              | Responsibility                                   |
| ---------------------- | ------------------------------------------------ |
| `src/preprocessing.py` | Input data validation                            |
| `src/train.py`         | Model training and serialization                 |
| `src/evaluate.py`      | Model evaluation                                 |
| `src/predict.py`       | Fraud probability and threshold-based prediction |
| `api/main.py`          | FastAPI application and endpoints                |
| `api/schemas.py`       | API request validation                           |
| `dashboard/app.py`     | Interactive analytics dashboard                  |
| `tests/`               | Automated model and API tests                    |

---

## REST API

The prediction engine is exposed through a REST API built with FastAPI.

### Available Endpoints

| Method | Endpoint   | Description                               |
| ------ | ---------- | ----------------------------------------- |
| GET    | `/health`  | Check API availability                    |
| POST   | `/predict` | Predict a transaction's fraud probability |

### Example Prediction Response

```json
{
  "fraud_probability": 0.90,
  "prediction": 1,
  "decision": "Fraud"
}
```

### Input Validation

The API validates incoming transaction data before prediction.

Validation includes:

- Required feature checks.
- Numeric input validation.
- Boolean value rejection.
- Missing and invalid value rejection.
- Infinite value rejection.

Invalid requests return HTTP `422`.

### Interactive API Documentation

FastAPI automatically provides Swagger UI:

```text
http://localhost:8000/docs
```

---

## Docker Deployment

The FastAPI application can be packaged and run using Docker.

### Build the Docker Image

```bash
docker build -t fraud-detection-api .
```

### Run the Container

```bash
docker run -p 8000:8000 fraud-detection-api
```

The API will be accessible at:

```text
http://localhost:8000
```

Health check:

```text
http://localhost:8000/health
```

The trained model artifact must be available locally when building the Docker image.

---

## Interactive Dashboard

The Streamlit dashboard provides a visual interface for exploring model performance and analyzing transactions.

### Dashboard Sections

**Overview**

- Project and model overview.
- Key performance metrics.

**Model Performance**

- Classification metrics.
- Confusion matrix.
- Precision-Recall curve.
- ROC curve.
- Feature importance.

**Transaction Analyzer**

- API connectivity check.
- Demo transaction analysis.
- Manual transaction input.
- Fraud probability and classification result.

**Transaction History**

- Session-based prediction history.

The dashboard uses the FastAPI service for transaction predictions and the saved model and validation data for analytics.

### Run the Dashboard

With the API running, open another terminal:

```bash
streamlit run dashboard/app.py
```

The dashboard will be available at:

```text
http://localhost:8501
```

---

## Automated Testing

The project includes automated tests using Pytest.

The test suite covers:

- API health checks.
- Valid transaction predictions.
- Missing feature rejection.
- Invalid input type rejection.
- Boolean value rejection.
- Infinite value rejection.
- DataFrame input validation.
- Missing and infinite feature validation.
- Prediction output correctness.
- Multiple transaction row rejection.

Latest test execution:

```text
12 passed, 1 warning
```

Run the tests:

```bash
pytest -v
```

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
│   └── README.md
│
├── docs/
│   └── images/
│
├── models/
│   └── README.md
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
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── tests/
│   ├── test_api.py
│   └── test_model.py
│
├── Dockerfile
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Installation and Setup

### Requirements

- Python 3.13
- pip
- Docker Desktop (optional, for containerized API deployment)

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

### 4. Prepare the Model

The original dataset and trained model artifacts are intentionally excluded from GitHub.

To reproduce the model locally:

1. Obtain the Credit Card Fraud Detection dataset.
2. Run the notebooks in sequence to reproduce the data preparation and model development workflow.
3. Generate the training split artifact expected by `src/train.py` at `data/data_splits.pkl`.
4. Train and save the model:

```bash
python -m src.train
```

The trained model is saved to:

```text
models/fraud_detection_model.pkl
```

The model artifact is required to run the API and dashboard.

### 5. Start the API

```bash
python -m uvicorn api.main:app --reload
```

### 6. Start the Dashboard

Open another terminal:

```bash
streamlit run dashboard/app.py
```

---

## Technology Stack

| Technology   | Purpose                         |
| ------------ | ------------------------------- |
| Python       | Core development                |
| Pandas       | Data manipulation               |
| NumPy        | Numerical computing             |
| Scikit-learn | Machine learning and evaluation |
| XGBoost      | Gradient boosting comparison    |
| Joblib       | Model serialization             |
| FastAPI      | REST API                        |
| Pydantic     | Request validation              |
| Streamlit    | Interactive dashboard           |
| Pytest       | Automated testing               |
| Docker       | Containerization                |
| Git & GitHub | Version control                 |

---

## Limitations and Future Improvements

This project is an educational and engineering portfolio project, not a production banking system.

Current limitations:

- The dataset uses anonymized PCA-transformed features, limiting direct feature interpretation.
- The cost model relies on simplified assumptions rather than actual banking operational costs.
- Historical dataset patterns may not represent future fraud behavior.
- The API currently processes one transaction per request.
- Transaction history is session-based rather than persistently stored.
- No live banking integration or real-time transaction streaming is implemented.

Potential future improvements:

- Batch prediction support.
- Persistent transaction storage.
- Model monitoring and data drift detection.
- Model explainability using SHAP.
- CI/CD automation.
- Cloud deployment.
- API authentication and security.
- Real-time transaction streaming.

---

## Engineering Decisions

Several decisions shaped the implementation:

1. **Average Precision over accuracy:** The extreme class imbalance makes accuracy an insufficient primary evaluation metric.
2. **Separate validation and test sets:** Model selection and threshold optimization were performed using validation data.
3. **Threshold optimization:** The decision threshold was selected using a simplified cost-based evaluation.
4. **Reusable prediction logic:** The model is loaded once by the API rather than reloaded for every request.
5. **Input validation:** Invalid transaction inputs are rejected before reaching the prediction model.
6. **Automated testing:** Core prediction and API behavior are tested independently.
7. **Containerization:** Docker provides a consistent environment for running the API.

---

## Author

**GitHub:** [@Ghostcline](https://github.com/Ghostcline)

**Repository:** [Fraud Detection Engine](https://github.com/Ghostcline/Fraud-Detection-Engine)

\<p align="center">   \<strong>From machine learning experimentation to an end-to-end deployable application.\</strong> \</p>
