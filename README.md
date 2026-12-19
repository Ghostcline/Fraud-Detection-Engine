 <div align="center">

# FRAUD DETECTION ENGINE

### Intelligent Fraud Detection. Engineered End to End.

A production-oriented Machine Learning system for detecting suspicious credit card transactions — from model development and decision optimization to REST API deployment and interactive monitoring.

<br/>

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Modeling-189E65?style=for-the-badge)](https://xgboost.readthedocs.io/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)

<br/>

**[Explore the Repository](https://github.com/Ghostcline/Fraud-Detection-Engine)**

</div>

---

## THE SYSTEM

Fraud detection is not simply a classification problem.

A model can achieve impressive accuracy while failing to identify the transactions that matter most. This project approaches fraud detection as an end-to-end engineering problem, combining imbalanced learning, model evaluation, decision-threshold optimization, and application deployment.

The result is a complete system that transforms transaction data into actionable predictions through a reusable inference engine, a REST API, and an interactive monitoring dashboard.

## SYSTEM ARCHITECTURE

<div align="center">

```mermaid
%%{init: {
  "theme": "base",
  "themeVariables": {
    "background": "#0B1020",
    "primaryColor": "#172554",
    "primaryTextColor": "#E2E8F0",
    "primaryBorderColor": "#3B82F6",
    "lineColor": "#64748B",
    "secondaryColor": "#102A43",
    "tertiaryColor": "#172033",
    "clusterBkg": "#111827",
    "clusterBorder": "#334155",
    "fontFamily": "Inter, Arial",
    "fontSize": "14px"
  },
  "flowchart": {
    "curve": "basis",
    "nodeSpacing": 38,
    "rankSpacing": 48,
    "padding": 18
  }
}}%%

flowchart TB

    subgraph DATA["01  /  DATA & MODEL DEVELOPMENT"]
        direction LR
        A["Transaction<br/>Dataset"] --> B["Exploratory<br/>Analysis"]
        B --> C["Preprocessing<br/>& Validation"]
        C --> D["Model Training<br/>& Comparison"]
        D --> E["Hyperparameter<br/>Optimization"]
        E --> F["Threshold<br/>Optimization"]
    end

    subgraph INFERENCE["02  /  PREDICTION ENGINE"]
        direction LR
        G["Selected<br/>Random Forest"] --> H["Reusable<br/>Inference Engine"]
        H --> I["Fraud Probability<br/>& Decision"]
    end

    subgraph DELIVERY["03  /  APPLICATION LAYER"]
        direction LR
        J["FastAPI<br/>REST API"] <--> K["Streamlit<br/>Dashboard"]
        K --> L["Transaction<br/>Analysis & History"]
    end

    subgraph QUALITY["04  /  ENGINEERING & DELIVERY"]
        direction LR
        M["Pytest<br/>Automated Tests"]
        N["Docker<br/>Containerization"]
    end

    F --> G
    I --> J
    M -.-> J
    N -.-> J

    style DATA fill:#111827,stroke:#334155,color:#E2E8F0
    style INFERENCE fill:#102A43,stroke:#2563EB,color:#E2E8F0
    style DELIVERY fill:#132B2B,stroke:#0D9488,color:#E2E8F0
    style QUALITY fill:#241A3A,stroke:#8B5CF6,color:#E2E8F0
```

</div>

<sub>Architecture overview — from raw transaction data to deployed prediction and monitoring.</sub>

## MACHINE LEARNING

### Model Development

The project evaluates multiple approaches to identify a model capable of handling highly imbalanced transaction data.

| Model | Validation Average Precision |
|:---|---:|
| Dummy Classifier | 0.001668 |
| Logistic Regression | 0.687661 |
| Decision Tree | 0.523810 |
| Random Forest | 0.852839 |
| XGBoost | 0.796638 |
| **Tuned Random Forest** | **0.858308** |
| Tuned XGBoost | 0.847252 |

**Selected model: Tuned Random Forest**

The final model was selected using validation Average Precision, not test-set performance.

### Why Average Precision?

With fraud representing a tiny fraction of transactions, accuracy alone can be misleading.

Average Precision provides a more informative view of the precision-recall trade-off, helping evaluate how effectively a model identifies fraud without overwhelming the system with false alarms.

### Decision Threshold Optimization

A default probability threshold of 0.50 is not necessarily the best operational decision.

Instead, the system evaluates alternative thresholds against a simplified cost model, balancing:

- Missed fraudulent transactions.
- False-positive alerts requiring investigation.
- Precision and recall trade-offs.

**Selected threshold: `0.24`**

This threshold was selected using validation data and then evaluated on the held-out test set.

## MODEL PERFORMANCE

<div align="center">

| Test Metric | Result |
|:---|---:|
| Average Precision | **0.8089** |
| ROC-AUC | **0.9641** |
| Precision | **0.8485** |
| Recall | **0.7887** |
| F1-Score | **0.8176** |
| Decision Threshold | **0.24** |

</div>

### Test Confusion Matrix

| | Predicted Legitimate | Predicted Fraud |
|:---|---:|---:|
| **Actually Legitimate** | 42,478 | 10 |
| **Actually Fraud** | 15 | 56 |

The selected operating point identifies 56 of the 71 fraudulent transactions in the test set, while generating 10 false-positive alerts.

<sub>Results are from the held-out test set. Fraud cases are relatively rare, so the positive-class support should be considered when interpreting the metrics.</sub>

## APPLICATION SHOWCASE

An interactive interface built to make model predictions, evaluation results, and transaction monitoring accessible beyond the notebook.

### 01 — Monitoring Dashboard

<img src="docs/images/dashboard-overview.png" width="100%" alt="Fraud Detection Dashboard Overview"/>

### 02 — Model Intelligence

<table>
<tr>
<td width="50%">
<img src="docs/images/model-performance.png" width="100%" alt="Model Performance"/>
</td>
<td width="50%">
<img src="docs/images/confusion-matrix.png" width="100%" alt="Confusion Matrix"/>
</td>
</tr>
<tr>
<td width="50%">
<img src="docs/images/evaluation-curves.png" width="100%" alt="Model Evaluation Curves"/>
</td>
<td width="50%">
<img src="docs/images/feature-importance.png" width="100%" alt="Feature Importance"/>
</td>
</tr>
</table>

### 03 — Transaction Intelligence

<table>
<tr>
<td width="50%">
<img src="docs/images/transaction-analyzer-1.png" width="100%" alt="Transaction Analyzer Input"/>
</td>
<td width="50%">
<img src="docs/images/transaction-analyzer-2.png" width="100%" alt="Transaction Analyzer Details"/>
</td>
</tr>
<tr>
<td width="50%">
<img src="docs/images/fraud-prediction.png" width="100%" alt="Fraudulent Transaction Prediction"/>
</td>
<td width="50%">
<img src="docs/images/legitimate-prediction.png" width="100%" alt="Legitimate Transaction Prediction"/>
</td>
</tr>
</table>

### 04 — Transaction Monitoring History

<img src="docs/images/transaction-history.png" width="100%" alt="Transaction History"/>

## REST API

The prediction engine is exposed through a FastAPI application, allowing external clients to submit transaction data and receive structured prediction results.

### API Capabilities

- Transaction prediction through a REST endpoint.
- Structured request and response validation.
- Reusable model inference.
- Probability-based fraud classification.
- Interactive API documentation.

### API Preview

<table>
<tr>
<td width="50%">
<img src="docs/images/api-request-body.png" width="100%" alt="API Request Body"/>
</td>
<td width="50%">
<img src="docs/images/api-responses.png" width="100%" alt="API Responses"/>
</td>
</tr>
</table>

Interactive API documentation is available through FastAPI's Swagger UI when the application is running.

## DEPLOYMENT

The API is containerized with Docker to provide a consistent runtime environment and simplify deployment.

```bash
docker build -t fraud-detection-engine .
```

```bash
docker run -p 8000:8000 fraud-detection-engine
```

## QUALITY ASSURANCE

Automated tests are included to verify the application and prediction functionality.

- **12 automated tests passed**
- API behavior and validation tested.
- Prediction functionality tested.
- Pytest-based test suite.

## ENGINEERING DECISIONS

| Decision | Rationale |
|:---|:---|
| Stratified data splitting | Preserve class distribution across datasets |
| Average Precision | Evaluate minority-class detection more meaningfully |
| Tuned Random Forest | Best validation Average Precision among evaluated models |
| Threshold optimization | Align predictions with a decision-cost objective |
| Separate inference engine | Reuse prediction logic across application components |
| FastAPI | Provide a structured REST interface |
| Docker | Package the application in a consistent environment |
| Automated testing | Validate application behavior and reduce regressions |

## LIMITATIONS & FUTURE WORK

This project is a portfolio-grade prototype, not a production banking fraud platform.

- The dataset uses PCA-transformed features, limiting direct feature interpretability.
- The cost model is simplified and does not represent actual bank operating costs.
- Model performance may change with real-world transaction distributions.
- Production use would require monitoring, retraining strategies, security controls, and more extensive operational validation.

## TECHNOLOGY STACK

| Area | Technologies |
|:---|:---|
| Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Visualization | Matplotlib, Seaborn |
| Model Persistence | Joblib |
| Backend | FastAPI, Pydantic |
| Frontend | Streamlit |
| Testing | Pytest |
| Deployment | Docker |
| Version Control | Git, GitHub |

---

<div align="center">

## BUILT TO GO BEYOND THE NOTEBOOK.

An end-to-end Machine Learning engineering project.

**[GitHub Repository](https://github.com/Ghostcline/Fraud-Detection-Engine)**

</div>
