# Customer Churn Prediction & Intervention Engine

![Python](https://img.shields.io/badge/Python-3.9-blue)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange)
![Docker](https://img.shields.io/badge/Deployment-Docker-blue)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-red)

## Executive Summary
This project is an end-to-end Machine Learning solution designed to predict customer attrition (churn) in a non-contractual retail setting. Unlike standard SaaS churn (where users click "cancel"), this system predicts **"Latent Attrition"**—identifying customers who have silently stopped purchasing.

**Business Impact:**
* **Performance:** Achieved **0.71 AUC** using a Time-Series Split validation strategy.
* **Profitability:** Identify the **"Profit Optimization Zone"** (Top 30% risk segment), ensuring retention campaigns generate positive ROI.
* **Engineering:** Fully modularized codebase with MLflow tracking, FastAPI inference engine, and a Dockerized Streamlit dashboard for stakeholders.

---

## Architecture

The system follows a standard MLOps lifecycle:

1.  **Data Ingestion:** Processing 1M+ transaction logs (Online Retail II dataset).
2.  **Feature Engineering:**
    * **RFM Analysis:** Recency, Frequency, Monetary value.
    * **Behavioral Features:** Return Ratio, Cohort Seasonality, Inter-purchase gaps.
    * **Transformations:** Log-normalization for handling "Whale" customers (High-Spenders).
3.  **Modeling:** XGBoost Classifier with `scale_pos_weight` to handle class imbalance (57/43 split).
4.  **Explainability:** SHAP values to explain *why* a specific user is at risk.
5.  **Deployment:**
    * **API:** FastAPI for real-time scoring.
    * **UI:** Streamlit for batch analysis and intervention list generation.

---

## Key Results

### 1. Model Performance (ROC Curve)
The model successfully discriminates between high-risk and loyal customers.
![alt text](image.png)

### 2. Business Value (The Profit Curve)
Targeting *every* customer with a discount is wasteful. This analysis found the optimal threshold:
* **Strategy:** Target only the top **30%** of high-risk users.
* **Outcome:** Maximizes retention profit while minimizing "Cannibalization" (giving discounts to users who wouldn't have churned).
![alt text](image-1.png)

### 3. Drivers of Churn (SHAP)
* **Frequency** is the #1 retention driver. "One-and-done" buyers are the highest risk.
* **Recency** is the #2 driver. If a user goes silent for >90 days, recovery probability drops significantly.

---

## Tech Stack

* **Language:** Python 3.9
* **Data Processing:** Pandas, NumPy, OpenPyXL
* **Machine Learning:** XGBoost, Scikit-Learn
* **MLOps:** MLflow (Experiment Tracking)
* **Explainability:** SHAP
* **Serving:** FastAPI (REST API), Streamlit (Dashboard)
* **Containerization:** Docker

---

## 📂 Project Structure

```bash
churn_project/
├── .dockerignore        # Optimization for Docker build
├── Dockerfile           # Blueprint for the container
├── requirements.txt     # Python dependencies
├── run_pipeline.py      # Main entry point
├── data/
│   └── online_retail_II.xlsx  # Raw Data 
├── models/
│   └── churn_xgb.json   # Trained Model Artifact
├── src/
│   ├── __init__.py
│   ├── data_loader.py   # Class for Cleaning & Feature Engineering
│   ├── train.py         # Training Pipeline + MLflow Logging
│   ├── predict.py       # FastAPI Inference Logic
│   └── dashboard.py     # Streamlit App
└── notebooks/           # Jupyter Notebooks for experimentation
```

How to Run
Option 1: Docker (Recommended)
Run the entire application (Dashboard + Model) in an isolated container.

```Bash
# 1. Build the image
docker build -t churn-engine:v1 .

# 2. Run the container
docker run -p 8501:8501 churn-engine:v1
Access the Dashboard at: http://localhost:8501

Option 2: Local Environment
Bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the model (creates models/churn_xgb.json)
python src/train.py

# 3. Run the Dashboard
streamlit run src/dashboard.py

# Run the API
uvicorn src.predict:app --reload
```
🔮 Future Improvements
Deep Learning: Implement LSTM/GRU on the raw sequence of purchases (instead of aggregated RFM features) to capture complex temporal patterns.

A/B Testing: Integrate with a tool like Statsig to measure the actual lift of the intervention campaigns in production.

Drift Monitoring: Use EvidentlyAI to detect when customer purchasing behavior shifts (e.g., Holiday Season vs. Regular Season).

Author: Aakash Mohan    

![alt text](<Screenshot (27).png>)

![alt text](<Screenshot (25).png>)

![alt text](<Screenshot (26).png>)