import pandas as pd
import numpy as np
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# 1. Initialize App
app = FastAPI(title="Churn Intervention Engine")

# 2. Load Model (Global State)
# We load it once when the server starts, not for every request.
model = xgb.XGBClassifier()
model.load_model("models/churn_xgb.json")

# 3. Define Input Data Schema (Pydantic)
# This validates the data coming from the user.
class CustomerData(BaseModel):
    customer_id: int
    recency: int       # Days since last purchase
    frequency: int     # Total unique invoices
    monetary: float    # Total spend
    variety: int       # Unique items bought
    cohort_month: int  # Month they joined (1-12)

# 4. Define Logic
@app.post("/predict")
def predict_churn(data: CustomerData):
    try:
        # A. Feature Engineering (Replicate data_loader logic)
        # We must transform inputs exactly how the model learned them.
        payload = {
            'Recency': data.recency,
            'Variety': data.variety,
            'cohort_month': data.cohort_month,
            # LOG TRANSFORMATION
            'Monetary_Log': np.log1p(data.monetary),
            'Frequency_Log': np.log1p(data.frequency)
        }
        
        # Convert to DataFrame (XGBoost expects a specific column order)
        # Ensure this order matches X_train.columns from train.py EXACTLY
        df_input = pd.DataFrame([payload])
        
        # B. Predict
        # Returns probability of Class 1 (Churn)
        prob_churn = float(model.predict_proba(df_input)[:, 1][0])
        
        # C. Intervention Logic (The "Engine" part)
        # Threshold: Using 0.30 based on your Profit Curve analysis
        threshold = 0.30
        is_risky = prob_churn > threshold
        
        intervention = "None"
        if is_risky:
            if data.monetary > 2000:
                intervention = "High Value Risk: Alert CSM Immediately"
            else:
                intervention = "Standard Risk: Send Automated Discount Email"

        # D. Return Response
        return {
            "customer_id": data.customer_id,
            "churn_probability": round(prob_churn, 4),
            "is_churn_risk": bool(is_risky),
            "recommended_action": intervention
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Health Check Endpoint
@app.get("/")
def home():
    return {"status": "Active", "model": "XGBoost v1"}