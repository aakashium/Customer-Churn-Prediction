import pandas as pd
import numpy as np
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Initialize App
app = FastAPI(title="Churn Intervention Engine")

# Load Model 
model = xgb.XGBClassifier()
model.load_model("models/churn_xgb.json")

# Define Input Data Schema 
class CustomerData(BaseModel):
    customer_id: int
    recency: int       
    frequency: int     
    monetary: float    
    variety: int       
    cohort_month: int  

# Define Logic
@app.post("/predict")
def predict_churn(data: CustomerData):
    try:
        # Feature Engineering 
        payload = {
            'Recency': data.recency,
            'Variety': data.variety,
            'cohort_month': data.cohort_month,
            # LOG TRANSFORMATION
            'Monetary_Log': np.log1p(data.monetary),
            'Frequency_Log': np.log1p(data.frequency)
        }
        
        # Convert to DataFrame 
        df_input = pd.DataFrame([payload])
        
        # Predict
        prob_churn = float(model.predict_proba(df_input)[:, 1][0])
        
        # Intervention Logic 
        # Threshold: Using 0.30 based on your Profit Curve analysis
        threshold = 0.30
        is_risky = prob_churn > threshold
        
        intervention = "None"
        if is_risky:
            if data.monetary > 2000:
                intervention = "High Value Risk: Alert CSM Immediately"
            else:
                intervention = "Standard Risk: Send Automated Discount Email"

        # Return 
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