import pandas as pd 
import numpy as np 
import datetime as dt 

class RetailDataLoader:
    def __init__(self, file_path, holdout_days=90):
        self.file_path = file_path
        self.holdout_days = holdout_days
        self.cutoff_date = None

    def load_and_clean(self):
        """Loads raw excel and performs basic cleaning."""
        print("Loading data...")
        # Openpyxl engine
        df = pd.read_excel(self.file_path, sheet_name="Year 2010-2011", engine="openpyxl")

        # Drop None registered customers
        df = df.dropna(subset=['Customer ID'])

        # Handle Cancellation & Returns
        df["is_return"] = df["Invoice"].astype(str).str.startswith("C").astype(int)
        df = df[~df["Invoice"].astype(str).str.startswith("C")]

        # Total Value
        df["TotalValue"] = df["Quantity"] * df["Price"]
        df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

        return df

    def feature_engineering(self, df):
        """Generates RFM + Behavioral features based on Cutoff Date."""
        # Cutoff = last date - holdout
        last_date = df["InvoiceDate"].max()
        self.cutoff_date = last_date - dt.timedelta(days=self.holdout_days)

        print(f"Cutoff Date: {self.cutoff_date}")

        # Split History (X) vs Future (y)
        train_events = df[df["InvoiceDate"] < self.cutoff_date]
        test_events = df[df["InvoiceDate"] >= self.cutoff_date]

        # RFM Features
        snapeshot_date = self.cutoff_date
        features = train_events.groupby("Customer ID").agg({
            "InvoiceDate": lambda x: (snapeshot_date - x.max()).days,
            "Invoice": "nunique",
            'TotalValue': 'sum',
            'StockCode': 'nunique'
        }).rename(columns={
            "InvoiceDate": "Recency",
            "Invoice": "Frequency", 
            "TotalValue": "Monetary",
            "StockCode": "Variety"
        })

        # Cohort Month
        features['cohort_month'] =train_events.groupby('Customer ID')['InvoiceDate'].min().dt.month

        # Log Transform
        features['Monetary_Log'] = np.log1p(features['Monetary'])
        features['Frequency_Log'] = np.log1p(features['Frequency'])

        # Target Variable (Churn)
        active_in_holdout = test_events["Customer ID"].unique()
        features['churn'] = ~features.index.isin(active_in_holdout)
        features['churn'] = features['churn'].astype(int)

        return features

    def prepare_inference_data(self, df):
        """Prepares data for prediction (Uses all data,no split)."""
        # Snapshot is change to last date
        snapshot_date = df["InvoiceDate"].max() + dt.timedelta(days=1)

        # RFM Features
        features = df.groupby("Customer ID").agg({
            'InvoiceDate': lambda x: (snapshot_date - x.max()).days,
            'Invoice': 'nunique',
            'TotalValue': 'sum',
            'StockCode': 'nunique'
        }).rename(columns={
            'InvoiceDate': 'Recency',
            'Invoice': 'Frequency',
            'TotalValue': 'Monetary',
            'StockCode': 'Variety'
        })

        # Seasonality
        features['cohort_month'] = df.groupby('Customer ID')['InvoiceDate'].min().dt.month

        # 3. Log Transform (Must match Training Logic!)
        features['Monetary_Log'] = np.log1p(features['Monetary'])
        features['Frequency_Log'] = np.log1p(features['Frequency'])
        
        return features