import mlflow
import mlflow.xgboost
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from data_loader import RetailDataLoader 

def train_model():
    # 1. Initialize Loader
    loader = RetailDataLoader("./data/raw/online_retail_II.xlsx", holdout_days=90)
    raw_df = loader.load_and_clean()
    features = loader.feature_engineering(raw_df)

    # 2. Prepare Data
    X = features.drop(['churn', 'Monetary', 'Frequency'], axis=1)
    y = features['churn']
    
    # Stratified Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    # 3. Start MLflow Run
    mlflow.set_experiment("Retail_Churn_Production")
    
    with mlflow.start_run():
        print("Training XGBoost...")
        
        # Best Params from your Notebook Experimentation
        params = {
            'n_estimators': 200,
            'max_depth': 5,
            'learning_rate': 0.1,
            'scale_pos_weight': 1.3,
            'eval_metric': 'logloss'
        }
        
        model = XGBClassifier(**params, use_label_encoder=False)
        model.fit(X_train, y_train)
        
        # 4. Evaluate
        y_prob = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_prob)
        print(f"Model AUC: {auc:.4f}")
        
        # 5. Log Artifacts
        mlflow.log_params(params)
        mlflow.log_metric("auc", auc)
        mlflow.xgboost.log_model(model, "churn_model")
        
        print("Model saved to MLflow.")

        # Save Model
        model.save_model("models/churn_xgb.json")
        print("Model saved to models/churn_xgb.json")

if __name__ == "__main__":
    train_model()