import pandas as pd 
import plotly.express as px 
import streamlit as st 
import xgboost as xgb 
from data_loader import RetailDataLoader 

# Page Configuration
st.set_page_config(
    page_title="Churn Intervention Engine",
    layout='wide'
)

# Load Model
@st.cache_resource
def load_model():
    model = xgb.XGBClassifier()
    model.load_model("models/churn_xgb.json")
    return model

model = load_model()

# Sidebar
st.sidebar.header("Data Input")
uploaded_file = st.sidebar.file_uploader("Upload Sales History (Excel format)", type=["xlsx"])

# Main app
st.title("Customer Retention Command Center")
st.markdown("Upload transaction logs to identify **High Flight Risk** customers and generate intervention lists.")

if uploaded_file:
    with st.spinner("Processing Data..."):
        # Load & Prep Data
        loader = RetailDataLoader(uploaded_file)
        raw_df = loader.load_and_clean()

        # Prepare features based on Inference method
        features = loader.prepare_inference_data(raw_df)

        # Predict
        train_cols = ['Recency', 'Variety', 'cohort_month', 'Monetary_Log', 'Frequency_Log']
        X_input = features[train_cols]
        # Get Probabilities
        probs = model.predict_proba(X_input)[:, 1]
        features['Churn_Probability'] = probs
        
        # Business Logic 
        features['Risk_Level'] = pd.cut(
            features['Churn_Probability'], 
            bins=[0, 0.3, 0.7, 1.0], 
            labels=['Low', 'Medium', 'High']
        )
        
        # Calculate Value at Risk
        high_risk_revenue = features[features['Risk_Level'] == 'High']['Monetary'].sum()
        total_customers = len(features)
        high_risk_count = len(features[features['Risk_Level'] == 'High'])

    # KPI Metrics
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Customers", total_customers)
    col2.metric("High Risk Customers", high_risk_count, delta_color="inverse")
    col3.metric("Revenue at Risk (High)", f"£{high_risk_revenue:,.0f}")

    st.divider()

    # Visualization
    c1, c2 = st.columns((2, 1))
    
    with c1:
        st.subheader("Risk Distribution")
        fig = px.histogram(features, x="Churn_Probability", nbins=20, title="Probability Density", color_discrete_sequence=['#FF4B4B'])
        fig.add_vline(x=0.3, annotation_text="Intervention Threshold (0.3)", line_dash="dash")
        st.plotly_chart(fig, use_container_width=True)
        
    with c2:
        st.subheader("Risk Segments")
        fig_pie = px.pie(features, names='Risk_Level', title="Customer Base by Risk", color='Risk_Level',
                         color_discrete_map={'High':'red', 'Medium':'orange', 'Low':'green'})
        st.plotly_chart(fig_pie, use_container_width=True)

    # Intervention List
    st.subheader("Top 50 High-Risk Customers (Call List)")
    
    # Filter for High Risk & Sort by Value 
    risky_df = features[features['Risk_Level'] == 'High'].sort_values('Monetary', ascending=False).head(50)
    
    st.dataframe(
        risky_df[['Recency', 'Frequency', 'Monetary', 'Churn_Probability', 'Risk_Level']]
        .style.background_gradient(subset=['Churn_Probability'], cmap='Reds'),
        use_container_width=True
    )
    
    # Download Button
    csv = risky_df.to_csv().encode('utf-8')
    st.download_button(
        label="Download Intervention List (CSV)",
        data=csv,
        file_name='high_risk_customers.csv',
        mime='text/csv',
    )

else:
    st.info("Please upload the 'online_retail_II.xlsx' file to begin.")