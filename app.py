import streamlit as st
import pandas as pd
import numpy as np
import pickle
import lightgbm as lgb
from datetime import datetime
import warnings

from encoding_utils import UNKNOWN_TOKEN, load_encoders
from shap_explainer import (
    get_shap_explainer,
    compute_shap_values,
    generate_explanation_text,
    create_feature_impact_df
)

warnings.filterwarnings('ignore')

# Categorical columns expected by the model
CAT_COLS = ["category", "gender", "city", "state", "job"]

# --- 1. SETUP AND MODEL LOADING ---

# Set page configuration for a more professional look
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Function to load the trained model
# Using st.cache_resource to load the model only once, improving performance
@st.cache_resource
def load_model():
    """Loads the pre-trained LightGBM model from a pickle file."""
    try:
        with open('lgb_model.pkl', 'rb') as f:
            model = pickle.load(f)
        return model
    except FileNotFoundError:
        st.error("Model file 'lgb_model.pkl' not found. Please ensure it's in the same directory as this script.")
        st.stop()


@st.cache_resource
def load_encoder_artifacts(path: str = "encoders.pkl"):
    """Loads the persisted categorical encoders used during model training."""
    try:
        return load_encoders(path)
    except FileNotFoundError:
        st.error(f"Encoders file '{path}' not found. Run 'python build_encoders.py --data fraudTrain.csv --out encoders.pkl' after training.")
        st.stop()

# Load the model
model = load_model()

# --- 2. PREPROCESSING AND HELPER FUNCTIONS ---

def haversine(lat1, lon1, lat2, lon2):
    """
    Calculates the distance between two points on Earth (in kilometers)
    using the Haversine formula. This matches the function from your notebook.
    """
    R = 6371  # Earth radius in Km
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2)**2
    return 2 * R * np.arcsin(np.sqrt(a))

# Load the encoder artifacts needed for the UI and preprocessing
encoders = load_encoder_artifacts()


# --- 3. STREAMLIT USER INTERFACE ---

st.title("💳 Credit Card Fraud Detection System")
st.markdown("""
This application uses a **pre-trained LightGBM model** to predict whether a credit card transaction is fraudulent.
It features **SHAP-based explainability**, providing transparent insights into which features contributed to each prediction.

**Why Explainability Matters in Fraud Detection:**
- 🔍 **Transparency**: Understand the reasoning behind every prediction
- ⚖️ **Auditability**: Ensure regulatory compliance and fair decision-making
- 🛡️ **Trust**: Build confidence in fraud detection systems
- 📋 **Accountability**: Justify decisions to customers and stakeholders

Please enter the transaction details in the sidebar on the left to receive a prediction with detailed explanations.
""")

st.sidebar.header("Transaction Input Features")

def get_user_input():
    """Creates sidebar widgets and collects user input."""
    st.sidebar.subheader("Transaction Details")
    category_options = encoders['category'].choices()
    category = st.sidebar.selectbox("Transaction Category", options=category_options)
    amt = st.sidebar.number_input("Transaction Amount ($)", min_value=0.01, value=100.0, step=10.0)
    trans_date = st.sidebar.date_input("Transaction Date", value=datetime.now())
    trans_time = st.sidebar.time_input("Transaction Time", value=datetime.now().time())

    st.sidebar.subheader("Cardholder Information")
    gender_options = encoders['gender'].choices()
    gender = st.sidebar.selectbox("Gender", options=gender_options)
    age = st.sidebar.slider("Age", min_value=18, max_value=120, value=45)
    job_options = encoders['job'].choices()
    job = st.sidebar.selectbox("Job", options=job_options)

    st.sidebar.subheader("Location Details")
    city_options = encoders['city'].choices()
    city_default_idx = min(100, len(city_options) - 1) if city_options else 0
    city = st.sidebar.selectbox("City", options=city_options, index=city_default_idx)  # Default to a value

    state_options = encoders['state'].choices()
    state_default_idx = min(5, len(state_options) - 1) if state_options else 0
    state = st.sidebar.selectbox("State", options=state_options, index=state_default_idx)  # Default to a value
    city_pop = st.sidebar.number_input("City Population", min_value=1, value=50000)

    col1, col2 = st.sidebar.columns(2)
    with col1:
        lat = st.number_input("Cardholder Latitude", value=34.05, format="%.4f")
        long = st.number_input("Cardholder Longitude", value=-118.24, format="%.4f")
    with col2:
        merch_lat = st.number_input("Merchant Latitude", value=34.15, format="%.4f")
        merch_long = st.number_input("Merchant Longitude", value=-118.44, format="%.4f")

    # Combine date and time for processing
    trans_datetime = datetime.combine(trans_date, trans_time)

    # Store all inputs in a dictionary
    data = {
        'category': category, 'amt': amt, 'gender': gender, 'city': city,
        'state': state, 'lat': lat, 'long': long, 'city_pop': city_pop, 'job': job,
        'merch_lat': merch_lat, 'merch_long': merch_long, 'age': age,
        'trans_datetime': trans_datetime,
    }
    return data

input_data = get_user_input()

# --- 4. PREDICTION LOGIC AND DISPLAY ---

if st.sidebar.button("Detect Fraud", type="primary"):

    # 4.1. Feature Engineering on input data
    distance = haversine(input_data['lat'], input_data['long'], input_data['merch_lat'], input_data['merch_long'])
    trans_dt = input_data['trans_datetime']
    hour, day, month, weekday = trans_dt.hour, trans_dt.day, trans_dt.month, trans_dt.weekday()
    unix_time = int(trans_dt.timestamp())

    # 4.2. Apply saved encoders to categorical features with unseen handling
    category_encoded = encoders['category'].transform_one(input_data['category'])
    gender_encoded = encoders['gender'].transform_one(input_data['gender'])
    city_encoded = encoders['city'].transform_one(input_data['city'])
    state_encoded = encoders['state'].transform_one(input_data['state'])
    job_encoded = encoders['job'].transform_one(input_data['job'])

    # 4.3. Create the final feature vector (DataFrame) for the model
    # The order of columns MUST exactly match the order used during training
    features = {
        'category': category_encoded, 'amt': input_data['amt'], 'gender': gender_encoded,
        'city': city_encoded, 'state': state_encoded, 'lat': input_data['lat'],
        'long': input_data['long'], 'city_pop': input_data['city_pop'], 'job': job_encoded,
        'unix_time': unix_time, 'merch_lat': input_data['merch_lat'],
        'merch_long': input_data['merch_long'], 'age': input_data['age'],
        'distance': distance, 'hour': hour, 'day': day, 'month': month, 'weekday': weekday
    }
    input_df = pd.DataFrame([features])
    
    # 4.4. Make prediction
    prediction_proba = model.predict(input_df, num_iteration=model.best_iteration)[0]

    # --- 5. INITIALIZE SHAP EXPLAINER AND COMPUTE EXPLANATIONS ---
    with st.spinner("🔄 Analyzing prediction and generating explanations..."):
        try:
            # Get or create SHAP explainer (cached for performance)
            explainer = get_shap_explainer(model)
            
            # Compute SHAP values for this transaction
            shap_values, base_value = compute_shap_values(explainer, input_df)
            
            # Get feature impact data for visualization
            impact_df = create_feature_impact_df(shap_values, input_df, base_value)
            
            shap_available = True
        except Exception as e:
            st.warning(f"⚠️ Explainability analysis encountered an issue: {str(e)}")
            st.info("The prediction below is still valid, but detailed explanations are unavailable.")
            shap_available = False

    # --- 6. DISPLAY RESULTS ---
    st.subheader("🎯 Prediction Result")
    
    # Apply the 0.5 threshold to classify
    is_fraud = prediction_proba > 0.5

    # Display prediction with appropriate styling and icons
    if is_fraud:
        st.error("🚨 FRAUD DETECTED 🚨", icon="🚨")
    else:
        st.success("✅ Transaction appears Legitimate ✅", icon="✅")

    # Display the probability score in a metric card
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(label="Fraud Probability", value=f"{prediction_proba:.4f}")
    with col2:
        st.metric(label="Risk Level", value="🔴 HIGH" if prediction_proba > 0.7 else "🟡 MEDIUM" if prediction_proba > 0.3 else "🟢 LOW")
    with col3:
        st.metric(label="Classification", value="Fraud" if is_fraud else "Legitimate")
    
    st.progress(prediction_proba)

    st.info("""
    **Classification Threshold:** A score greater than **0.5** is classified as potential fraud.
    This prediction is based on machine learning and should be used as a supplementary tool.
    Always verify with additional investigation for high-risk transactions.
    """, icon="ℹ️")

    # --- 7. SHAP EXPLAINABILITY SECTION ---
    if shap_available:
        st.divider()
        st.subheader("🔍 SHAP-Based Explainability Analysis")
        
        st.markdown("""
        **Understanding Your Results:**
        
        SHAP (SHapley Additive exPlanations) values explain each prediction by showing how much each feature 
        contributed to pushing the model's output away from the expected base value. This provides complete 
        transparency into the model's reasoning.
        
        - 🔴 **Red values** increase fraud risk
        - 🟢 **Green values** decrease fraud risk
        """)
        
        # Display explanation text
        explanation_text = generate_explanation_text(prediction_proba, shap_values, input_df, base_value, top_n=6)
        st.markdown(explanation_text)
        
        # Feature Impact Visualization
        st.subheader("📊 Feature Contributions (Ranked by Impact)")
        
        # Create visualization data
        viz_data = impact_df.head(10).copy()
        viz_data['Impact'] = viz_data['SHAP Value'].apply(lambda x: f"{x:+.4f}")
        
        # Display as table
        col1, col2 = st.columns([2, 1])
        with col1:
            st.dataframe(
                viz_data[['Feature', 'Feature Value', 'Impact', 'Direction']],
                use_container_width=True,
                hide_index=True
            )
        
        with col2:
            # Display summary statistics
            st.metric(
                "Total Positive Impact",
                f"{impact_df[impact_df['SHAP Value'] > 0]['SHAP Value'].sum():+.4f}",
                help="Sum of all features pushing toward fraud"
            )
            st.metric(
                "Total Negative Impact",
                f"{impact_df[impact_df['SHAP Value'] < 0]['SHAP Value'].sum():+.4f}",
                help="Sum of all features pushing toward legitimate"
            )
        
        # Detailed SHAP values chart
        st.subheader("📈 Detailed Feature Analysis")
        
        chart_data = impact_df.head(8).copy()
        chart_data = chart_data.sort_values('SHAP Value')
        
        st.bar_chart(
            chart_data.set_index('Feature')['SHAP Value'],
            height=400,
            use_container_width=True
        )
        
        st.caption(
            "Bar chart showing SHAP values for top 8 contributing features. "
            "Positive values (right) indicate fraud risk; negative values (left) indicate legitimacy."
        )
        
        # Advanced Analysis
        with st.expander("🧬 Advanced Analysis & Model Mechanics"):
            st.write("""
            **How SHAP Works in This Model:**
            
            1. **Base Value**: This is the model's expected output across all transactions (~0.001-0.1 for fraud)
            2. **Feature Contributions**: Each feature's SHAP value shows its impact on the final prediction
            3. **Additive Logic**: prediction ≈ base_value + sum(all SHAP values)
            
            **Key Metrics:**
            """)
            
            metrics_col1, metrics_col2, metrics_col3, metrics_col4 = st.columns(4)
            
            with metrics_col1:
                st.metric("Model Base Value", f"{base_value:.6f}", help="Average model output")
            with metrics_col2:
                st.metric("Prediction Value", f"{prediction_proba:.6f}", help="Your transaction score")
            with metrics_col3:
                total_impact = prediction_proba - base_value
                st.metric("Net Impact", f"{total_impact:+.6f}", help="Difference from baseline")
            with metrics_col4:
                impact_ratio = (total_impact / base_value * 100) if base_value != 0 else 0
                st.metric("Impact %", f"{impact_ratio:+.1f}%", help="Relative change from baseline")
            
            st.write("**Full Feature Contributions:**")
            st.dataframe(
                impact_df.sort_values('Abs SHAP', ascending=False),
                use_container_width=True,
                hide_index=True
            )
    
    # --- 8. INPUT DATA AND FEATURES ---
    st.divider()
    st.subheader("📝 Transaction Details & Engineered Features")
    
    with st.expander("View Detailed Input Data"):
        tab1, tab2 = st.tabs(["Original Input", "Model Features"])
        
        with tab1:
            st.json({k: str(v) for k, v in input_data.items()})
        
        with tab2:
            st.write("Features sent to the model for prediction:")
            st.dataframe(input_df, use_container_width=True)

else:
    st.info("👈 Please fill in the transaction details on the left sidebar and click 'Detect Fraud' to get a prediction with detailed explanations.")