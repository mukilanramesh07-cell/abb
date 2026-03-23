import streamlit as st
import pandas as pd
from statsmodels.formula.api import ols

# --- Page Config ---
st.set_page_config(page_title="🚗 Car Price Predictor", layout="wide")

# --- Load Data + Train Model ---
@st.cache_data
def load_and_train():
    df = pd.read_csv('final_cleaned_data.csv')

    # Define possible features
    features = ['vehicle_age', 'mileage', 'engine', 'seats', 'fuel']

    # Keep only available columns
    available = [col for col in features if col in df.columns]

    # Create formula dynamically
    formula = 'selling_price ~ ' + ' + '.join(available)

    model = ols(formula, data=df).fit()

    return model, df, available

# Load
try:
    model, df, available_cols = load_and_train()
except Exception as e:
    st.error(f"❌ Error loading model: {e}")
    st.stop()

# --- Title ---
st.markdown("<h1 style='text-align:center;'>🚗 Car Price Prediction App</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;'>📊 Based on real car market data</p>", unsafe_allow_html=True)
st.markdown("---")

# --- Inputs ---
st.subheader("📝 Enter Car Details")

col1, col2 = st.columns(2)

input_dict = {}

with col1:
    if 'vehicle_age' in available_cols:
        input_dict['vehicle_age'] = st.slider("🚘 Vehicle Age", 0, 20, 5)

    if 'mileage' in available_cols:
        input_dict['mileage'] = st.slider("⛽ Mileage", 10, 30, 18)

    if 'fuel' in available_cols:
        input_dict['fuel'] = st.selectbox("🛢️ Fuel Type", list(df['fuel'].dropna().unique()))

with col2:
    if 'engine' in available_cols:
        input_dict['engine'] = st.number_input("⚙️ Engine (CC)", 800, 5000, 1500)

    if 'seats' in available_cols:
        input_dict['seats'] = st.selectbox("💺 Seats", sorted(df['seats'].dropna().unique()))

st.info("📌 Inputs are based on your dataset features")

# --- Convert to DataFrame ---
input_data = pd.DataFrame([input_dict])

# --- Prediction ---
if st.button("🚀 Predict Price"):
    try:
        pred = model.get_prediction(input_data)
        summary = pred.summary_frame(alpha=0.05)

        price = summary['mean'][0]
        lower = summary['obs_ci_lower'][0]
        upper = summary['obs_ci_upper'][0]

        st.markdown("## 📊 Prediction Results")

        c1, c2, c3 = st.columns(3)

        c1.metric("💰 Estimated Price", f"₹{price:,.0f}")
        c2.metric("📉 Minimum Price", f"₹{max(0, lower):,.0f}")
        c3.metric("📈 Maximum Price", f"₹{upper:,.0f}")

        st.success("✅ Prediction successful!")

    except Exception as e:
        st.error(f"⚠️ Prediction Error: {e}")

# --- Footer ---
st.markdown("---")
st.markdown("<center>🚀 Built with Streamlit | 📊 Regression Model</center>", unsafe_allow_html=True)