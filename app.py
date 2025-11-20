
import streamlit as st
import pandas as pd
import numpy as np
import pickle

# Load models and scalers
with open('original_model.pkl', 'rb') as f:
    original_model = pickle.load(f)
with open('original_model_scaler.pkl', 'rb') as f:
    original_scaler = pickle.load(f)

with open('balanced_model.pkl', 'rb') as f:
    balanced_model = pickle.load(f)
with open('balanced_model_scaler.pkl', 'rb') as f:
    balanced_scaler = pickle.load(f)

# Fire type descriptions
fire_descriptions = {
    'Vegetation Fire': 'Typically organic matter in forests or grasslands. Moderate FRP.',
    'Static Land Source': 'Industrial sources like gas flares or factories. Low and consistent FRP.',
    'Offshore Fire': 'Gas platforms or oceanic events. High FRP.'
}

# Streamlit App
st.title('Fire Type Classification System')
st.write("A machine learning app to classify fire types based on satellite data.")

# Model selection
model_choice = st.sidebar.selectbox('Choose Model', ['Original (Imbalanced)', 'Balanced'])

if model_choice == 'Original (Imbalanced)':
    model = original_model
    scaler = original_scaler
else:
    model = balanced_model
    scaler = balanced_scaler

st.sidebar.info(f"Using the **{model_choice}** model.")

# --- Manual Input ---
st.header('Manual Fire Data Input')
col1, col2 = st.columns(2)
with col1:
    frp = st.slider('FRP (Fire Radiative Power)', 0.0, 100.0, 25.0, 0.1)
    brightness = st.slider('Brightness (Kelvin)', 280.0, 380.0, 320.0, 0.1)
    scan = st.slider('Scan (Pixel Size)', 0.5, 5.0, 1.5, 0.1)
with col2:
    track = st.slider('Track (Pixel Size)', 0.5, 5.0, 1.2, 0.1)
    acq_time = st.slider('Acquisition Time (HHMM)', 0, 2359, 1200, 1)
    confidence = st.slider('Confidence (%)', 0, 100, 80, 1)

input_data = pd.DataFrame({
    'FRP': [frp],
    'brightness': [brightness],
    'scan': [scan],
    'track': [track],
    'acq_time': [acq_time],
    'confidence': [confidence]
})

if st.button('Classify Fire'):
    # Scale input and predict
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]
    probabilities = model.predict_proba(input_scaled)
    
    st.subheader('Prediction Result')
    st.success(f'**Predicted Fire Type:** {prediction}')
    st.write(f"**Description:** {fire_descriptions.get(prediction, 'N/A')}")

    # Display probabilities
    st.write('**Prediction Probabilities:**')
    probs_df = pd.DataFrame(probabilities, columns=model.classes_, index=['Probability'])
    st.dataframe(probs_df)

# --- Quick Test Scenarios ---
st.header('Quick Test Scenarios')
st.write("Test the model with pre-defined fire scenarios.")

scenarios = {
    'Typical Vegetation Fire': [27, 325, 1.6, 1.3, 1330, 85],
    'Potential Gas Flare': [6, 308, 1.0, 1.0, 1900, 55],
    'Likely Offshore Platform': [40, 335, 2.2, 1.6, 400, 95]
}

scenario_choice = st.selectbox('Choose a scenario', list(scenarios.keys()))

if st.button('Test Scenario'):
    scenario_data = pd.DataFrame([scenarios[scenario_choice]], columns=input_data.columns)
    scenario_scaled = scaler.transform(scenario_data)
    scenario_prediction = model.predict(scenario_scaled)[0]
    scenario_probabilities = model.predict_proba(scenario_scaled)

    st.subheader(f'Result for: {scenario_choice}')
    st.info(f'**Predicted Fire Type:** {scenario_prediction}')

    st.write('**Prediction Probabilities:**')
    scenario_probs_df = pd.DataFrame(scenario_probabilities, columns=model.classes_, index=['Probability'])
    st.dataframe(scenario_probs_df)

st.sidebar.markdown("---")
st.sidebar.header("About")
st.sidebar.info("This app is a demo of a fire classification system using a Random Forest model trained on synthetic MODIS data.")

