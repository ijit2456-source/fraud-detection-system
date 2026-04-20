import streamlit as st
import numpy as np
import pickle

# Load model
model = pickle.load(open('model.pkl', 'rb'))

st.title("💳 Fraud Detection System")

st.write("Enter basic transaction details")

# Show only few inputs
v1 = st.slider("Transaction Pattern Score", -5.0, 5.0, 0.0)
v2 = st.slider("Spending Behavior Index", -5.0, 5.0, 0.0)
v3 = st.slider("Risk Indicator Level", -5.0, 5.0, 0.0)
if st.button("Predict"):
    
    # Fill remaining 27 features with 0
    full_data = [v1, v2, v3] + [0]*27
    
    data = np.array(full_data).reshape(1, -1)
    
    prediction = model.predict(data)
    prob = model.predict_proba(data)[0][1]

    if prediction[0] == 1:
        st.error(f"🚨 Fraud Transaction\nProbability: {prob:.2f}")
    else:
        st.success(f"✅ Normal Transaction\nProbability: {prob:.2f}")