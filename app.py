import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import pickle
from xgboost import XGBRegressor

# Load data and model
weekly_demand = pd.read_csv('weekly_demand.csv')

with open('demand_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Page config
st.set_page_config(page_title='E-Commerce Demand Forecasting', layout='wide')

st.title('🛒 E-Commerce Demand Forecasting')
st.markdown('Forecasting weekly product demand using XGBoost on real UK retail data (2009-2011)')

# --- Section 1: Raw Demand Trend ---
st.subheader('📈 Weekly Demand Trend')
fig1, ax1 = plt.subplots(figsize=(12, 4))
ax1.plot(weekly_demand['Quantity'].values, color='steelblue', linewidth=2, marker='o', markersize=3)
ax1.set_title('Total Weekly Quantity Sold')
ax1.set_xlabel('Week')
ax1.set_ylabel('Quantity Sold')
ax1.grid(True, alpha=0.3)
st.pyplot(fig1)

# --- Section 2: Actual vs Predicted ---
st.subheader('🤖 Actual vs Predicted (Last 8 Weeks)')

X = weekly_demand[['Year', 'Week', 'lag_1', 'lag_2', 'lag_3', 'lag_4', 'rolling_mean_4']]
y = weekly_demand['Quantity']
X_test = X.iloc[-8:]
y_test = y.iloc[-8:]
y_pred = model.predict(X_test)

fig2, ax2 = plt.subplots(figsize=(12, 4))
ax2.plot(y_test.values, marker='o', label='Actual', color='steelblue', linewidth=2)
ax2.plot(y_pred, marker='s', label='Predicted', color='orange', linewidth=2, linestyle='--')
ax2.set_title('Actual vs Predicted Weekly Demand')
ax2.set_xlabel('Week')
ax2.set_ylabel('Quantity Sold')
ax2.legend()
ax2.grid(True, alpha=0.3)
st.pyplot(fig2)

# --- Section 3: Metrics ---
st.subheader('📊 Model Performance')
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
mae = mean_absolute_error(y_test, y_pred)
mape = mean_absolute_percentage_error(y_test, y_pred) * 100

col1, col2 = st.columns(2)
col1.metric("MAE (Mean Absolute Error)", f"{mae:,.0f} units")
col2.metric("MAPE (Mean Absolute % Error)", f"{mape:.1f}%")

st.markdown('---')
st.markdown('Built with XGBoost | Dataset: UCI Online Retail II | By Abhishek N Salian')