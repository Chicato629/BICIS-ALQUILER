import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

st.set_page_config(page_title="Predicción de Movilidad", layout="wide")
st.title("🚲 Modelo Predictivo: Demanda de Bicicletas Públicas")

@st.cache_resource
def entrenar_modelo():
    df = pd.read_csv('hour.csv')
    df['temp_celsius'] = df['temp'] * 41
    df['humedad_pct'] = df['hum'] * 100
    df['viento_kmh'] = df['windspeed'] * 67
    X = df[['temp_celsius', 'humedad_pct', 'viento_kmh', 'hr', 'workingday']]
    y = df['cnt'] 
    modelo = LinearRegression()
    modelo.fit(X, y)
    return modelo

modelo = entrenar_modelo()

st.sidebar.header("⚙️ Ajusta el Clima y la Hora")
temp_input = st.sidebar.slider("Temperatura (°C)", 0.0, 40.0, 22.0, 0.5)
hum_input = st.sidebar.slider("Humedad (%)", 0, 100, 45, 1)
viento_input = st.sidebar.slider("Viento (km/h)", 0.0, 60.0, 10.0, 1.0)
hora_input = st.sidebar.slider("Hora del día (0-23)", 0, 23, 14, 1)
dia_laborable = st.sidebar.selectbox("¿Día laborable?", options=[1, 0])

datos_actuales = np.array([[temp_input, hum_input, viento_input, hora_input, dia_laborable]])
prediccion_cruda = modelo.predict(datos_actuales)[0]
demanda_final = max(0, int(prediccion_cruda))

col1, col2 = st.columns([1, 1.5])
with col1:
    st.metric(label="Bicicletas necesarias en la calle", value=f"{demanda_final} 🚲")
with col2:
    impactos = modelo.coef_ * datos_actuales[0]
    etiquetas = ['Temperatura', 'Humedad', 'Viento', 'Hora', 'Día Laborable']
    fig, ax = plt.subplots(figsize=(7, 3.5))
    colores = ['#2ecc71' if x > 0 else '#e74c3c' for x in impactos]
    ax.barh(etiquetas, impactos, color=colores)
    st.pyplot(fig)
