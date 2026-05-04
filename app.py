import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

st.set_page_config(page_title="Predicción de Movilidad", layout="wide")
st.title("🚲 Modelo Predictivo: Demanda de Bicicletas Públicas")
st.markdown("Modelo de **Regresión Lineal Múltiple con Ingeniería de Características** (Tramos horarios y relaciones no lineales).")

@st.cache_resource
def entrenar_modelo():
    df = pd.read_csv('hour.csv')
    df['temp_celsius'] = df['temp'] * 41
    df['humedad_pct'] = df['hum'] * 100
    df['viento_kmh'] = df['windspeed'] * 67

    # --- INGENIERÍA DE CARACTERÍSTICAS ---
    # 1. Temperatura al cuadrado (penaliza extremos creando una curva)
    df['temp_cuadrada'] = df['temp_celsius'] ** 2

    # 2. Tramos horarios (0: Valle/Noche, 1: Medio, 2: Hora Punta)
    def asignar_tramo(h):
        if h in [7, 8, 9, 17, 18, 19]: return 2 # Punta
        elif 10 <= h <= 16: return 1 # Medio
        else: return 0 # Noche

    df['tramo_hora'] = df['hr'].apply(asignar_tramo)
    # ---------------------------------------

    # Nuevas variables independientes (X)
    X = df[['temp_celsius', 'temp_cuadrada', 'humedad_pct', 'viento_kmh', 'tramo_hora', 'workingday']]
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

# --- PROCESAR INPUTS DEL USUARIO ---
temp_cuadrada_input = temp_input ** 2

def obtener_tramo_actual(h):
    if h in [7, 8, 9, 17, 18, 19]: return 2
    elif 10 <= h <= 16: return 1
    else: return 0

tramo_actual = obtener_tramo_actual(hora_input)

# Array en el mismo orden exacto que la nueva variable X
datos_actuales = np.array([[temp_input, temp_cuadrada_input, hum_input, viento_input, tramo_actual, dia_laborable]])
prediccion_cruda = modelo.predict(datos_actuales)[0]
demanda_final = max(0, int(prediccion_cruda))

col1, col2 = st.columns([1, 1.5])
with col1:
    st.metric(label="Bicicletas necesarias en la calle", value=f"{demanda_final} 🚲")

    st.markdown("---")
    st.markdown("**Ecuación del Modelo:**")
    st.latex(r"Y = \beta_0 + \beta_1(T) - \beta_2(T^2) + \dots")

with col2:
    st.markdown("Impacto de cada variable en tiempo real:")
    impactos = modelo.coef_ * datos_actuales[0]

    # Agrupamos el impacto de la temperatura normal y la cuadrada para la gráfica
    impacto_temp_total = impactos[0] + impactos[1]

    impactos_grafica = [impacto_temp_total, impactos[2], impactos[3], impactos[4], impactos[5]]
    etiquetas = ['Clima (Temp + Curva)', 'Humedad', 'Viento', 'Tramo Horario', 'Día Laborable']

    fig, ax = plt.subplots(figsize=(7, 3.5))
    colores = ['#2ecc71' if x > 0 else '#e74c3c' for x in impactos_grafica]
    ax.barh(etiquetas, impactos_grafica, color=colores)
    ax.axvline(0, color='black', linewidth=1.2, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    st.pyplot(fig)
