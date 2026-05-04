import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

st.set_page_config(page_title="Predicción de Movilidad", layout="wide")
st.title("🚲 Modelo Predictivo: Demanda de Bicicletas Públicas")
st.markdown("Modelo de **Regresión Lineal Múltiple con Feature Engineering** (Variables Dummy para extremos climáticos y tramos horarios).")

@st.cache_resource
def entrenar_modelo():
    df = pd.read_csv('hour.csv')
    df['temp_celsius'] = df['temp'] * 41
    df['humedad_pct'] = df['hum'] * 100
    df['viento_kmh'] = df['windspeed'] * 67
    
    # --- INGENIERÍA DE CARACTERÍSTICAS AVANZADA ---
    # 1. Variables Dummy para Extremos Climáticos (Los "Tramos" de temperatura)
    df['frio_extremo'] = (df['temp_celsius'] < 12).astype(int)  # 1 si es menor de 12º, 0 si no
    df['calor_extremo'] = (df['temp_celsius'] > 28).astype(int) # 1 si es mayor de 28º, 0 si no
    
    # 2. Tramos horarios (0: Valle/Noche, 1: Medio, 2: Hora Punta)
    def asignar_tramo(h):
        if h in [7, 8, 9, 17, 18, 19]: return 2
        elif 10 <= h <= 16: return 1
        else: return 0
    df['tramo_hora'] = df['hr'].apply(asignar_tramo)
    # -----------------------------------------------

    # Nuestras nuevas variables independientes
    X = df[['temp_celsius', 'frio_extremo', 'calor_extremo', 'humedad_pct', 'viento_kmh', 'tramo_hora', 'workingday']]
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
# Activamos las "alarmas" si el usuario mueve el slider a extremos
frio_actual = 1 if temp_input < 12 else 0
calor_actual = 1 if temp_input > 28 else 0

def obtener_tramo_actual(h):
    if h in [7, 8, 9, 17, 18, 19]: return 2
    elif 10 <= h <= 16: return 1
    else: return 0
tramo_actual = obtener_tramo_actual(hora_input)

# Pasamos los datos al modelo
datos_actuales = np.array([[temp_input, frio_actual, calor_actual, hum_input, viento_input, tramo_actual, dia_laborable]])
prediccion_cruda = modelo.predict(datos_actuales)[0]
demanda_final = max(0, int(prediccion_cruda))

col1, col2 = st.columns([1, 1.5])
with col1:
    st.metric(label="Bicicletas necesarias en la calle", value=f"{demanda_final} 🚲")
    
    st.markdown("---")
    st.markdown("**Ecuación del Modelo (Ajustada):**")
    st.latex(r"Y = \beta_0 + \beta_1(Temp) + \beta_2(EsFrío) + \beta_3(EsCalor) \dots")

with col2:
    st.markdown("Impacto detallado por variable:")
    impactos = modelo.coef_ * datos_actuales[0]
    
    # Agrupamos el efecto de la temperatura base y restamos las penalizaciones si existen
    impacto_temp_efectiva = impactos[0] + impactos[1] + impactos[2]
    
    impactos_grafica = [impacto_temp_efectiva, impactos[3], impactos[4], impactos[5], impactos[6]]
    etiquetas = ['Temp. Efectiva (Con penalización)', 'Humedad', 'Viento', 'Tramo Horario', 'Día Laborable']
    
    fig, ax = plt.subplots(figsize=(7, 3.5))
    colores = ['#2ecc71' if x > 0 else '#e74c3c' for x in impactos_grafica]
    ax.barh(etiquetas, impactos_grafica, color=colores)
    ax.axvline(0, color='black', linewidth=1.2, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    st.pyplot(fig)
