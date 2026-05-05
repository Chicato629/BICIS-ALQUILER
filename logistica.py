import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
import matplotlib.pyplot as plt

st.set_page_config(page_title="Gemelo Logístico", layout="wide")
st.title("📦 Centro de Mando Logístico Inteligente")
st.markdown("Predicción de **Personal Necesario** y **Riesgo de Saturación** mediante Machine Learning (Regresión Múltiple y Regresión Logística).")

# --- 1. GENERADOR DE DATOS SINTÉTICOS Y ENTRENAMIENTO ---
@st.cache_resource
def preparar_modelos():
    # Generamos 1000 días de historial logístico inventado pero lógico
    np.random.seed(42)
    n_dias = 1000
    
    pales_in = np.random.randint(500, 3000, n_dias)
    pales_out = np.random.randint(500, 3500, n_dias)
    ocupacion = np.random.randint(2000, 6000, n_dias) # Capacidad max 6200
    retraso_camiones = np.random.randint(0, 40, n_dias) # % de camiones tarde
    
    # Lógica de negocio para calcular personal histórico
    trabajadores = 3 + (pales_in / 300) + (pales_out / 250) + (retraso_camiones / 10)
    trabajadores = np.round(trabajadores + np.random.normal(0, 1.5, n_dias)).astype(int)
    
    # Lógica para cuello de botella (Si hay mucha ocupación y entran muchos pales)
    score_saturacion = (pales_in * 1.5) + (ocupacion * 1.2) + (retraso_camiones * 50)
    umbral_colapso = np.percentile(score_saturacion, 80) # El 20% de los peores días colapsó
    cuellos_botella = (score_saturacion > umbral_colapso).astype(int)
    
    df = pd.DataFrame({
        'pales_in': pales_in, 'pales_out': pales_out, 
        'ocupacion': ocupacion, 'retraso': retraso_camiones,
        'trabajadores': trabajadores, 'colapso': cuellos_botella
    })
    
    # Definimos variables predictoras (X)
    X = df[['pales_in', 'pales_out', 'ocupacion', 'retraso']]
    
    # Entrenamos Modelo 1: Personal (Regresión Lineal)
    modelo_personal = LinearRegression()
    modelo_personal.fit(X, df['trabajadores'])
    
    # Entrenamos Modelo 2: Colapso (Regresión Logística)
    modelo_colapso = LogisticRegression()
    modelo_colapso.fit(X, df['colapso'])
    
    return modelo_personal, modelo_colapso

modelo_personal, modelo_colapso = preparar_modelos()

# --- 2. INTERFAZ DEL USUARIO (Centro de mando) ---
st.sidebar.header("📊 Datos del Turno Actual")
st.sidebar.caption("Nave de 5000m² | Capacidad: 6200 palés")

in_input = st.sidebar.slider("Palés Previstos (Entrada)", 0, 4000, 1500, 50)
out_input = st.sidebar.slider("Palés Previstos (Salida)", 0, 4000, 2000, 50)
ocup_input = st.sidebar.slider("Ocupación Actual (Palés)", 0, 6200, 4500, 100)
retraso_input = st.sidebar.slider("Retraso Previsto de Camiones (%)", 0, 100, 10, 5)

# --- 3. PREDICCIONES ---
datos_turno = np.array([[in_input, out_input, ocup_input, retraso_input]])

# Predicción 1: Personal
pred_personal = max(0, int(np.round(modelo_personal.predict(datos_turno)[0])))

# Predicción 2: Riesgo de Colapso (Probabilidad)
prob_colapso = modelo_colapso.predict_proba(datos_turno)[0][1] * 100

# --- 4. VISUALIZACIÓN ---
col1, col2 = st.columns(2)

with col1:
    st.subheader("👥 Previsión de Personal")
    st.metric(label="Operarios necesarios para cumplir los tiempos", value=f"{pred_personal} trabajadores")
    st.info("💡 **Insights del Modelo:** La entrada de mercancía y los retrasos exigen más personal que la salida por las tareas de ubicación.")

with col2:
    st.subheader("⚠️ Riesgo de Cuello de Botella")
    
    # Sistema de semáforo
    if prob_colapso < 30:
        color_alerta = "🟢 RIESGO BAJO"
        st.success(f"{color_alerta}: {prob_colapso:.1f}%")
    elif prob_colapso < 70:
        color_alerta = "🟡 RIESGO MEDIO"
        st.warning(f"{color_alerta}: {prob_colapso:.1f}%")
    else:
        color_alerta = "🔴 RIESGO CRÍTICO (Posible Colapso en Muelles)"
        st.error(f"{color_alerta}: {prob_colapso:.1f}%")
        
    st.progress(int(prob_colapso))

# Barra visual de ocupación
st.markdown("---")
st.subheader("Ocupación de la Nave (Estrés Físico)")
porcentaje_ocupacion = (ocup_input / 6200) * 100
st.progress(int(porcentaje_ocupacion))
st.caption(f"El almacén está al {porcentaje_ocupacion:.1f}% de su capacidad máxima (6200 palés). A partir del 85%, el riesgo de colapso aumenta exponencialmente.")
