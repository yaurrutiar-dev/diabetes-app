import os

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

st.set_page_config(page_title="Riesgo de diabetes", page_icon="🩺", layout="wide")

# ------------------------------------------------------------------
# DISEÑO (estilos, banner, tarjeta de resultado)
# ------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Poppins', sans-serif; }
.block-container { padding-top: 1.5rem; max-width: 1100px; }

.hero {
    background: linear-gradient(135deg, #0f2027 0%, #2c5364 50%, #00b4d8 100%);
    border-radius: 22px; padding: 2.2rem 2.4rem; color: #ffffff;
    margin-bottom: 1.4rem; box-shadow: 0 12px 32px rgba(0, 180, 216, 0.28);
    position: relative; overflow: hidden;
}
.hero::after { content: "🩺"; position: absolute; right: 28px; top: 10px; font-size: 5.5rem; opacity: .18; }
.hero-title { font-size: 2.3rem; font-weight: 700; line-height: 1.15; margin: 0; }
.hero-sub { margin: .5rem 0 0; font-size: 1rem; opacity: .92; }
.hero-badges { margin-top: 1rem; }
.badge {
    display: inline-block; background: rgba(255,255,255,.16);
    border: 1px solid rgba(255,255,255,.35); border-radius: 999px;
    padding: .25rem .85rem; margin-right: .5rem; font-size: .8rem; font-weight: 500;
}

.seccion {
    font-size: 1.25rem; font-weight: 600; border-left: 6px solid #00b4d8;
    padding-left: .7rem; margin: 1.2rem 0 .8rem;
}
.chip {
    display: inline-block; background: rgba(0,180,216,.12); border: 1px solid rgba(0,180,216,.45);
    border-radius: 12px; padding: .5rem 1rem; margin: .3rem 0 .6rem; font-weight: 500;
}

div[data-baseweb="input"] { border-radius: 12px !important; }
div[data-baseweb="input"]:focus-within { box-shadow: 0 0 0 2px rgba(0,180,216,.55) !important; }

.stButton > button, .stFormSubmitButton > button {
    background: linear-gradient(90deg, #ff4b6e, #ff8e53); color: #ffffff; border: none;
    border-radius: 14px; padding: .75rem 2rem; font-weight: 600; font-size: 1.05rem;
    transition: transform .15s ease, box-shadow .15s ease;
}
.stButton > button:hover, .stFormSubmitButton > button:hover {
    transform: translateY(-2px); box-shadow: 0 8px 20px rgba(255, 75, 110, .38); color: #ffffff;
}

.resultado {
    border-radius: 22px; padding: 1.6rem 2rem; color: #ffffff;
    box-shadow: 0 12px 30px rgba(0,0,0,.18); animation: aparecer .6s ease;
}
.resultado .nivel { font-size: .95rem; letter-spacing: .12em; font-weight: 600; opacity: .95; }
.resultado .pct { font-size: 4rem; font-weight: 700; line-height: 1.05; }
.resultado .msg { font-size: 1rem; margin-top: .4rem; opacity: .97; }
.barra { background: rgba(255,255,255,.3); border-radius: 999px; height: 12px; margin-top: 1rem; }
.barra > div { background: #ffffff; height: 12px; border-radius: 999px; }
@keyframes aparecer { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }

section[data-testid="stSidebar"] { border-right: 3px solid #00b4d8; }
</style>
"""


def encabezado():
    st.markdown(
        """
        <div class="hero">
            <div class="hero-title">Predicción de riesgo de diabetes</div>
            <div class="hero-sub">Herramienta de apoyo a la decisión y de tamizaje.
            No reemplaza el diagnóstico médico ni las pruebas de laboratorio.</div>
            <div class="hero-badges">
                <span class="badge">🤖 Aprendizaje automático</span>
                <span class="badge">☁️ Desplegado en la nube</span>
                <span class="badge">📊 Dataset Pima Indians</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def seccion(texto):
    st.markdown(f'<div class="seccion">{texto}</div>', unsafe_allow_html=True)


def nivel_de_riesgo(prob, umbral):
    """Alto si alcanza el umbral, moderado si pasa del 60 % del umbral, bajo en otro caso."""
    if prob >= umbral:
        return ("RIESGO ALTO", "linear-gradient(135deg,#e74c3c,#c0392b)",
                "Se recomienda derivar a pruebas de laboratorio (glucosa en ayunas o "
                "hemoglobina glicosilada) y evaluación médica.")
    if prob >= umbral * 0.6:
        return ("RIESGO MODERADO", "linear-gradient(135deg,#f39c12,#e67e22)",
                "Conviene vigilar la glucosa y consultar con un profesional de salud.")
    return ("RIESGO BAJO", "linear-gradient(135deg,#27ae60,#16a085)",
            "Mantener controles preventivos, alimentación saludable y actividad física.")


def tarjeta_resultado(prob, umbral):
    nivel, fondo, mensaje = nivel_de_riesgo(prob, umbral)
    pct = prob * 100
    col1, col2 = st.columns([3, 2])
    with col1:
        st.markdown(
            f"""
            <div class="resultado" style="background:{fondo};">
                <div class="nivel">{nivel}</div>
                <div class="pct">{pct:.1f}%</div>
                <div class="msg">Probabilidad estimada de diabetes. {mensaje}</div>
                <div class="barra"><div style="width:{min(pct, 100):.1f}%"></div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        largo = 282.74  # longitud del semicírculo (pi * 90)
        llenado = largo * min(max(prob, 0), 1)
        components.html(
            f"""
            <style>
              body {{ margin:0; font-family: Poppins, sans-serif; text-align:center; }}
              .arco {{ transition: stroke-dasharray 1s ease; }}
            </style>
            <svg viewBox="0 0 220 135" width="100%">
              <defs>
                <linearGradient id="g" x1="0" x2="1">
                  <stop offset="0%" stop-color="#27ae60"/>
                  <stop offset="55%" stop-color="#f39c12"/>
                  <stop offset="100%" stop-color="#e74c3c"/>
                </linearGradient>
              </defs>
              <path d="M 20 115 A 90 90 0 0 1 200 115" fill="none"
                    stroke="#e5e7eb" stroke-width="18" stroke-linecap="round"/>
              <path class="arco" d="M 20 115 A 90 90 0 0 1 200 115" fill="none"
                    stroke="url(#g)" stroke-width="18" stroke-linecap="round"
                    stroke-dasharray="{llenado:.1f} {largo}"/>
              <text x="110" y="100" text-anchor="middle" font-size="30"
                    font-weight="700" fill="#374151">{pct:.0f}%</text>
              <text x="110" y="125" text-anchor="middle" font-size="11"
                    fill="#6b7280">umbral de alerta: {umbral*100:.0f}%</text>
            </svg>
            """,
            height=170,
        )


st.markdown(CSS, unsafe_allow_html=True)

# ------------------------------------------------------------------
# MODELO (igual que antes: SVM lineal, C=10, partición 80/20, semilla 42)
# ------------------------------------------------------------------
def ruta_dataset():
    """Acepta el nombre normal o el que deja GitHub al subir el archivo dos veces."""
    for nombre in ("dataset_final.csv", "dataset_final (1).csv"):
        if os.path.exists(nombre):
            return nombre
    raise FileNotFoundError("No se encontró dataset_final.csv en el repositorio.")


@st.cache_resource
def entrenar_modelo():
    """Entrena la configuración seleccionada en el experimento (SVM lineal, C=10)
    con la misma partición 80/20 y semilla 42 del informe."""
    df = pd.read_csv(ruta_dataset())
    X, y = df.drop(columns="Resultado"), df["Resultado"]
    X_tr, _, y_tr, _ = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
    modelo = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("m", SVC(kernel="linear", C=10, probability=True, random_state=42)),
    ])
    return modelo.fit(X_tr, y_tr)


modelo = entrenar_modelo()

# ------------------------------------------------------------------
# PÁGINA
# ------------------------------------------------------------------
encabezado()

with st.sidebar:
    st.header("Ajustes")
    umbral = st.slider("Umbral de alerta", 0.10, 0.90, 0.50, 0.05,
        help="Con un umbral más bajo el sistema alerta a más pacientes (mayor sensibilidad, más falsas alarmas).")
    st.info("Modelo: SVM lineal entrenada con el dataset Pima Indians Diabetes "
            "(mujeres de al menos 21 años).")

tab1, tab2 = st.tabs(["🩺 Predicción", "ℹ️ Acerca del modelo"])

with tab1:
    seccion("Datos del paciente")
    c1, c2 = st.columns(2)
    with c1:
        embarazos = st.number_input("Número de embarazos", 0, 20, 1)
        glucosa = st.number_input("Glucosa (mg/dL)", 40, 300, 100)
        presion = st.number_input("Presión arterial diastólica (mm Hg)", 30, 140, 70)
        edad = st.number_input("Edad (años)", 21, 90, 35)
    with c2:
        peso = st.number_input("Peso (kg)", 30.0, 200.0, 70.0, 0.5)
        talla = st.number_input("Talla (m)", 1.20, 2.10, 1.60, 0.01)
        pedigri = st.number_input("Antecedentes familiares (función de pedigrí)", 0.0, 2.5, 0.4, 0.01,
            help="Valor entre 0 y 2,5 aprox. Cuanto mayor, más antecedentes familiares de diabetes.")
    imc = peso / talla**2
    st.markdown(f'<div class="chip">IMC calculado: <b>{imc:.1f} kg/m²</b></div>', unsafe_allow_html=True)

    seccion("Datos opcionales")
    st.caption("Si no se tienen, marca la casilla y el sistema usa un valor típico.")
    c3, c4 = st.columns(2)
    with c3:
        sin_pliegue = st.checkbox("No dispongo del pliegue cutáneo", value=True)
        pliegue = np.nan if sin_pliegue else st.number_input("Pliegue del tríceps (mm)", 5, 100, 25)
    with c4:
        sin_insulina = st.checkbox("No dispongo de la insulina", value=True)
        insulina = np.nan if sin_insulina else st.number_input("Insulina a las 2 h (µU/mL)", 10, 900, 100)

    if st.button("Calcular riesgo", type="primary"):
        fila = pd.DataFrame([[embarazos, glucosa, presion, pliegue, insulina, imc, pedigri, edad]],
            columns=["Embarazos", "Glucosa", "PresionArterial", "PliegueCutaneo", "Insulina", "IMC", "Pedigri", "Edad"])
        prob = float(modelo.predict_proba(fila)[0, 1])
        seccion("Resultado")
        tarjeta_resultado(prob, umbral)
        st.caption("El resultado es una estimación estadística; la decisión final corresponde al profesional de salud. "
                   "Los datos ingresados no se almacenan.")

with tab2:
    seccion("Sobre el modelo")
    st.write(
        "El modelo seleccionado es una **máquina de soporte vectorial (SVM) con núcleo lineal** (C = 10), "
        "entrenada con el dataset público **Pima Indians Diabetes** (768 registros de mujeres de al menos 21 años). "
        "Los valores faltantes se imputan con la mediana y las variables se estandarizan. "
        "El entrenamiento usa el 80 % de los datos y la evaluación el 20 % restante (semilla 42)."
    )
    seccion("Desempeño de los seis modelos en el conjunto de prueba")
    tabla = pd.DataFrame(
        [
            ["Regresión logística (línea base)", 0.688, 0.565, 0.481, 0.80, 0.520, 0.810],
            ["Árbol de decisión", 0.773, 0.651, 0.759, 0.78, 0.701, 0.782],
            ["Random Forest", 0.740, 0.667, 0.519, 0.86, 0.583, 0.814],
            ["XGBoost", 0.740, 0.652, 0.556, 0.84, 0.600, 0.820],
            ["SVM lineal (seleccionado)", 0.701, 0.591, 0.481, 0.82, 0.531, 0.814],
            ["Red neuronal (MLP)", 0.727, 0.603, 0.648, 0.77, 0.625, 0.799],
        ],
        columns=["Modelo", "Exactitud", "Precisión", "Sensibilidad", "Especificidad", "F1", "AUC-ROC"],
    )
    st.dataframe(tabla, hide_index=True, use_container_width=True)
    seccion("Limitaciones")
    st.write(
        "- Los datos provienen de una población específica y **no de Guadalupe**; se requiere validación con datos locales.\n"
        "- La sensibilidad del modelo seleccionado es baja (0,481): bajar el umbral de alerta ayuda a detectar más casos, "
        "a costa de más falsas alarmas.\n"
        "- Es una herramienta de apoyo y tamizaje; **no reemplaza** el diagnóstico médico ni las pruebas de laboratorio."
    )
