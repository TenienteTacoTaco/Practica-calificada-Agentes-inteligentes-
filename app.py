"""
FlightDelay LIM — Predictor de retrasos del Aeropuerto Internacional Jorge Chavez (LIM)
PC2 — Construccion e Implementacion de una Herramienta Interactiva de ML
Tarea: Clasificacion binaria (Retrasado: 0/1)

Ejecutar:  streamlit run app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

st.set_page_config(page_title="FlightDelay LIM", page_icon="✈", layout="wide")

NAVY = "#1F3A93"
ORANGE = "#E67E22"

# ----------------------------------------------------------------------------
# Carga de datos y entrenamiento (cacheado)
# ----------------------------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_excel("prediccion_retrasos_jorge_chavez_lim_150.xlsx")
    df["Hora_num"] = df["Hora_Programada"].apply(
        lambda t: t.hour + t.minute / 60 if hasattr(t, "hour") else float(str(t).split(":")[0])
    )
    return df

@st.cache_resource
def train_model(df):
    data = df.drop(columns=["ID_Vuelo", "Hora_Programada"])
    y = data["Retrasado"]
    X = data.drop(columns=["Retrasado"])
    cat = ["Aerolinea", "Destino", "Mes", "Tipo_Vuelo", "Condicion_Climatica", "Terminal"]
    X = pd.get_dummies(X, columns=cat)
    cols = X.columns
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler().fit(Xtr)
    model = LogisticRegression(max_iter=1000, random_state=42).fit(scaler.transform(Xtr), ytr)
    acc = model.score(scaler.transform(Xte), yte)
    return model, scaler, cols, acc

df = load_data()
model, scaler, feat_cols, test_acc = train_model(df)

# ----------------------------------------------------------------------------
# Sidebar / navegacion
# ----------------------------------------------------------------------------
st.sidebar.markdown(f"<h1 style='color:{NAVY}'>✈ FlightDelay LIM</h1>", unsafe_allow_html=True)
st.sidebar.caption("Predictor de retrasos · Aeropuerto Jorge Chavez")
panel = st.sidebar.radio("Navegacion", ["📊 Panel A — Analisis de Datos",
                                        "🔮 Panel B — Prediccion"])

# ============================================================================
# PANEL A — ANALISIS DE DATOS
# ============================================================================
if panel.startswith("📊"):
    st.title("Panel A — Analisis Exploratorio")
    st.caption(f"Exploracion interactiva de {len(df)} vuelos del Aeropuerto Internacional Jorge Chavez (LIM)")

    # Filtros interactivos
    st.sidebar.markdown("### Filtros")
    aero = st.sidebar.multiselect("Aerolinea", sorted(df["Aerolinea"].unique()),
                                  default=sorted(df["Aerolinea"].unique()))
    clima = st.sidebar.multiselect("Condicion climatica", sorted(df["Condicion_Climatica"].unique()),
                                   default=sorted(df["Condicion_Climatica"].unique()))
    tipo = st.sidebar.multiselect("Tipo de vuelo", sorted(df["Tipo_Vuelo"].unique()),
                                  default=sorted(df["Tipo_Vuelo"].unique()))
    traf = st.sidebar.slider("Trafico de pista (rango)", 2, 9, (2, 9))

    d = df[df["Aerolinea"].isin(aero) & df["Condicion_Climatica"].isin(clima) &
           df["Tipo_Vuelo"].isin(tipo) &
           df["Trafico_Pista"].between(traf[0], traf[1])]

    # KPIs
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Vuelos registrados", len(d))
    c2.metric("Vuelos retrasados", int(d["Retrasado"].sum()))
    rate = (d["Retrasado"].mean() * 100) if len(d) else 0
    c3.metric("Tasa de retraso", f"{rate:.1f}%")
    c4.metric("Trafico de pista medio", f"{d['Trafico_Pista'].mean():.1f}" if len(d) else "-")

    # Visualizaciones interactivas
    g1, g2 = st.columns(2)
    with g1:
        vc = d["Retrasado"].map({0: "A tiempo", 1: "Retrasado"}).value_counts().reset_index()
        vc.columns = ["Estado", "Vuelos"]
        fig = px.bar(vc, x="Estado", y="Vuelos", color="Estado",
                     color_discrete_map={"A tiempo": NAVY, "Retrasado": ORANGE},
                     title="Distribucion de la variable objetivo")
        st.plotly_chart(fig, use_container_width=True)
    with g2:
        cl = d.groupby("Condicion_Climatica")["Retrasado"].mean().mul(100).reset_index()
        fig = px.bar(cl, x="Condicion_Climatica", y="Retrasado", color="Condicion_Climatica",
                     title="Tasa de retraso por condicion climatica (%)",
                     labels={"Retrasado": "% retrasados"})
        st.plotly_chart(fig, use_container_width=True)

    g3, g4 = st.columns(2)
    with g3:
        fig = px.box(d, x=d["Retrasado"].map({0: "A tiempo", 1: "Retrasado"}),
                     y="Trafico_Pista", color=d["Retrasado"].map({0: "A tiempo", 1: "Retrasado"}),
                     color_discrete_map={"A tiempo": NAVY, "Retrasado": ORANGE},
                     title="Trafico de pista segun estado", labels={"x": "Estado"})
        st.plotly_chart(fig, use_container_width=True)
    with g4:
        al = d.groupby("Aerolinea")["Retrasado"].mean().mul(100).sort_values().reset_index()
        fig = px.bar(al, x="Retrasado", y="Aerolinea", orientation="h",
                     title="Tasa de retraso por aerolinea (%)",
                     labels={"Retrasado": "% retrasados"})
        fig.update_traces(marker_color=NAVY)
        st.plotly_chart(fig, use_container_width=True)

# ============================================================================
# PANEL B — ANALISIS PREDICTIVO
# ============================================================================
else:
    st.title("Panel B — Analisis Predictivo")
    st.caption("Ingresa las condiciones del vuelo y obten la probabilidad de retraso "
               "(modelo: Regresion Logistica)")

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Datos del vuelo")
        in_aero = st.selectbox("Aerolinea", sorted(df["Aerolinea"].unique()))
        in_dest = st.selectbox("Destino", sorted(df["Destino"].unique()))
        in_tipo = st.selectbox("Tipo de vuelo", sorted(df["Tipo_Vuelo"].unique()))
        in_clima = st.selectbox("Condicion climatica", sorted(df["Condicion_Climatica"].unique()))
        in_term = st.selectbox("Terminal", sorted(df["Terminal"].unique()))
        in_mes = st.selectbox("Mes", list(df["Mes"].unique()))
        in_hora = st.slider("Hora programada", 0.0, 23.5, 19.5, 0.5)
        in_traf = st.slider("Trafico de pista", 2, 9, 7)
        go = st.button("🔮 Predecir retraso", use_container_width=True)

    with right:
        st.subheader("Resultado de la prediccion")
        if go:
            row = pd.DataFrame([{
                "Trafico_Pista": in_traf, "Hora_num": in_hora,
                "Aerolinea": in_aero, "Destino": in_dest, "Mes": in_mes,
                "Tipo_Vuelo": in_tipo, "Condicion_Climatica": in_clima, "Terminal": in_term
            }])
            row = pd.get_dummies(row).reindex(columns=feat_cols, fill_value=0)
            proba = model.predict_proba(scaler.transform(row))[0]
            p_delay = proba[1] * 100
            if p_delay >= 50:
                st.error(f"### ⚠ RETRASO PROBABLE\n# {p_delay:.1f}%\nConfianza del modelo")
            else:
                st.success(f"### ✅ VUELO A TIEMPO\n# {100 - p_delay:.1f}%\nConfianza del modelo")
            st.progress(int(p_delay))
            st.write(f"**A tiempo:** {100 - p_delay:.1f}%  |  **Retrasado:** {p_delay:.1f}%")
            st.info(
                f"**¿Que significa?** Bajo las condiciones ingresadas "
                f"({in_clima.lower()}, trafico {in_traf}/9, vuelo {in_tipo.lower()} en {in_term}), "
                f"el modelo estima esta probabilidad de retraso. Sirve para anticipar al pasajero "
                f"o reasignar slots operativos."
            )
        else:
            st.info("Completa el formulario y presiona **Predecir retraso**.")

st.sidebar.markdown("---")
st.sidebar.caption(f"Accuracy en test: {test_acc:.1%} · Russell & Norvig (2020); Geron (2022)")
