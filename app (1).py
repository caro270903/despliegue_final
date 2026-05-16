import streamlit as st
import pandas as pd
import numpy as np
import joblib


@st.cache_resource
def cargar_artefactos():
    modelo          = joblib.load("modelo_salary.joblib")
    scaler          = joblib.load("scaler.joblib")
    label_encoders  = joblib.load("label_encoders.joblib")
    ohe             = joblib.load("onehot_encoder_final.joblib")
    feature_columns = joblib.load("feature_columns.joblib")
    return modelo, scaler, label_encoders, ohe, feature_columns


modelo, scaler, label_encoders, ohe, feature_columns = cargar_artefactos()


def group_job_titles(job_title):
    if job_title in ["AI Engineer", "Machine Learning Engineer", "Data Scientist"]:
        return "AI_ML_Data"
    elif job_title in ["Backend Developer", "Frontend Developer", "Software Engineer"]:
        return "Software_Dev"
    elif job_title == "Data Analyst":
        return "Data_Analyst"
    elif job_title in ["Cloud Engineer", "DevOps Engineer"]:
        return "Cloud_DevOps"
    elif job_title in ["Business Analyst", "Product Manager"]:
        return "Business_Product"
    else:
        return "Other"


def predecir_salario(job_title, experience_years, education_level,
                     skills_count, company_size, location, certifications):
    df = pd.DataFrame([{
        "experience_years": experience_years,
        "skills_count":     skills_count,
        "certifications":   certifications,
        "education_level":  education_level,
        "company_size":     company_size,
        "job_category":     group_job_titles(job_title),
        "location":         location
    }])

    # Label Encoding
    for col in ["education_level", "company_size"]:
        df[col] = label_encoders[col].transform(df[col])

    # One-Hot Encoding
    ohe_cols   = ["job_category", "location"]
    ohe_result = ohe.transform(df[ohe_cols])
    ohe_names  = ohe.get_feature_names_out(ohe_cols)
    df_ohe     = pd.DataFrame(ohe_result, columns=ohe_names)
    df         = pd.concat([df.drop(columns=ohe_cols), df_ohe], axis=1)

    # Alinear columnas y escalar
    df = df.reindex(columns=feature_columns, fill_value=0)
    df_scaled = pd.DataFrame(scaler.transform(df), columns=feature_columns)

    return modelo.predict(df_scaled)[0]


# ── Interfaz ──
st.set_page_config(page_title="Predictor Salarial Tech", page_icon="💼", layout="centered")
st.title("💼 Predictor de Salario — Sector Tecnológico Global")
st.markdown("Ingresa el perfil del profesional para estimar su salario anual en USD.")
st.divider()

col1, col2 = st.columns(2)

with col1:
    job_title = st.selectbox("Cargo", [
        "AI Engineer", "Data Analyst", "Frontend Developer", "Backend Developer",
        "Product Manager", "Machine Learning Engineer", "DevOps Engineer",
        "Data Scientist", "Cloud Engineer", "Software Engineer",
        "Business Analyst", "Cybersecurity Analyst"
    ])
    experience_years = st.slider("Años de Experiencia", 0, 40, 5)
    education_level  = st.selectbox("Nivel Educativo", ["High School", "Diploma", "Bachelor", "Master", "PhD"])
    skills_count     = st.slider("Número de Habilidades", 1, 30, 10)

with col2:
    company_size  = st.selectbox("Tamaño de Empresa", ["Startup", "Small", "Medium", "Large", "Enterprise"])
    location      = st.selectbox("Ubicación", ["India", "Australia", "Singapore", "Canada", "Sweden",
                                               "USA", "Netherlands", "UK", "Germany"])
    certifications = st.slider("Número de Certificaciones", 0, 30, 2)

st.divider()

if st.button("Predecir Salario", use_container_width=True, type="primary"):
    salario = predecir_salario(
        job_title, experience_years, education_level,
        skills_count, company_size, location, certifications
    )
    st.success(f"### 💰 Salario Anual Estimado: **${salario:,.2f} USD**")
    st.caption(f"Modelo: Gradient Boosting Regressor | Error promedio esperado: ±$8,257 USD (MAE)")

    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Mensual (aprox.)",    f"${salario/12:,.0f} USD")
    col_b.metric("Quincenal (aprox.)",  f"${salario/24:,.0f} USD")
    col_c.metric("Diario (aprox.)",     f"${salario/365:,.0f} USD")
