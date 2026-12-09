import streamlit as st
st.set_page_config(page_title="TAM | Actividad N.º 2",layout="wide")
st.title("Actividad N.º 2 — Teoría de Aprendizaje de Máquina")
st.caption("Universidad Nacional de Colombia · Manizales · 2026-II")
sections=["01. Reconocimiento MLP y CNN","02. Regresión y aproximación de funciones","03. Predicción de series temporales","04. Agentes RAG"]
section=st.sidebar.radio("Laboratorio 2",sections)
st.sidebar.caption("Inferencia con modelos guardados · Experimentos opcionales")
try:
    if section.startswith("01"):
        from vision_compare import mostrar
    elif section.startswith("02"):
        from regression import mostrar
    elif section.startswith("03"):
        from series import mostrar
    else:
        def mostrar():
            st.header("Agente inteligente RAG")
            st.info("Próximamente: implementación del agente inteligente.")
    mostrar()
except Exception as exc:
    st.error("No se pudo completar esta sección. Las otras secciones siguen disponibles.")
    with st.expander("Detalle técnico"): st.text(str(exc))
