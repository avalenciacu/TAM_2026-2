from pathlib import Path
import streamlit as st

st.set_page_config(page_title="TAM | Actividad N.º 2", layout="wide")
st.title("Actividad N.º 2 — Teoría de Aprendizaje de Máquina")
st.caption("Universidad Nacional de Colombia · Manizales · 2026-II")
sections = ["01. Redes densas", "02. Redes convolucionales", "03. Regresión", "04. Series temporales", "05. Agentes RAG"]
section = st.sidebar.radio("Laboratorio 2", sections)
st.sidebar.caption("Modelos entrenados en Colab · Inferencia sin reentrenamiento")
try:
    if section.startswith("01"):
        from vision import mostrar
        mostrar(False)
    elif section.startswith("02"):
        from vision import mostrar
        mostrar(True)
    elif section.startswith("03"):
        from regression import mostrar
        mostrar()
    elif section.startswith("04"):
        from series import mostrar
        mostrar()
    else:
        from rag_ui import mostrar
        mostrar()
except Exception as exc:
    st.error("No se pudo completar esta sección. Las otras secciones siguen disponibles.")
    with st.expander("Detalle técnico"):
        st.text(str(exc))
