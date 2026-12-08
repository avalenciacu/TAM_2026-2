from pathlib import Path
import streamlit as st
import numpy as np
ROOT = Path(__file__).resolve().parent

@st.cache_resource
def cargar_modelo(relative):
    import keras
    return keras.models.load_model(ROOT / "modelos" / relative, compile=False, safe_mode=True)

def inferir(modelo, x):
    return np.asarray(modelo(np.asarray(x, dtype=np.float32), training=False))

def arquitectura(modelo):
    with st.expander("Arquitectura y parámetros"):
        st.metric("Parámetros", f"{modelo.count_params():,}")
        st.dataframe([{"Capa":l.name,"Tipo":type(l).__name__,"Parámetros":l.count_params()} for l in modelo.layers], hide_index=True)
