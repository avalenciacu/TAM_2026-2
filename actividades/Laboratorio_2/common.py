from pathlib import Path
import json
import tempfile
import zipfile
import streamlit as st
import numpy as np
ROOT = Path(__file__).resolve().parent

def _compat_config(obj):
    if isinstance(obj, dict):
        for key in ("input_axes", "output_axes", "quantization_config"):
            if key in obj and obj[key] is None:
                del obj[key]
        for val in obj.values():
            _compat_config(val)
    elif isinstance(obj, list):
        for val in obj:
            _compat_config(val)

@st.cache_resource
def cargar_modelo(relative):
    import keras
    path = ROOT / "modelos" / relative
    try:
        return keras.models.load_model(path, compile=False, safe_mode=True)
    except (TypeError, ValueError):
        # Modelos originales de Colab; compatibilidad con versiones anteriores.
        # Solo se quitan campos opcionales nulos de una copia temporal.
        with tempfile.TemporaryDirectory() as tmp:
            compatible = Path(tmp) / path.name
            with zipfile.ZipFile(path) as original, zipfile.ZipFile(compatible, "w") as out:
                for name in original.namelist():
                    raw = original.read(name)
                    if name == "config.json":
                        cfg = json.loads(raw)
                        _compat_config(cfg)
                        raw = json.dumps(cfg).encode("utf-8")
                    out.writestr(name, raw)
            return keras.models.load_model(compatible, compile=False, safe_mode=True)

def inferir(modelo, x):
    return np.asarray(modelo(np.asarray(x, dtype=np.float32), training=False))

def arquitectura(modelo):
    with st.expander("Arquitectura y parámetros"):
        st.metric("Parámetros", f"{modelo.count_params():,}")
        st.dataframe([{"Capa":l.name,"Tipo":type(l).__name__,"Parámetros":l.count_params()} for l in modelo.layers], hide_index=True)
