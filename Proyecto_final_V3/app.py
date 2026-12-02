import streamlit as st
import numpy as np
from PIL import Image, UnidentifiedImageError
from core import ROOT, NAMES, SYMBOLS, prepare, decision
st.set_page_config(page_title="Sigil Recognition", page_icon="✦")
st.title("Sigil Recognition · TAM")
st.caption("Clasificación de símbolos manuscritos con redes neuronales.")
@st.cache_resource
def load_model(version, stamp):
    import tensorflow as tf
    path = ROOT / "models" / (version + ".keras")
    model = tf.keras.models.load_model(path, compile=False)
    if model.input_shape[-1] != 1024 or model.output_shape[-1] != 5:
        raise ValueError("Se requiere entrada de 1024 y salida de 5.")
    return model

def infer(version, x):
    path = ROOT / "models" / (version + ".keras")
    if not path.is_file():
        raise FileNotFoundError("Falta models/" + version + ".keras")
    return load_model(version, path.stat().st_mtime_ns).predict(x, verbose=0)[0]

section = st.sidebar.radio("Sección", ["Reconocimiento", "Comparar versiones", "Modelos y entrenamiento"])
if section == "Modelos y entrenamiento":
    for v in ("v1","v2"):
        path = ROOT / "models" / (v+".keras")
        st.subheader(v.upper())
        st.write(" · ".join(SYMBOLS[v]))
        st.write("Modelo presente" if path.is_file() else "Modelo pendiente")
        st.markdown("[Abrir cuaderno en Colab](https://colab.research.google.com/github/avalenciacu/TAM_2026-2/blob/main/Proyecto_final_V3/notebooks/entrenar_"+v+".ipynb)")
    st.info("Los modelos existentes se reutilizan. No se han medido aquí sus métricas de prueba.")
    st.stop()

versions = ["v1","v2"] if section == "Comparar versiones" else [st.sidebar.selectbox("Modelo", ["v2","v1"])]
for v in versions:
    st.write(v.upper()+": "+" · ".join(f"{n} {s}" for n,s in zip(NAMES[:4],SYMBOLS[v][:4])))
threshold = st.sidebar.slider("Umbral", 0., 1., .85, .01)
margin = st.sidebar.slider("Margen", 0., 1., .20, .01)
method = st.radio("Entrada", ["Dibujar", "Subir imagen"], horizontal=True)
image = None
st.session_state.setdefault("canvas_id",0)
if method == "Dibujar":
    if st.button("Borrar"):
        st.session_state.canvas_id += 1
        st.session_state.pop("last_x",None)
    try:
        from streamlit_drawable_canvas import st_canvas
        canvas = st_canvas(stroke_width=12,stroke_color="#000000",background_color="#FFFFFF",
            height=260,width=260,drawing_mode="freedraw",update_streamlit=True,
            key="canvas_"+str(st.session_state.canvas_id))
        if canvas.image_data is not None:
            image = Image.fromarray(canvas.image_data.astype("uint8"))
    except Exception:
        st.warning("Lienzo no disponible. Usa Subir imagen.")
else:
    upload = st.file_uploader("Símbolo oscuro sobre fondo blanco", type=["png","jpg","jpeg"])
    if upload:
        try:
            image = Image.open(upload)
            if image.width*image.height > 16000000:
                st.error("Imagen demasiado grande.")
                image = None
            else:
                image.load()
                st.image(image,width=180)
        except (UnidentifiedImageError,OSError,ValueError):
            st.error("No se pudo leer la imagen.")
            image = None
if st.button("Reconocer",type="primary"):
    st.session_state.pop("last_x",None)
    if image is None:
        st.warning("Dibuja o carga un símbolo.")
    else:
        x = prepare(image)
        if x.max() <= .125:
            st.warning("No se detectó tinta.")
        else:
            st.session_state.last_x = x
if "last_x" in st.session_state:
    x = st.session_state.last_x
    st.caption("Resultados del último símbolo reconocido.")
    st.image(x.reshape(32,32),width=128,clamp=True)
    for v in versions:
        st.subheader(v.upper())
        try:
            scores = infer(v,x)
            i,gap,accepted = decision(scores,threshold,margin)
            st.bar_chart(dict(zip(NAMES,map(float,scores))))
            st.write(f"Puntuación máxima: {scores[i]:.1%} · margen: {gap:.1%}")
            if accepted:
                st.success(NAMES[i]+" "+SYMBOLS[v][i])
            else:
                st.warning("Símbolo rechazado.")
        except Exception as e:
            st.error("No se pudo ejecutar "+v+": "+str(e))
    st.caption("Softmax no es una garantía de acierto. V1 y V2 tienen vocabularios diferentes; esta comparación no equivale a una evaluación experimental.")
