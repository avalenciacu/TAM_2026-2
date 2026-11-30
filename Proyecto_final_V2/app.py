from pathlib import Path
import streamlit as st
import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf
from streamlit_drawable_canvas import st_canvas

st.title("Sigil Recognition V2")
st.write("Fuego △ · Agua ∼ · Tierra ○ · Aire ×")
st.write("Dibuja una runa con el dedo o el mouse.")
p = Path(__file__).parent / "modelo_simbolos.keras"
if not p.exists():
    st.warning("Sube el nuevo modelo_simbolos.keras de Colab a Proyecto_final_V2.")
    st.stop()

@st.cache_resource
def cargar():
    return tf.keras.models.load_model(p, compile=False)

def preparar(imagen):
    imagen = ImageOps.invert(imagen.convert("L"))
    bbox = imagen.point(lambda x: 255 if x > 32 else 0).getbbox()
    salida = Image.new("L", (32, 32))
    if bbox:
        im = ImageOps.contain(imagen.crop(bbox), (26, 26))
        salida.paste(im, ((32-im.width)//2, (32-im.height)//2))
    return np.asarray(salida, dtype="float32").reshape(1024)/255

umbral = st.slider("Umbral de aceptación (provisional)", 0.0, 1.0, 0.85, 0.01)
margen = st.slider("Margen mínimo entre las dos mejores clases", 0.0, 1.0, 0.20, 0.01)
if "lienzo" not in st.session_state:
    st.session_state.lienzo = 0
if st.button("Borrar"):
    st.session_state.lienzo += 1
    st.session_state.pop("scores", None)
canvas = st_canvas(stroke_width=12, stroke_color="#000000",
    background_color="#FFFFFF", height=260, width=260,
    drawing_mode="freedraw", key=str(st.session_state.lienzo),
    update_streamlit=True)
if st.button("Reconocer"):
    st.session_state.pop("scores", None)
    if canvas.image_data is not None:
        x = preparar(Image.fromarray(canvas.image_data.astype("uint8")))
        if x.max() <= 0.125:
            st.warning("Dibuja un símbolo primero.")
        else:
            st.session_state.scores = cargar().predict(x.reshape(1,1024),verbose=0)[0]
if "scores" in st.session_state:
    scores = st.session_state.scores
    nombres = ["Fuego","Agua","Tierra","Aire","Otros"]
    i = int(np.argmax(scores))
    diferencia = float(np.sort(scores)[-1]-np.sort(scores)[-2])
    st.bar_chart(dict(zip(nombres,map(float,scores))))
    st.write(f"Puntuación máxima: {scores[i]:.1%} | Margen: {diferencia:.1%}")
    if i==4 or scores[i]<umbral or diferencia<margen:
        st.warning("Rechazado: ningún poder autorizado.")
    else:
        st.success(nombres[i]+" "+["△","∼","○","×"][i])
    st.caption("Softmax no mide semejanza geométrica ni garantiza un acierto. Cambiar los controles vuelve a evaluar el último dibujo reconocido.")
