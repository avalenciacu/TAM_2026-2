from pathlib import Path
import streamlit as st
import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf
from streamlit_drawable_canvas import st_canvas

st.title("Sigil Recognition")
st.write("Dibuja una runa con el dedo o el mouse.")
p = Path(__file__).parent / "modelo_simbolos.keras"
if not p.exists():
    st.warning("Sube modelo_simbolos.keras generado en Colab a esta carpeta.")
    st.stop()

@st.cache_resource
def cargar():
    return tf.keras.models.load_model(p, compile=False)

umbral = st.slider("Umbral de aceptación (provisional)", 0.0, 1.0, 0.85)
if "lienzo" not in st.session_state:
    st.session_state.lienzo = 0
if st.button("Borrar"):
    st.session_state.lienzo += 1
canvas = st_canvas(stroke_width=12, stroke_color="#000000",
    background_color="#FFFFFF", height=260, width=260,
    drawing_mode="freedraw", key=str(st.session_state.lienzo),
    update_streamlit=True)

if st.button("Reconocer") and canvas.image_data is not None:
    ink = ImageOps.invert(Image.fromarray(canvas.image_data.astype("uint8")).convert("L"))
    bbox = ink.point(lambda x: 255 if x > 32 else 0).getbbox()
    if bbox is None:
        st.warning("Dibuja un símbolo primero.")
        st.stop()
    im = ImageOps.contain(ink.crop(bbox), (26, 26))
    out = Image.new("L", (32, 32))
    out.paste(im, ((32-im.width)//2, (32-im.height)//2))
    x = np.asarray(out, dtype="float32").reshape(1, 1024)/255
    scores = cargar().predict(x, verbose=0)[0]
    i = int(np.argmax(scores))
    nombres = ["Fuego", "Agua", "Tierra", "Aire", "Otros"]
    st.bar_chart(dict(zip(nombres, map(float,scores))))
    if i == 4 or scores[i] < umbral or np.sort(scores)[-1]-np.sort(scores)[-2] < 0.2:
        st.warning("Rechazado: ningún poder autorizado.")
    else:
        st.success(nombres[i] + " " + ["△","∿","◇","ϟ"][i])
    st.caption("Puntuación softmax: no es una garantía de acierto.")
