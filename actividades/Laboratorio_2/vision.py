import base64
import io
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageOps
from common import cargar_modelo, inferir, arquitectura

canvas = components.declare_component("tam_canvas", path=str(Path(__file__).with_name("canvas")))

def preparar(im, invertir=False):
    im = im.convert("L")
    if invertir:
        im = ImageOps.invert(im)
    # Ajuste al formato MNIST: dígito centrado sobre fondo negro.
    arr = np.asarray(im)
    bbox = Image.fromarray((arr > 35).astype("uint8") * 255).getbbox()
    if bbox is None:
        return None
    im = im.crop(bbox)
    im.thumbnail((20,20), Image.Resampling.LANCZOS)
    out = Image.new("L", (28,28), 0)
    out.paste(im, ((28-im.width)//2,(28-im.height)//2))
    return np.asarray(out, dtype=np.float32)

def mostrar(cnn=False):
    key = "cnn" if cnn else "denso"
    st.header("Reconocimiento de dígitos — " + ("CNN" if cnn else "MLP"))
    modelo = cargar_modelo("modelo_"+key+".keras")
    arquitectura(modelo)
    st.caption("Entrada MNIST de 28 × 28 píxeles; intensidad 0–255, como en el cuaderno original.")
    modo = st.radio("Entrada", ["Dibujar", "Subir imagen"], horizontal=True, key=key)
    img = None
    if modo == "Dibujar":
        data = canvas(key=key+"_draw", default=None)
        if data:
            raw = base64.b64decode(data.split(",",1)[1], validate=True)
            img = preparar(Image.open(io.BytesIO(raw)))
    else:
        f = st.file_uploader("Imagen de un dígito", type=["png","jpg","jpeg"], key=key+"_file")
        invertir = st.checkbox("Invertir fondo blanco", value=True, key=key+"_invert")
        if f:
            if f.size > 5*1024*1024:
                st.warning("Usa una imagen de hasta 5 MB.")
                return
            img = preparar(Image.open(f), invertir)
    if img is None:
        st.info("Dibuja o sube un dígito para obtener una predicción.")
        return
    x = img.reshape((1,28,28,1) if cnn else (1,784))
    prob = inferir(modelo,x)[0]
    a,b = st.columns(2)
    with a:
        st.image(img.astype("uint8"), width=168, caption="Entrada procesada")
        st.metric("Dígito predicho", int(prob.argmax()))
        st.metric("Probabilidad", f"{prob.max()*100:.2f}%")
    with b:
        st.bar_chart(pd.DataFrame({"Probabilidad":prob}, index=[str(i) for i in range(10)]))
    import keras
    if cnn:
        layers=[l for l in modelo.layers if isinstance(l,keras.layers.Conv2D)]
        capa=st.selectbox("Capa convolucional", [l.name for l in layers], index=len(layers)-1)
        layer=modelo.get_layer(capa)
        pesos=layer.get_weights()[0]
        i=st.slider("Filtro",0,pesos.shape[-1]-1,0,key=key+capa)
        c=st.slider("Canal del kernel",0,pesos.shape[2]-1,0,key=key+capa+"c")
        sub=keras.Model(modelo.inputs,layer.output)
        act=inferir(sub,x)[0,:,:,i]
        def escala(a):
            return (a-a.min())/max(float(a.max()-a.min()),1e-8)
        a,b=st.columns(2)
        a.image(escala(pesos[:,:,c,i]),width=140,caption="Kernel aprendido",clamp=True)
        b.image(escala(act),width=180,caption="Mapa de activación",clamp=True)
    else:
        layers=[l for l in modelo.layers if isinstance(l,keras.layers.Dense)]
        i=st.slider("Neurona de la primera capa",0,layers[0].units-1,0,key="densa_neurona")
        w=layers[0].get_weights()[0][:,i].reshape(28,28)
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(3,3))
        im=ax.imshow(w,cmap="coolwarm",vmin=-max(abs(w).max(),1e-8),vmax=max(abs(w).max(),1e-8))
        ax.set_title("Pesos de entrada")
        fig.colorbar(im,ax=ax)
        st.pyplot(fig); plt.close(fig)
        sub=keras.Model(modelo.inputs,layers[0].output)
        st.bar_chart(inferir(sub,x)[0])
