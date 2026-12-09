import base64, io, json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image
import matplotlib.pyplot as plt
from common import ROOT, arquitectura, cargar_modelo
from core.mnist.model_manager import load_trained_model, load_trained_cnn_model
from core.mnist.inference import predict_number_from_image, predict_number_from_image_cnn

canvas=components.declare_component("tam_canvas_compare",path=str(ROOT/"canvas"))

def entrada(key):
    modo=st.radio("Entrada",["Dibujar","Subir imagen"],horizontal=True,key=key+"modo")
    if modo=="Dibujar":
        data=canvas(key=key+"draw",default=None)
        return Image.open(io.BytesIO(base64.b64decode(data.split(",",1)[1],validate=True))).convert("RGB") if data else None
    f=st.file_uploader("Imagen de uno o dos dígitos",type=["png","jpg","jpeg"],key=key+"file")
    if f:
        if f.size>5*1024*1024: raise ValueError("Máximo 5 MB")
        im=Image.open(f); im.thumbnail((1000,1000)); return im.copy()
    return None

def mapas(a,titulo,key):
    st.write(titulo, "·", str(a.shape))
    total=a.shape[-1]
    start=st.selectbox("Grupo de canales",list(range(0,total,16)),format_func=lambda n:f"{n+1}–{min(n+16,total)}",key=key)
    fig,axes=plt.subplots(4,4,figsize=(6,5))
    lo=float(a.min()); hi=max(float(a.max()),lo+1e-8)
    for i,ax in enumerate(axes.flat):
        j=start+i
        if j<total:
            ax.imshow(a[:,:,j],cmap="viridis",vmin=lo,vmax=hi,interpolation="nearest")
            ax.set_title(str(j+1),fontsize=8)
        ax.axis("off")
    fig.tight_layout(); st.pyplot(fig); plt.close(fig)

def panel(im,cnn):
    import keras
    key="cnn" if cnn else "mlp"
    st.subheader("CNN · convolucional" if cnn else "MLP · densa")
    ever = False if cnn else st.selectbox("Modelo denso", ["Santiago · arquitectura original", "Ever · entrada normalizada"], key="mlp_model").startswith("Ever")
    m=cargar_modelo("colaboradores/ever_mlp.keras") if ever else (load_trained_cnn_model() if cnn else load_trained_model())
    metric="cnn_training_metrics.json" if cnn else "training_metrics.json"
    info=json.loads((ROOT/"assets/mnist/models"/metric).read_text())
    a,b=st.columns(2)
    a.metric("Exactitud MNIST reportada", "Consultar evaluación" if ever else f"{info['test_accuracy']:.2%}")
    b.metric("Parámetros",f"{m.count_params():,}")
    st.caption("Modelo de Ever Hernández, entrada 0–1; sin nueva evaluación." if ever else "Pesos y métricas de Santiago Galeano; no son una evaluación nueva.")
    arquitectura(m)
    if im is None:
        st.info("Dibuja o carga un número para observar las activaciones reales.")
        return
    try:
        r=predict_number_from_image_cnn(im,m) if cnn else predict_number_from_image(im,m,normalizar=ever)
    except ValueError as exc:
        st.warning(str(exc)); return
    st.metric("Número reconocido",r.formatted_string)
    if any(p.confidence < 0.85 or np.sort(p.probabilities)[-1]-np.sort(p.probabilities)[-2] < 0.20 for p in r.digit_predictions):
        st.warning("Predicción ambigua: revisa los candidatos y compara con la otra red. El umbral es orientativo, no calibrado.")
    for warning in r.warnings: st.warning(warning)
    st.image(r.segmentation.annotated_rgb,caption="Segmentación real",width=240)
    with st.expander("Preparación de la imagen"):
        a,b=st.columns(2)
        a.image(r.preprocessed.normalized_gray,caption="Contraste corregido")
        b.image(r.preprocessed.binary_mask,caption="Máscara de segmentación")
    for i,p in enumerate(r.digit_predictions):
        a,b=st.columns([1,2])
        a.image(p.segmented_digit.mnist_28x28,width=110,caption=f"Dígito {i+1}: {p.predicted_digit}")
        b.bar_chart(pd.DataFrame({"Softmax":p.probabilities},index=[str(j) for j in range(10)]))
    st.caption("Softmax no es una garantía de acierto.")
    idx=st.selectbox("Dígito para inspeccionar",range(r.num_digits),format_func=lambda j:f"Dígito {j+1}",key=key+"idx")
    img=r.digit_predictions[idx].segmented_digit.mnist_28x28.astype(np.float32)
    x=img.reshape(1,28,28,1)/255 if cnn else img.reshape(1,784)/(255 if ever else 1)
    st.write("**Propagación real de la entrada seleccionada**")
    if cnn:
        layers=[l for l in m.layers if isinstance(l,(keras.layers.Conv2D,keras.layers.MaxPooling2D))]
        sub=keras.Model(m.inputs,[l.output for l in layers])
        activaciones=sub(x,training=False)
        for l,a in zip(layers,activaciones):
            with st.expander(f"{l.name} · {tuple(a.shape[1:])}",expanded=True):
                mapas(np.asarray(a)[0],"Mapas de activación",key+l.name)
                if isinstance(l,keras.layers.Conv2D):
                    k=l.get_weights()[0]
                    f=st.slider("Filtro aprendido",0,k.shape[-1]-1,0,key=key+l.name+"filter")
                    c=st.slider("Canal de entrada",0,k.shape[2]-1,0,key=key+l.name+"channel") if k.shape[2]>1 else 0
                    z=k[:,:,c,f]; fig,ax=plt.subplots(figsize=(2.5,2))
                    lim=max(abs(z).max(),1e-8); ax.imshow(z,cmap="coolwarm",vmin=-lim,vmax=lim)
                    ax.set_title("Kernel fijo 3×3"); st.pyplot(fig); plt.close(fig)
        st.caption("Los kernels son parámetros fijos. Los mapas se recalculan con cada imagen, incluyendo las capas de pooling.")
    else:
        layers=[l for l in m.layers if isinstance(l,keras.layers.Dense)]
        sub=keras.Model(m.inputs,[l.output for l in layers])
        for l,a in zip(layers,sub(x,training=False)):
            st.write(l.name,"·",l.units,"neuronas")
            st.bar_chart(np.asarray(a)[0])
        st.caption("En MLP se visualiza la activación de cada neurona, no mapas espaciales.")

def mostrar():
    st.header("Reconocimiento de números · MLP frente a CNN")
    st.caption("Comparación de modelos preentrenados con el procesamiento de Santiago Galeano.")
    modo=st.radio("Comparación",["Misma entrada","Entradas independientes"],horizontal=True)
    if modo=="Misma entrada":
        im=entrada("shared"); a,b=st.columns(2)
        with a: panel(im,False)
        with b: panel(im,True)
    else:
        a,b=st.columns(2)
        with a: panel(entrada("ind_mlp"),False)
        with b: panel(entrada("ind_cnn"),True)
