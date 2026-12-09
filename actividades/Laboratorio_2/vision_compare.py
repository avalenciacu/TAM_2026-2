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

def panel(im,cnn,invert=None):
    import keras
    key="cnn" if cnn else "mlp"
    st.subheader("CNN · convolucional" if cnn else "MLP · densa")
    ever = False if cnn else st.selectbox("Modelo denso", ["Ever · entrada normalizada", "Santiago · arquitectura original"], key="mlp_model").startswith("Ever")
    m=cargar_modelo("colaboradores/ever_mlp.keras") if ever else (load_trained_cnn_model() if cnn else load_trained_model())
    metric="cnn_training_metrics.json" if cnn else "training_metrics.json"
    info=json.loads((ROOT/"assets/mnist/models"/metric).read_text())
    st.markdown("**Exactitud MNIST:** "+("Sin evaluación disponible" if ever else f"{info['test_accuracy']:.2%}"))
    st.markdown(f"**Parámetros:** {m.count_params():,}")
    st.caption("Modelo de Ever Hernández, entrada 0–1; sin nueva evaluación." if ever else "Pesos y métricas de Santiago Galeano; no son una evaluación nueva.")
    arquitectura(m)
    if im is None:
        st.info("Dibuja o carga un número para observar las activaciones reales.")
        return
    try:
        r=predict_number_from_image_cnn(im,m,invert=invert) if cnn else predict_number_from_image(im,m,normalizar=ever,invert=invert)
    except ValueError as exc:
        st.warning(str(exc)); return
    st.metric("Número reconocido",r.formatted_string)
    if any(p.confidence < 0.85 or np.sort(p.probabilities)[-1]-np.sort(p.probabilities)[-2] < 0.20 for p in r.digit_predictions):
        st.warning("Predicción ambigua: revisa los candidatos y compara con la otra red. El umbral es orientativo, no calibrado.")
    for warning in r.warnings: st.warning(warning)
    for i,p in enumerate(r.digit_predictions):
        a,b=st.columns([1,2])
        a.image(p.segmented_digit.mnist_28x28,width=110,caption=f"Dígito {i+1}: {p.predicted_digit}")
        b.bar_chart(pd.DataFrame({"Softmax":p.probabilities},index=[str(j) for j in range(10)]))
    st.caption("Softmax no es una garantía de acierto.")
    with st.expander("Cómo se preparó la entrada",expanded=True):
        cols=st.columns(3)
        for col,im0,label in zip(cols,[r.preprocessed.original_rgb,r.preprocessed.grayscale,r.preprocessed.normalized_gray],["Original","Escala de grises","Contraste corregido"]):
            col.image(im0,caption=label)
        st.caption("Inversión aplicada: "+("sí" if r.preprocessed.inverted_polarity else "no"))
        a,b=st.columns(2)
        a.image(r.preprocessed.binary_mask,caption="Máscara")
        b.image(r.segmentation.annotated_rgb,caption="Segmentación")
        for p in r.digit_predictions:
            st.image(p.segmented_digit.mnist_28x28,width=140,caption="Dígito centrado 28 × 28")
        st.write("Entrada: tensor 28 × 28 × 1" if cnn else "Entrada: vector de 784 píxeles")
        st.caption("Rango 0–1" if cnn or ever else "Rango 0–255")
    if not cnn: return r
    idx=0 if r.num_digits==1 else st.selectbox("Dígito para inspeccionar",range(r.num_digits),format_func=lambda j:f"Dígito {j+1}",key=key+"idx")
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
                    ax.set_title(f"Kernel fijo {z.shape[0]} × {z.shape[1]}"); st.pyplot(fig); plt.close(fig)
        st.caption("Los kernels son parámetros fijos. Los mapas se recalculan con cada imagen, incluyendo las capas de pooling.")
    return r

def polaridad(key):
    modo=st.radio("Fondo de la imagen",["Automático","Blanco (invertir)","Negro (no invertir)"],horizontal=True,key=key)
    return {"Automático":None,"Blanco (invertir)":True,"Negro (no invertir)":False}[modo]

def grafica_probabilidades(p, nombre, color):
    fig,ax=plt.subplots(figsize=(5.5,3.2))
    valores=np.asarray(p.probabilities)
    ax.bar(range(10),valores,color=color)
    ax.set(xticks=range(10),ylim=(0,1),xlabel="Dígito",ylabel="Probabilidad",title=nombre)
    ax.grid(axis="y",alpha=.2)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    orden=np.argsort(valores)[::-1]
    st.write(f"Más probable: **{orden[0]}** ({valores[orden[0]]:.1%})")
    st.caption(f"Segundo candidato: {orden[1]} ({valores[orden[1]]:.1%}) · Menos probable: {orden[-1]} ({valores[orden[-1]]:.1%})")

def mostrar():
    st.header("Reconocimiento de números · MLP frente a CNN")
    modo=st.radio("Comparación",["Misma entrada","Entradas independientes"],horizontal=True)
    if modo=="Misma entrada":
        im=entrada("shared")
        inv=polaridad("shared_polarity")
        a,b=st.columns(2)
        with a: r1=panel(im,False,inv)
        with b: r2=panel(im,True,inv)
    else:
        a,b=st.columns(2)
        with a:
            im=entrada("ind_mlp")
            r1=panel(im,False,polaridad("mlp_polarity"))
        with b:
            im=entrada("ind_cnn")
            r2=panel(im,True,polaridad("cnn_polarity"))
    st.divider()
    st.subheader("Comparación entre redes")
    if r1 is not None and r2 is not None:
        if modo=="Misma entrada":
            if r1.formatted_string==r2.formatted_string:
                st.success("Ambas redes coinciden: "+r1.formatted_string+". Esto no garantiza acierto.")
            else:
                st.warning("Las redes discrepan: revisa el dibujo y las probabilidades.")
            for i,(d,c) in enumerate(zip(r1.digit_predictions,r2.digit_predictions)):
                st.caption(f"Dígito {i+1}")
                a,b=st.columns(2)
                with a: grafica_probabilidades(d,"MLP","#2563eb")
                with b: grafica_probabilidades(c,"CNN","#0d9488")
                if abs(d.confidence-c.confidence)<0.0001:
                    st.write("Ambas redes presentan prácticamente la misma confianza máxima.")
                else:
                    st.write("Mayor confianza máxima: **"+("MLP" if d.confidence>c.confidence else "CNN")+"**.")
                st.caption("La confianza Softmax no determina cuál modelo acertó ni sustituye una evaluación con etiquetas reales.")
        else:
            st.info("Entradas independientes: selecciona Misma entrada para comparar probabilidades.")
    st.subheader("Fundamento teórico")
    st.write("La MLP recibe un vector de 784 intensidades. La CNN conserva la estructura espacial y aplica filtros aprendidos; ReLU introduce no linealidad y pooling reduce la resolución. Softmax distribuye las puntuaciones entre las diez clases.")
