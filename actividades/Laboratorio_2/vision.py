import base64
import io
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageOps, ImageFilter
import matplotlib.pyplot as plt
from common import cargar_modelo, inferir, arquitectura

canvas = components.declare_component("tam_canvas", path=str(Path(__file__).with_name("canvas")))

def preparar(im, invertir=False):
    im = im.convert("L")
    if invertir:
        im = ImageOps.invert(im)
    arr = np.asarray(im, dtype=np.float32)
    border = np.concatenate([arr[0],arr[-1],arr[:,0],arr[:,-1]])
    if np.median(border)>127: arr=255-arr
    arr=np.maximum(arr-np.median(np.concatenate([arr[0],arr[-1],arr[:,0],arr[:,-1]])),0)
    if arr.max()<20: return None
    arr=arr/arr.max()*255
    arr[arr<20]=0
    im=Image.fromarray(arr.astype("uint8"))
    bbox=Image.fromarray((arr>45).astype("uint8")*255).getbbox()
    if bbox is None: return None
    im=im.crop(bbox)
    scale=20/max(im.size)
    im=im.resize(tuple(max(1,round(n*scale)) for n in im.size),Image.Resampling.LANCZOS)
    a=np.asarray(im)
    # Ajuste moderado de trazos demasiado finos.
    if np.count_nonzero(a>80)/a.size<0.22: im=im.filter(ImageFilter.MaxFilter(3))
    out=Image.new("L",(28,28))
    out.paste(im,((28-im.width)//2,(28-im.height)//2))
    a=np.asarray(out,dtype=np.float32)
    yy,xx=np.indices(a.shape)
    dx=int(round(13.5-(xx*a).sum()/a.sum()))
    dy=int(round(13.5-(yy*a).sum()/a.sum()))
    ys,xs=np.where(a>0)
    dx=int(np.clip(dx,-xs.min(),27-xs.max()))
    dy=int(np.clip(dy,-ys.min(),27-ys.max()))
    return np.roll(a,(dy,dx),axis=(0,1))

def mostrar(cnn=False):
    key = "cnn" if cnn else "denso"
    st.header("Reconocimiento de dígitos — " + ("CNN" if cnn else "MLP"))
    modelo = cargar_modelo("modelo_"+key+".keras")
    arquitectura(modelo)
    st.latex(r"a=\max(0,Wx+b)" if not cnn else r"z_{ij,k}=b_k+\sum_{u,v,c}K_{uvck}X_{i+u,j+v,c}")
    capas=[l for l in modelo.layers if type(l).__name__==("Conv2D" if cnn else "Dense")]
    pesos=capas[0].get_weights()[0]
    st.subheader("Galería de kernels aprendidos" if cnn else "Galería de pesos de entrada")
    fig,axes=plt.subplots(4,8,figsize=(12,5))
    vmax=max(float(np.abs(pesos).max()),1e-8)
    for i,ax in enumerate(axes.flat):
        a=pesos[:,:,0,i] if cnn else pesos[:,i].reshape(28,28)
        ax.imshow(a,cmap="coolwarm",vmin=-vmax,vmax=vmax,interpolation="nearest")
        ax.set_title(str(i+1),fontsize=8); ax.axis("off")
    fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    st.caption("Rojo: pesos positivos; azul: negativos. En MLP son pesos de neuronas, no filtros convolucionales.")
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
        st.write("Tres candidatos:", ", ".join(f"{i}: {prob[i]:.1%}" for i in np.argsort(prob)[-3:][::-1]))
        st.caption("Softmax alta no garantiza acierto.")
    with b:
        st.bar_chart(pd.DataFrame({"Probabilidad":prob}, index=[str(i) for i in range(10)]))
    import keras
    if cnn:
        layers=[l for l in modelo.layers if isinstance(l,keras.layers.Conv2D)]
        capa=st.selectbox("Capa convolucional", [l.name for l in layers], index=len(layers)-1)
        layer=modelo.get_layer(capa)
        pesos=layer.get_weights()[0]
        i=st.slider("Filtro",0,pesos.shape[-1]-1,0,key=key+capa)
        c=st.slider("Canal del kernel",0,pesos.shape[2]-1,0,key=key+capa+"c") if pesos.shape[2]>1 else 0
        sub=keras.Model(modelo.inputs,layer.output)
        maps=inferir(sub,x)[0]
        act=maps[:,:,i]
        fig,axes=plt.subplots(4,4,figsize=(8,7))
        for j,ax in enumerate(axes.flat):
            ax.imshow(maps[:,:,j],cmap="viridis",interpolation="nearest"); ax.set_title(str(j+1)); ax.axis("off")
        fig.tight_layout(); st.pyplot(fig); plt.close(fig)
        def escala(a):
            return (a-a.min())/max(float(a.max()-a.min()),1e-8)
        a,b=st.columns(2)
        a.image(escala(pesos[:,:,c,i]),width=140,caption="Kernel aprendido",clamp=True)
        b.image(escala(act),width=180,caption="Mapa de activación",clamp=True)
    else:
        layers=[l for l in modelo.layers if isinstance(l,keras.layers.Dense)]
        i=st.slider("Neurona de la primera capa",0,layers[0].units-1,0,key="densa_neurona")
        w=layers[0].get_weights()[0][:,i].reshape(28,28)
        fig,ax=plt.subplots(figsize=(3,3))
        im=ax.imshow(w,cmap="coolwarm",vmin=-max(abs(w).max(),1e-8),vmax=max(abs(w).max(),1e-8))
        ax.set_title("Pesos de entrada")
        fig.colorbar(im,ax=ax)
        st.pyplot(fig); plt.close(fig)
        sub=keras.Model(modelo.inputs,layers[0].output)
        st.bar_chart(inferir(sub,x)[0])
