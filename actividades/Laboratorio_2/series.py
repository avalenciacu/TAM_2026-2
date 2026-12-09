import json
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from common import ROOT,cargar_modelo,inferir,arquitectura

@st.cache_data
def senal(n,seed):
    t=np.arange(n)
    rng=np.random.RandomState(seed)
    return (20+0.000025*t+0.6*np.sin(2*np.pi*t/2400)+0.15*np.sin(2*np.pi*t/450)+0.025*rng.randn(n)).astype(np.float32)

def mostrar():
    st.header("Predicción de series temporales")
    cfg=json.loads((ROOT/"modelos/series/config_series.json").read_text())
    w,p=cfg["w"],cfg["p"]
    mu,sigma=cfg["media"],cfg["desviacion"]
    serie=senal(cfg["n"],cfg["SEED"])
    t0=cfg["limite_val"]
    st.caption("Señal sintética original · ventana fija de 1000 muestras · horizonte directo de 200 muestras.")
    st.latex(r"\hat{\mathbf y}_{t+1:t+200}=f_\theta(\mathbf x_{t-999:t})")
    st.subheader("Señal original y partición cronológica")
    fig,ax=plt.subplots(figsize=(12,3))
    for a,b,k,c in [(0,cfg["limite_train"],"Entrenamiento","#137c80"),(cfg["limite_train"],t0,"Validación","#d97706"),(t0,len(serie),"Prueba","#7656a5")]:
        ax.plot(np.arange(a,b),serie[a:b],label=k,color=c,lw=.8)
    ax.legend(); ax.grid(alpha=.2); ax.set(xlabel="Muestra",ylabel="Señal"); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    names=st.multiselect("Arquitecturas",["DNN","RNN","LSTM","GRU"],default=["DNN","RNN","LSTM","GRU"])
    pasos=st.slider("Pasos autorregresivos",1,cfg["n_pasos"],cfg["n_pasos"])
    start=st.slider("Inicio de ventana en prueba",t0,len(serie)-w-p*pasos,t0,step=50)
    if not names:
        st.info("Selecciona al menos una arquitectura.")
        return
    inicial=serie[start:start+w]
    real=serie[start+w:start+w+p*pasos]
    directo={"Entrada":np.r_[inicial,np.full(p,np.nan)],"Real":np.r_[np.full(w,np.nan),real[:p]]}
    auto={"Entrada":np.r_[inicial,np.full(len(real),np.nan)],"Real":np.r_[np.full(w,np.nan),real]}
    rows=[]
    for name in names:
        m=cargar_modelo("series/series_"+name.lower()+".keras")
        v=(inicial-mu)/sigma
        preds=[]
        for _ in range(pasos):
            x=v.reshape((1,w) if name=="DNN" else (1,w,1))
            y=inferir(m,x).ravel()
            preds.extend(y)
            v=np.concatenate([v[p:],y])
        pred=np.asarray(preds)*sigma+mu
        directo[name]=np.r_[np.full(w,np.nan),pred[:p]]
        auto[name]=np.r_[np.full(w,np.nan),pred]
        rows.append({"Modelo":name,"Parámetros":m.count_params(),"MSE directo":np.mean((real[:p]-pred[:p])**2),"MAE directo":np.mean(abs(real[:p]-pred[:p])),"MSE autorregresivo":np.mean((real-pred)**2),"MAE autorregresivo":np.mean(abs(real-pred))})
    st.subheader("Predicción directa")
    dibujar(directo,start,w,p)
    st.subheader("Predicción autorregresiva")
    dibujar(auto,start,w,len(real))
    df=pd.DataFrame(rows).set_index("Modelo")
    st.dataframe(df)
    a,b=st.columns(2)
    a.bar_chart(df[["MSE directo","MSE autorregresivo"]]); b.bar_chart(df[["MAE directo","MAE autorregresivo"]])
    st.caption("Errores recalculados sobre la ventana de prueba seleccionada. Los historiales por época no fueron exportados.")

def dibujar(datos,start,w,h):
    fig,ax=plt.subplots(figsize=(12,4))
    t=np.arange(start,start+w+h)
    for k,v in datos.items():
        ax.plot(t,v,label=k,lw=2 if k in ("Entrada","Real") else 1.4,ls="--" if k not in ("Entrada","Real") else "-")
    ax.axvspan(start+w,start+w+h-1,color="#137c80",alpha=.08)
    ax.axvline(start+w,color="gray",ls=":")
    ax.set(xlabel="Muestra",ylabel="Señal"); ax.legend(ncol=3); ax.grid(alpha=.2)
    fig.tight_layout(); st.pyplot(fig); plt.close(fig)
