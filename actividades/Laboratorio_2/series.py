import json
import numpy as np
import pandas as pd
import streamlit as st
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
    with st.expander("Serie original y división cronológica"):
        t=np.arange(len(serie))
        st.line_chart(pd.DataFrame({k:np.where(mask,serie,np.nan) for k,mask in [("Entrenamiento",t<cfg["limite_train"]),("Validación",(t>=cfg["limite_train"])&(t<t0)),("Prueba",t>=t0)]},index=t))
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
    st.line_chart(pd.DataFrame(directo,index=np.arange(start,start+w+p)))
    st.subheader("Predicción autorregresiva")
    st.line_chart(pd.DataFrame(auto,index=np.arange(start,start+w+len(real))))
    df=pd.DataFrame(rows).set_index("Modelo")
    st.dataframe(df)
    st.bar_chart(df[["MSE directo","MSE autorregresivo"]])
    st.caption("Errores recalculados sobre la ventana de prueba seleccionada. Los historiales por época no fueron exportados.")
