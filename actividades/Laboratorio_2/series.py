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

@st.cache_data(max_entries=128, show_spinner=False)
def pronostico(name, start, w, p, total, mu, sigma, n, seed, version):
    m=cargar_modelo("series/series_"+name.lower()+".keras")
    v=(senal(n,seed)[start:start+w]-mu)/sigma
    preds=[]
    for _ in range(total):
        x=v.reshape((1,w) if name=="DNN" else (1,w,1))
        y=inferir(m,x).ravel()
        preds.extend(y)
        v=np.concatenate([v[p:],y])
    return np.asarray(preds)*sigma+mu, m.count_params()

@st.cache_data(show_spinner=False)
def grafica_original(n,seed,limite_train,t0):
    import io
    serie=senal(n,seed)
    fig,ax=plt.subplots(figsize=(12,3))
    for a,b,k,c in [(0,limite_train,"Entrenamiento","#137c80"),(limite_train,t0,"Validación","#d97706"),(t0,len(serie),"Prueba","#7656a5")]:
        ax.plot(np.arange(a,b),serie[a:b],label=k,color=c,lw=.8)
    ax.legend(); ax.grid(alpha=.2); ax.set(xlabel="Muestra",ylabel="Valor del sensor"); fig.tight_layout()
    buf=io.BytesIO()
    fig.savefig(buf,format="png",dpi=120,bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()

def mostrar():
    st.header("Predicción de series temporales")
    cfg=json.loads((ROOT/"modelos/series/config_series.json").read_text())
    w,p=cfg["w"],cfg["p"]
    mu,sigma=cfg["media"],cfg["desviacion"]
    serie=senal(cfg["n"],cfg["SEED"])
    t0=cfg["limite_val"]
    st.caption("Señal sintética original · ventana fija de 1000 muestras · horizonte directo de 200 muestras.")
    st.latex(r"\hat{\mathbf y}_{t+1:t+200}=f_\theta(\mathbf x_{t-999:t})")
    st.subheader("Sensor ambiental sintético")
    st.image(grafica_original(cfg["n"],cfg["SEED"],cfg["limite_train"],t0),use_container_width=True)
    with st.expander("¿Cómo se genera la señal?"):
        st.latex(r"y(t)=20+0.000025t+0.6\sin(2\pi t/2400)+0.15\sin(2\pi t/450)+0.025\varepsilon_t")
        st.caption("40.000 muestras: tendencia, dos ciclos y ruido normal. Partición cronológica 70/15/15.")
    names=st.multiselect("Arquitecturas",["DNN","RNN","LSTM","GRU"],default=["DNN","RNN","LSTM","GRU"])
    with st.form("series_ventana"):
        start=st.slider("Inicio de ventana en prueba",t0,len(serie)-w-p*cfg["n_pasos"],t0,step=50)
        st.form_submit_button("Aplicar ventana")
    pasos=st.slider("Pasos autorregresivos (bloques de 200 muestras)",1,cfg["n_pasos"],cfg["n_pasos"])
    a,b,c=st.columns(3)
    a.metric("Ventana de entrada",w)
    b.metric("Predicción directa",p)
    c.metric("Futuro autorregresivo",p*pasos)
    st.caption("Cada paso descarta las 200 muestras más antiguas e incorpora 200 predichas. La primera inferencia de cada modelo y ventana puede tardar; después se reutiliza el pronóstico completo.")
    with st.expander("Visualizar desplazamiento de la ventana"):
        tabla=[]
        for i in range(pasos):
            reales=max(0,w-i*p)
            tabla.append({"Paso":i+1,"Entrada real":reales,"Entrada predicha":w-reales,"Futuro acumulado":(i+1)*p})
        st.dataframe(pd.DataFrame(tabla),hide_index=True)
    if not names:
        st.info("Selecciona al menos una arquitectura.")
        return
    inicial=serie[start:start+w]
    real=serie[start+w:start+w+p*pasos]
    directo={"Entrada":np.r_[inicial,np.full(p,np.nan)],"Real":np.r_[np.full(w,np.nan),real[:p]]}
    auto={"Entrada":np.r_[inicial,np.full(len(real),np.nan)],"Real":np.r_[np.full(w,np.nan),real]}
    rows=[]
    for name in names:
        version=(ROOT/"modelos/series"/("series_"+name.lower()+".keras")).stat().st_mtime_ns
        with st.spinner("Preparando predicción de "+name+"..."):
            completo, parametros=pronostico(name,start,w,p,cfg["n_pasos"],mu,sigma,cfg["n"],cfg["SEED"],version)
        pred=completo[:p*pasos]
        directo[name]=np.r_[np.full(w,np.nan),pred[:p]]
        auto[name]=np.r_[np.full(w,np.nan),pred]
        rows.append({"Modelo":name,"Parámetros":parametros,"MSE directo":np.mean((real[:p]-pred[:p])**2),"MAE directo":np.mean(abs(real[:p]-pred[:p])),"MSE autorregresivo":np.mean((real-pred)**2),"MAE autorregresivo":np.mean(abs(real-pred))})
    st.subheader("Predicción directa")
    st.caption("Una llamada a la red: 1.000 muestras reales → 200 futuras.")
    dibujar(directo,start,w,p)
    st.subheader("Predicción autorregresiva")
    st.caption("Cada división vertical marca un nuevo bloque de 200 muestras.")
    dibujar(auto,start,w,len(real))
    df=pd.DataFrame(rows).set_index("Modelo")
    st.dataframe(df)
    a,b=st.columns(2)
    a.bar_chart(df[["MSE directo","MSE autorregresivo"]]); b.bar_chart(df[["MAE directo","MAE autorregresivo"]])
    st.caption("Errores recalculados sobre la ventana de prueba seleccionada. Los historiales por época no fueron exportados.")

def dibujar(datos,start,w,h):
    fig,ax=plt.subplots(figsize=(12,4))
    t=np.arange(start,start+w+h)
    colores={"Entrada":"#333333","Real":"#555555","DNN":"#2563eb","RNN":"#dc2626","LSTM":"#16a34a","GRU":"#a855f7"}
    for k,v in datos.items():
        ax.plot(t,v,label=k,color=colores.get(k),lw=2 if k in ("Entrada","Real") else 1.5,ls="--" if k=="Real" else "-")
    for offset in range(200,h,200):
        ax.axvline(start+w+offset,color="gray",ls=":",alpha=.35)
    ax.axvspan(start+w,start+w+h-1,color="#137c80",alpha=.08)
    ax.axvline(start+w,color="gray",ls=":")
    ax.set(xlabel="Muestra",ylabel="Señal"); ax.legend(ncol=3); ax.grid(alpha=.2)
    fig.tight_layout(); st.pyplot(fig); plt.close(fig)
