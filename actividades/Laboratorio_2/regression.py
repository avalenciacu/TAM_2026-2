import numpy as np
import pandas as pd
import streamlit as st
from common import cargar_modelo,inferir,arquitectura

def mostrar():
    st.header("Regresión lineal y no lineal")
    a,b=st.tabs(["Lineal", "Coseno"])
    with a:
        grafica(False)
    with b:
        grafica(True)

def grafica(cos):
    name="regresion_coseno" if cos else "regresion_lineal"
    m=cargar_modelo(name+".keras")
    st.latex(r"y=\cos(4\pi x)" if cos else "y=3x+1")
    st.caption("Modelo mejorado: 3 capas de 64 neuronas ReLU." if cos else "Una neurona lineal.")
    dominio=(-2.,2.) if cos else (-10.,10.)
    a,b=st.slider("Intervalo de visualización", *dominio, dominio, step=0.1, key=name)
    if a==b:
        st.warning("Selecciona un intervalo no nulo.")
        return
    x=np.linspace(a,b,2000)
    y=np.cos(4*np.pi*x) if cos else 3*x+1
    p=inferir(m,x.reshape(-1,1)).ravel()
    st.line_chart(pd.DataFrame({"Función real":y,"Predicción":p},index=x))
    c,d=st.columns(2)
    c.metric("MSE en intervalo",f"{np.mean((y-p)**2):.6f}")
    d.metric("MAE en intervalo",f"{np.mean(abs(y-p)):.6f}")
    v=st.number_input("Consultar un valor de x",min_value=dominio[0],max_value=dominio[1],value=0.,key=name+"x")
    st.write("Predicción:",float(inferir(m,[[v]])[0,0]))
    if not cos:
        w,bias=m.layers[-1].get_weights()
        st.write(f"Peso: {w.item():.6f} · Sesgo: {bias.item():.6f}")
    arquitectura(m)
    st.caption("Métricas recalculadas en la malla mostrada; no son curvas históricas del entrenamiento.")
