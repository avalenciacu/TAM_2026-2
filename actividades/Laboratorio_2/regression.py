import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from common import cargar_modelo,inferir,arquitectura

def mostrar():
    st.header("Regresión | Aprender una función")
    st.write("La red recibe un número x y aprende a predecir y. Compara la función objetivo con la salida de los modelos entrenados.")
    grafica(False)
    st.divider()
    grafica(True)
    st.divider()
    st.subheader("¿Por qué importa la función de activación?")
    x=np.linspace(-5,5,501)
    st.latex(r"\mathrm{ReLU}(z)=\max(0,z),\quad \tanh(z)=\frac{e^z-e^{-z}}{e^z+e^{-z}}")
    fig,ax=plt.subplots(figsize=(10,3))
    ax.plot(x,x,label="Lineal"); ax.plot(x,np.maximum(x,0),label="ReLU")
    ax.plot(x,np.tanh(x),label="tanh"); ax.plot(x,1/(1+np.exp(-x)),label="Sigmoide")
    ax.plot(x,1.0507*np.where(x>0,x,1.67326*np.expm1(x)),label="SELU")
    ax.set_ylim(-3,5); ax.grid(alpha=.2); ax.legend(ncol=5); st.pyplot(fig); plt.close(fig)
    st.caption("Funciones teóricas, no resultados de cinco entrenamientos. Una composición de capas lineales sigue siendo lineal.")
    with st.expander("Experimento opcional: comparar activaciones"):
        import keras
        act=st.selectbox("Activación",["relu","selu","tanh","sigmoid","linear"])
        units=st.select_slider("Neuronas por capa",[10,32,64],value=32)
        epochs=st.select_slider("Épocas",[20,50,100],value=50)
        if st.button("Entrenar modelo experimental"):
            rng=np.random.default_rng(42); x=np.arange(-2,2,.001,dtype=np.float32)
            y=np.cos(4*np.pi*x); idx=rng.permutation(len(x)); tr,te=idx[:3200],idx[3200:]
            keras.utils.set_random_seed(42)
            model=keras.Sequential([keras.Input((1,)),*[keras.layers.Dense(units,activation=act) for _ in range(3)],keras.layers.Dense(1)])
            model.compile(optimizer="adam",loss="mse")
            with st.spinner("Entrenando experimento..."):
                h=model.fit(x[tr,None],y[tr],epochs=epochs,batch_size=32,verbose=0)
            pred=inferir(model,x[:,None]).ravel()
            st.session_state["reg_exp"]=(act,units,epochs,pred,x,y,h.history["loss"],float(np.mean((pred[te]-y[te])**2)))
        if "reg_exp" in st.session_state:
            a,u,e,p,x,y,h,mse=st.session_state["reg_exp"]
            st.write(f"Último experimento: {a}, {u} neuronas, {e} épocas. MSE test: {mse:.5f}")
            st.line_chart(pd.DataFrame({"Objetivo":y,"Experimento":p},index=x))
            st.line_chart(pd.DataFrame({"Pérdida de entrenamiento":h}))

def grafica(cos):
    name="regresion_coseno" if cos else "regresion_lineal"
    m=cargar_modelo(name+".keras")
    st.subheader("02 | Aproximación no lineal" if cos else "01 | Regresión lineal")
    st.latex(r"y=\cos(4\pi x)" if cos else r"y=3x+1")
    st.caption("Tres capas ocultas de 64 neuronas ReLU." if cos else "Una neurona aprende pendiente y sesgo.")
    dominio=(-2.,2.) if cos else (-10.,10.)
    x=np.linspace(*dominio,2000)
    y=np.cos(4*np.pi*x) if cos else 3*x+1
    p=inferir(m,x.reshape(-1,1)).ravel()
    v=st.slider("Explorar x",*dominio,0.,step=.05,key=name+"x")
    pv=float(inferir(m,[[v]])[0,0]); rv=float(np.cos(4*np.pi*v) if cos else 3*v+1)
    fig,ax=plt.subplots(figsize=(12,3.8))
    ax.plot(x,y,label="Función objetivo",lw=2.5,color="#137c80")
    ax.plot(x,p,"--",label="Predicción",lw=2,color="#d97706")
    ax.scatter([v],[pv],color="#d97706",zorder=5); ax.axvline(v,color="gray",alpha=.3)
    ax.set(xlabel="x",ylabel="y"); ax.grid(alpha=.2); ax.legend(); fig.tight_layout()
    st.pyplot(fig); plt.close(fig)
    a,b,c,d=st.columns(4)
    a.metric("Valor real",f"{rv:.4f}"); b.metric("Predicción",f"{pv:.4f}")
    c.metric("MSE",f"{np.mean((y-p)**2):.6f}"); d.metric("MAE",f"{np.mean(abs(y-p)):.6f}")
    with st.expander("Error residual y detalles"):
        st.latex(r"\mathrm{MSE}=\frac1N\sum_i(y_i-\hat y_i)^2")
        st.line_chart(pd.DataFrame({"Residual":y-p},index=x))
        if not cos:
            w,bias=m.layers[-1].get_weights()
            st.write(f"Peso: {w.item():.6f} · Sesgo: {bias.item():.6f}")
    arquitectura(m)
    st.caption("Métricas sobre la malla de visualización, no sobre el test original.")
