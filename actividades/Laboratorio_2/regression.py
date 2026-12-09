import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from common import cargar_modelo,inferir,arquitectura

def mostrar():
    st.header("Regresión | Aprender una función")
    st.write("Compara la función objetivo, el modelo entrenado y el efecto de modificar sus parámetros.")
    grafica(False)
    st.divider()
    grafica(True)

def grafica(cos):
    name="regresion_coseno" if cos else "regresion_lineal"
    m=cargar_modelo(name+".keras")
    st.subheader("02 | Aproximación no lineal" if cos else "01 | Regresión lineal")
    st.latex(r"y=\cos(4\pi x)" if cos else r"y=3x+1")
    dominio=(-2.,2.) if cos else (-10.,10.)
    x=np.linspace(*dominio,2000)
    y=np.cos(4*np.pi*x) if cos else 3*x+1
    original=inferir(m,x.reshape(-1,1)).ravel()
    st.markdown("**Laboratorio de parámetros**")
    dense=[(i,l) for i,l in enumerate(m.layers) if len(l.get_weights())==2]
    if cos:
        import keras
        st.caption("Modifica los pesos y sesgos de una capa real. ReLU permite construir aproximaciones no lineales; la salida lineal admite valores negativos.")
        idx=st.selectbox("Capa", [i for i,l in dense],format_func=lambda i: f"{m.layers[i].name} · {m.layers[i].units} neuronas · {m.layers[i].activation.__name__}",key=name+"layer")
        wk,bk=name+"scale",name+"offset"
        def reset():
            st.session_state[wk]=1.0
            st.session_state[bk]=0.0
        st.button("Restaurar parámetros entrenados",key=name+"reset",on_click=reset)
        a,b=st.columns(2)
        scale=a.slider("Multiplicador de pesos",0.,2.,1.,.05,key=wk)
        offset=b.slider("Desplazamiento de sesgos",-1.,1.,0.,.05,key=bk)
        # Clone per rerun: never mutate the shared cached model.
        experimental=keras.models.clone_model(m)
        experimental.set_weights(m.get_weights())
        w,bias=m.layers[idx].get_weights()
        experimental.layers[idx].set_weights([w*scale,bias+offset])
        p=inferir(experimental,x.reshape(-1,1)).ravel()
        predict=lambda v: float(inferir(experimental,[[v]])[0,0])
        st.latex(r"W'=\alpha W,\qquad b'=b+\Delta b")
    else:
        w,bias=m.layers[-1].get_weights()
        w0,b0=float(w.item()),float(bias.item())
        wk,bk=name+"weight",name+"bias"
        def reset():
            st.session_state[wk]=w0
            st.session_state[bk]=b0
        st.caption(f"Parámetros aprendidos: peso {w0:.6f}, sesgo {b0:.6f}")
        st.button("Restaurar parámetros entrenados",key=name+"reset",on_click=reset)
        a,b=st.columns(2)
        weight=a.slider("Peso w",min(-5.,w0),max(6.,w0),w0,.01,key=wk)
        intercept=b.slider("Sesgo b",min(-5.,b0),max(5.,b0),b0,.01,key=bk)
        p=weight*x+intercept
        predict=lambda v: weight*v+intercept
        st.latex(r"\hat y=wx+b")
    v=st.slider("Explorar x",*dominio,0.,step=.05,key=name+"x")
    pv=predict(v); rv=float(np.cos(4*np.pi*v) if cos else 3*v+1)
    fig,ax=plt.subplots(figsize=(12,4.5))
    ax.plot(x,y,label="Función objetivo",lw=2.5,color="#137c80")
    ax.plot(x,original,":",label="Modelo entrenado original",lw=1.8,color="#64748b")
    ax.plot(x,p,"--",label="Predicción experimental",lw=2,color="#d97706")
    ax.scatter([v],[pv],color="#d97706",zorder=5)
    ax.vlines(v,min(rv,pv),max(rv,pv),color="#dc2626",lw=2)
    ax.set(xlabel="x",ylabel="y"); ax.grid(alpha=.2); ax.legend(); fig.tight_layout()
    st.pyplot(fig); plt.close(fig)
    mse=float(np.mean((y-p)**2)); mae=float(np.mean(abs(y-p)))
    r2=1-float(np.sum((y-p)**2)/np.sum((y-y.mean())**2))
    r2orig=1-float(np.sum((y-original)**2)/np.sum((y-y.mean())**2))
    a,b,c=st.columns(3)
    a.metric("Valor real",f"{rv:.4f}"); b.metric("Predicción",f"{pv:.4f}"); c.metric("Error absoluto",f"{abs(rv-pv):.4f}")
    a,b,c=st.columns(3)
    a.metric("Ajuste R² (%)",f"{100*r2:.2f}%",f"{100*(r2-r2orig):+.2f} pp vs. original")
    b.metric("MSE",f"{mse:.6f}"); c.metric("MAE",f"{mae:.6f}")
    st.caption("R² × 100 mide ajuste, no porcentaje de aciertos. Puede ser negativo. Las métricas se calculan sobre la malla de visualización, no sobre el test original.")
    with st.expander("Error residual y comparación"):
        st.latex(r"\mathrm{MSE}=\frac1N\sum_i(y_i-\hat y_i)^2")
        st.line_chart(pd.DataFrame({"Residual experimental":y-p,"Residual original":y-original},index=x))
        st.dataframe(pd.DataFrame({"Modelo":["Original","Experimental"],"MSE":[float(np.mean((y-original)**2)),mse],"MAE":[float(np.mean(abs(y-original))),mae],"R² (%)":[100*r2orig,100*r2]}),hide_index=True)
    arquitectura(m)
    st.caption("Los cambios son temporales; no se guardan pesos ni se reentrena el modelo.")
