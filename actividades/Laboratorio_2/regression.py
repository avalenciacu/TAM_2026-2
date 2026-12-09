import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

def mostrar():
    st.header("Regresión | Aprender una función")
    st.write("Entrena una red y explora sus predicciones reales en cada época.")
    laboratorio(False)
    st.divider()
    laboratorio(True)

def laboratorio(cos):
    import keras
    key="cos" if cos else "lin"
    st.subheader("02 | Aproximación no lineal" if cos else "01 | Regresión lineal")
    st.latex(r"y=\cos(4\pi x)" if cos else r"y=3x+1")
    st.caption("Tres capas ocultas ReLU y salida lineal." if cos else "Una neurona lineal aprende peso y sesgo.")
    cols=st.columns(2 if cos else 1)
    lr=cols[0].selectbox("Tasa de aprendizaje",[0.0001,0.001,0.01,0.1],index=1,key=key+"lr",format_func=lambda v:f"{v:g}")
    units=cols[1].selectbox("Neuronas por capa oculta",[4,16,32,64],index=3,key=key+"units") if cos else 1
    total=200 if cos else 100
    st.caption(f"Adam · MSE · lote de 32 · hasta {total} épocas. La tasa de aprendizaje regula la magnitud de las actualizaciones.")
    config=(lr,units)
    statekey=key+"history"
    if st.button("Entrenar modelo",key=key+"train"):
        rng=np.random.default_rng(42)
        x=np.arange(-2,2,.001,dtype=np.float32) if cos else np.arange(-10,10,.01,dtype=np.float32)
        y=np.cos(4*np.pi*x) if cos else 3*x+1
        order=rng.permutation(len(x))
        split=int(.8*len(x)); tr,te=order[:split],order[split:]
        grid=np.linspace(float(x.min()),float(x.max()),800,dtype=np.float32)
        target=np.cos(4*np.pi*grid) if cos else 3*grid+1
        model=keras.Sequential([keras.Input((1,)),*([keras.layers.Dense(units,activation="relu",kernel_initializer=keras.initializers.GlorotUniform(seed=42+i)) for i in range(3)] if cos else []),keras.layers.Dense(1,kernel_initializer=keras.initializers.GlorotUniform(seed=45))])
        model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr),loss="mse")
        predictions=[]; trainloss=[]; testloss=[]; params=[]
        progress=st.progress(0,text="Preparando entrenamiento...")
        def record():
            p=np.asarray(model(grid[:,None],training=False)).ravel()
            pt=np.asarray(model(x[tr,None],training=False)).ravel()
            pe=np.asarray(model(x[te,None],training=False)).ravel()
            predictions.append(p.copy())
            trainloss.append(float(np.mean((pt-y[tr])**2)))
            testloss.append(float(np.mean((pe-y[te])**2)))
            if not cos:
                w,b=model.layers[-1].get_weights()
                params.append((float(w.item()),float(b.item())))
        class Recorder(keras.callbacks.Callback):
            def on_epoch_end(self,epoch,logs=None):
                record()
                progress.progress((epoch+1)/total,text=f"Época {epoch+1}/{total}")
                if not np.isfinite(trainloss[-1]) or not np.isfinite(testloss[-1]):
                    self.model.stop_training=True
        record()
        model.fit(x[tr,None],y[tr],epochs=total,batch_size=32,verbose=0,shuffle=False,callbacks=[Recorder()])
        progress.empty()
        st.session_state[statekey]=dict(config=config,grid=grid,target=target,predictions=predictions,trainloss=trainloss,testloss=testloss,params=params,architecture=[(l.name,l.units,l.activation.__name__,l.count_params()) for l in model.layers])
        st.session_state[key+"epoch"]=len(predictions)-1
    if statekey not in st.session_state:
        st.info("Selecciona los hiperparámetros y pulsa Entrenar modelo para generar el historial real.")
        return
    data=st.session_state[statekey]
    if data["config"]!=config:
        st.info("Los controles han cambiado. Pulsa Entrenar modelo para aplicar la nueva configuración. Se muestra el último entrenamiento.")
    st.caption(f"Historial mostrado: tasa {data['config'][0]:g}"+(f" · {data['config'][1]} neuronas por capa" if cos else ""))
    end=len(data["predictions"])-1
    ep=st.slider("Época de entrenamiento",0,end,end,key=key+"epoch")
    x,y,p=data["grid"],data["target"],data["predictions"][ep]
    fig,ax=plt.subplots(figsize=(12,4.5))
    ax.plot(x,y,label="Función objetivo",lw=2.5,color="#137c80")
    ax.plot(x,p,"--",label=f"Predicción · época {ep}",lw=2,color="#d97706")
    ax.set(xlabel="x",ylabel="y"); ax.grid(alpha=.2); ax.legend(); fig.tight_layout()
    st.pyplot(fig); plt.close(fig)
    mse=float(np.mean((y-p)**2)); mae=float(np.mean(abs(y-p)))
    r2=1-float(np.sum((y-p)**2)/np.sum((y-y.mean())**2))
    a,b,c=st.columns(3)
    a.metric("Ajuste R² (%)",f"{100*r2:.2f}%"); b.metric("MSE",f"{mse:.6f}"); c.metric("MAE",f"{mae:.6f}")
    st.caption("R² × 100 mide ajuste sobre la malla, no porcentaje de aciertos; puede ser negativo.")
    if not cos:
        w,bias=data["params"][ep]
        a,b=st.columns(2); a.metric("Peso aprendido",f"{w:.5f}"); b.metric("Sesgo aprendido",f"{bias:.5f}")
    st.subheader("Evolución de la pérdida")
    fig,ax=plt.subplots(figsize=(12,3))
    ax.plot(data["trainloss"],label="Entrenamiento"); ax.plot(data["testloss"],label="Evaluación")
    ax.axvline(ep,color="#d97706",linestyle="--",label="Época seleccionada")
    ax.set(xlabel="Época",ylabel="MSE"); ax.grid(alpha=.2); ax.legend(); fig.tight_layout()
    st.pyplot(fig); plt.close(fig)
    with st.expander("Arquitectura y parámetros"):
        st.dataframe(pd.DataFrame(data["architecture"],columns=["Capa","Neuronas","Activación","Parámetros"]),hide_index=True)
        st.caption("Partición fija 80/20, sin usar el conjunto de evaluación para actualizar pesos. Época 0: antes de entrenar.")
    st.caption("Experimento independiente: no modifica los archivos de modelos guardados.")
