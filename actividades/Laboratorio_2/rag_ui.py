import os
import sys
import hashlib
from pathlib import Path
import streamlit as st

def mostrar():
    st.header("Agentes de inteligencia artificial — RAG")
    st.caption("Conecta Ollama, carga un PDF y pregunta sobre su contenido.")
    # Las direcciones remotas deben estar autorizadas por el administrador.
    for key in ("OLLAMA_ALLOWED_URLS",):
        try:
            val=st.secrets.get(key)
            if val: os.environ[key]=str(val)
        except Exception:
            pass
    path=str(Path(__file__).with_name("rag"))
    if path not in sys.path: sys.path.insert(0,path)
    from modelo import Servidor
    from rag import RAG
    s=st.session_state
    def limpiar():
        old=s.pop("lab2_rag",None)
        if old:
            try: old.cerrar()
            except Exception: pass
        s.pop("lab2_pdf",None)
        s.pop("lab2_chat",None)
    origen=st.radio("Origen del servidor",["Colab","Ubuntu","Otro"],horizontal=True)
    url=st.text_input("Dirección del servidor Ollama",placeholder="Pega la dirección de conexión")
    remoto=url.strip().rstrip("/") not in ("http://localhost:11434","http://127.0.0.1:11434")
    usuario=st.text_input("Usuario del túnel",value="tam") if remoto else ""
    clave=st.text_input("Contraseña del túnel",type="password") if remoto else ""
    identidad=(origen,url,usuario,hashlib.sha256(clave.encode()).hexdigest())
    if s.get("lab2_conexion")!=identidad:
        s.pop("lab2_servidor",None); limpiar()
    if st.button("Conectar",disabled=not url.strip()):
        try:
            srv=Servidor(url,usuario,clave)
            with st.spinner("Comprobando Ollama y los modelos..."): srv.probar()
            limpiar(); s.lab2_servidor=srv; s.lab2_conexion=identidad
        except Exception as e:
            s.pop("lab2_servidor",None); limpiar(); st.error("No se pudo conectar o procesar. Comprueba los datos y el servidor.")
    srv=s.get("lab2_servidor")
    if not srv:
        st.info("Standby — esperando servidor Ollama")
        st.caption("En ejecución local: http://localhost:11434. En Streamlit Cloud: URL HTTPS autorizada y accesible.")
        return
    try: srv.comprobar()
    except Exception:
        s.pop("lab2_servidor",None); limpiar(); st.warning("Servidor desconectado. Vuelve a conectar."); return
    st.success("Conexión exitosa")
    if st.button("Desconectar"):
        s.pop("lab2_servidor",None); limpiar(); st.rerun()
    pdf=st.file_uploader("Cargar documento PDF",type=["pdf"])
    if not pdf: limpiar(); return
    data=pdf.getvalue()
    fingerprint=(hashlib.sha256(data).hexdigest(),pdf.name)
    if s.get("lab2_pdf")!=fingerprint:
        limpiar()
        try:
            barra=st.progress(0,text="Extrayendo texto del PDF...")
            def progreso(actual,total):
                barra.progress(actual/total,text=f"Indexando fragmentos: {actual} de {total}")
            s.lab2_rag=RAG(srv,data,pdf.name,progreso=progreso)
            s.lab2_pdf=fingerprint; s.lab2_chat=[]
            barra.empty()
            st.success("Documento indexado correctamente.")
        except Exception as e:
            limpiar()
            st.error("No se pudo indexar el PDF. Comprueba que Ollama y ngrok sigan activos.")
            if isinstance(e,ValueError): st.warning(str(e))
            else: st.caption(f"Tipo de error: {type(e).__name__}")
            if st.button("Reintentar indexación"): st.rerun()
            return
    st.caption(f"Fragmentos indexados: {len(s.lab2_rag.split_docs)} · Páginas con texto: {len(s.lab2_rag.docs)}")
    st.caption("El PDF define el tema. El agente puede complementar con conocimientos generales relacionados, identificados aparte. No consulta Internet. Las respuestas pueden contener errores.")
    for q,r in s.lab2_chat:
        with st.chat_message("user"): st.text(q)
        with st.chat_message("assistant"):
            st.text(r["respuesta"])
            for f in r["fuentes"]:
                with st.expander(f'{f["archivo"]} — página {f["pagina"]} (fragmento recuperado)'): st.text(f["texto"])
            if r.get("modo"): st.caption(r["modo"])
            if "tiempos" in r:
                t=r["tiempos"]; st.caption(f"Recuperación: {t['recuperacion']:.1f} s · Selección: {t['seleccion']:.1f} s")
    q=st.chat_input("Pregunta sobre el documento o sus conceptos relacionados")
    if q:
        try:
            with st.chat_message("user"): st.text(q)
            estado=st.empty()
            historial="\n".join("Pregunta: "+a+"\nRespuesta: "+b["respuesta"] for a,b in s.lab2_chat[-3:])
            r=s.lab2_rag.preguntar(q,progreso=lambda texto: estado.info(texto),historial=historial)
            estado.empty()
            s.lab2_chat.append((q,r)); st.rerun()
        except Exception:
            st.warning("Consulta interrumpida o tiempo de espera agotado. El PDF sigue indexado; puedes volver a preguntar.")
