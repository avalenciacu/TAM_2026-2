import streamlit as st
from modelo import Servidor
from rag import RAG
import hashlib
def mostrar():
    st.title("05. Agentes de inteligencia artificial")
    s=st.session_state
    def limpiar():
        viejo=s.pop("tam_rag",None)
        if viejo:
            try: viejo.cerrar()
            except Exception: pass
        s.pop("tam_pdf",None); s.pop("tam_chat",None)
    origen=st.radio("Origen",["Ubuntu","Colab","Otro"],horizontal=True,key="tam_origen")
    url=st.text_input("Dirección del servidor Ollama",value="http://localhost:11434" if origen=="Ubuntu" else "",key="tam_url")
    if s.get("tam_conexion")!=(origen,url):
        s.pop("tam_servidor",None); limpiar()
    if st.button("Conectar",key="tam_conectar"):
        try:
            srv=Servidor(url)
            with st.spinner("Comprobando modelos..."): srv.probar()
            limpiar(); s.tam_servidor=srv; s.tam_conexion=(origen,url)
        except Exception as e: st.error("No se pudo conectar: "+str(e)); s.pop("tam_servidor",None); limpiar()
    srv=s.get("tam_servidor")
    if not srv: st.info("Standby — esperando servidor Ollama"); return
    try: srv.comprobar()
    except Exception: s.pop("tam_servidor",None); limpiar(); st.warning("Servidor desconectado. Vuelve a conectar."); return
    st.success("Conexión exitosa")
    if st.button("Desconectar",key="tam_desconectar"):
        s.pop("tam_servidor",None); limpiar(); st.rerun()
    pdf=st.file_uploader("Cargar documento PDF",type=["pdf"],key="tam_upload")
    if not pdf: limpiar(); return
    contenido=pdf.getvalue(); huella=(hashlib.sha256(contenido).hexdigest(),pdf.name)
    if s.get("tam_pdf")!=huella:
        limpiar()
        try:
            with st.spinner("Procesando PDF..."): s.tam_rag=RAG(srv,contenido,pdf.name)
            s.tam_pdf=huella; s.tam_chat=[]
        except Exception as e: st.error("No se pudo procesar el PDF: "+str(e)); return
    st.caption("Asistente restringido al contenido del documento.")
    def mostrar_respuesta(r):
        st.text(r["respuesta"])
        for f in r["fuentes"]: st.caption(f'{f["archivo"]} — página {f["pagina"]}')
    for q,r in s.tam_chat:
        with st.chat_message("user"): st.text(q)
        with st.chat_message("assistant"): mostrar_respuesta(r)
    q=st.chat_input("Pregunta sobre el PDF",key="tam_pregunta")
    if q:
        try:
            with st.spinner("Buscando evidencia..."): r=s.tam_rag.preguntar(q)
            s.tam_chat.append((q,r)); st.rerun()
        except Exception: s.pop("tam_servidor",None); limpiar(); st.warning("Consulta interrumpida. Vuelve a conectar.")
if __name__=="__main__": mostrar()
