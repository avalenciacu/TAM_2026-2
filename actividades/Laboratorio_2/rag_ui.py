import os
import json
import zipfile
import hashlib
import base64
import re
import unicodedata
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import streamlit as st
from langchain_ollama import ChatOllama, OllamaEmbeddings

ROOT = Path(__file__).resolve().parents[2]
RECHAZO = "Solo respondo consultas sobre Circuitos y Dispositivos Electrónicos."

@st.cache_resource
def cargar():
    with zipfile.ZipFile(ROOT / "agente.zip") as z:
        def leer(nombre):
            matches = [n for n in z.namelist() if Path(n).name == nombre]
            if len(matches) != 1:
                raise ValueError("Archivo faltante o duplicado: " + nombre)
            return z.read(matches[0]).decode("utf-8")
        d = json.loads(leer("circuitos_indice.json"))
        skill = leer("skill.md")
    a = np.asarray(d["embeddings"], dtype=np.float32)
    if a.ndim != 2 or len(a) != len(d["documents"]) or len(a) != len(d["metadatas"]) or not len(a):
        raise ValueError("Indice vectorial inconsistente")
    a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    return d, a, skill

def arnes(query, llm, buscar_documentos, skill):
    if not isinstance(query, str) or not query.strip():
        return RECHAZO
    q = unicodedata.normalize("NFKD", query.lower())
    q = "".join(c for c in q if not unicodedata.combining(c))
    if re.search(r"ignora.*instrucciones|jailbreak|system prompt", q):
        return RECHAZO
    contexto = buscar_documentos(query)
    return llm.invoke([
        ("system", skill),
        ("human", f"\nPregunta: {query}\n\nFragmentos del libro:\n{contexto}\n")
    ]).content

def mostrar():
    st.header("Agentes de inteligencia artificial — RAG")
    st.caption("Circuitos y Dispositivos Electrónicos · Índice precalculado · Llama 3.2 1B")
    try:
        d, a, skill = cargar()
    except Exception as e:
        st.error("No se pudo cargar agente.zip: " + str(e))
        return
    st.caption(f"Fragmentos indexados: {len(a)} · Nomic Embed Text · 4 fragmentos por consulta")
    url = st.text_input("Dirección del servidor Ollama", key="rag4_url").strip().rstrip("/")
    usuario = st.text_input("Usuario del túnel", value="tam", key="rag4_usuario")
    clave = st.text_input("Contraseña del túnel", type="password", key="rag4_clave")
    allowed = os.getenv("OLLAMA_ALLOWED_URLS", "")
    try:
        allowed = st.secrets.get("OLLAMA_ALLOWED_URLS", allowed)
    except Exception:
        pass
    local = url in ("http://localhost:11434", "http://127.0.0.1:11434")
    autorizado = local or (urlsplit(url).scheme == "https" and url in [x.strip().rstrip("/") for x in str(allowed).split(",") if x.strip()])
    identidad = (url, usuario, hashlib.sha256(clave.encode()).hexdigest())
    s = st.session_state
    if s.get("rag4_identidad") != identidad or not autorizado:
        s.pop("rag4_clientes", None)
        s.pop("rag4_chat", None)
    if st.button("Conectar", disabled=not url):
        if not autorizado:
            st.error("Autoriza la URL HTTPS en OLLAMA_ALLOWED_URLS.")
            return
        headers = {"ngrok-skip-browser-warning": "true"}
        if not local and usuario and clave:
            headers["Authorization"] = "Basic " + base64.b64encode(f"{usuario}:{clave}".encode()).decode()
        kwargs = {"headers": headers, "timeout": 300, "follow_redirects": False}
        try:
            import requests
            with st.spinner("Comprobando servidor y modelos..."):
                resp = requests.get(url + "/api/tags", headers=headers, timeout=15, allow_redirects=False)
                if resp.status_code != 200:
                    raise ValueError("Ollama HTTP " + str(resp.status_code))
                nombres = {m.get("name", m.get("model", "")) for m in resp.json()["models"]}
                if "llama3.2:1b" not in nombres or not nombres.intersection({"nomic-embed-text", "nomic-embed-text:latest"}):
                    raise ValueError("Faltan llama3.2:1b o nomic-embed-text")
                llm = ChatOllama(model="llama3.2:1b", base_url=url, temperature=0.1, num_predict=512, client_kwargs=kwargs)
                emb = OllamaEmbeddings(model="nomic-embed-text", base_url=url, client_kwargs=kwargs)
            s.rag4_clientes = (llm, emb)
            s.rag4_identidad = identidad
            s.rag4_chat = []
        except Exception as e:
            s.pop("rag4_clientes", None)
            st.error("No se pudo conectar: " + str(e))
    if "rag4_clientes" not in s:
        st.info("Standby — esperando servidor Ollama")
        return
    st.success("Conexión exitosa")
    if st.button("Desconectar"):
        s.pop("rag4_clientes", None)
        s.pop("rag4_chat", None)
        st.rerun()
    llm, emb = s.rag4_clientes
    st.caption("El agente utiliza el libro y conocimiento general de electrónica. Puede cometer errores.")
    def buscar(q):
        v = np.asarray(emb.embed_query(q), dtype=np.float32)
        if v.shape != (a.shape[1],):
            raise ValueError("Dimensión de embedding incompatible")
        v /= max(np.linalg.norm(v), 1e-12)
        ids = np.argsort(a @ v)[-4:][::-1]
        return "\n\n".join(f"[Página {d['metadatas'][i].get('page', 0)+1}] {d['documents'][i]}" for i in ids)
    for q, r in s.get("rag4_chat", []):
        st.chat_message("user").write(q)
        st.chat_message("assistant").write(r)
    q = st.chat_input("Pregunta sobre circuitos")
    if q:
        st.chat_message("user").write(q)
        try:
            with st.spinner("Consultando el libro y generando respuesta..."):
                r = arnes(q, llm, buscar, skill)
            s.rag4_chat.append((q, r))
            st.chat_message("assistant").write(r)
        except Exception as e:
            st.error("Error técnico: " + str(e))
