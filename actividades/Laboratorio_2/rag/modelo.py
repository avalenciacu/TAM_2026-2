import json, os, ipaddress
from pathlib import Path
from urllib.parse import urlsplit
import requests
from langchain_ollama import ChatOllama, OllamaEmbeddings
CONFIG = json.loads(Path(__file__).with_name("config_rag.json").read_text())
def validar_url(url):
    url = url.strip().rstrip("/")
    if "://" not in url: url = "http://" + url
    p = urlsplit(url)
    if p.scheme not in ("http", "https") or not p.hostname or p.username or p.password or p.path or p.query or p.fragment:
        raise ValueError("Introduce una dirección base válida, sin credenciales ni rutas.")
    # Local por defecto; conexiones remotas requieren autorización del administrador.
    permitidos = {x.strip().rstrip("/") for x in os.getenv("OLLAMA_ALLOWED_URLS", "").split(",") if x.strip()}
    if url not in ("http://localhost:11434", "http://127.0.0.1:11434") and url not in permitidos:
        raise ValueError("Servidor remoto no autorizado. Configura OLLAMA_ALLOWED_URLS en el entorno de Streamlit.")
    return url
class Servidor:
    def __init__(self, url):
        self.url = validar_url(url)
        self.headers = {}
        token = os.getenv("OLLAMA_REMOTE_TOKEN")
        if token and self.url.startswith("https://"): self.headers["Authorization"] = "Bearer " + token
    def comprobar(self):
        r = requests.get(self.url + "/api/tags", headers=self.headers, timeout=10, allow_redirects=False)
        if r.status_code != 200: raise ConnectionError("Ollama no disponible")
        modelos = [m["name"] for m in r.json()["models"]]
        for nombre in (CONFIG["model"], CONFIG["embedding"]):
            if nombre not in modelos and nombre + ":latest" not in modelos: raise ValueError("Falta modelo: " + nombre)
        return modelos
    def llm(self):
        return ChatOllama(model=CONFIG["model"], base_url=self.url, temperature=CONFIG["temperature"], format="json", client_kwargs={"headers":self.headers,"timeout":120,"follow_redirects":False})
    def embeddings(self):
        return OllamaEmbeddings(model=CONFIG["embedding"], base_url=self.url, client_kwargs={"headers":self.headers,"timeout":120,"follow_redirects":False})
    def probar(self):
        modelos=self.comprobar()
        self.embeddings().embed_query("prueba")
        self.llm().invoke("Devuelve un objeto JSON vacío.")
        return modelos
