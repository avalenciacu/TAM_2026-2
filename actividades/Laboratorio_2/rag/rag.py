import uuid, tempfile, time
import httpx
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from modelo import CONFIG
from arnes import arnes, entrada_valida, RECHAZO, terminos, cobertura
class RAG:
    def __init__(self, servidor, contenido, nombre, progreso=None):
        if not contenido.startswith(b"%PDF-") or len(contenido)>25*1024*1024: raise ValueError("PDF inválido o superior a 25 MB")
        self.servidor=servidor; self.nombre=Path(nombre).name
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"documento.pdf"; p.write_bytes(contenido)
            docs=PyPDFLoader(str(p)).load()
        docs=[d for d in docs if d.page_content.strip()]
        if not docs: raise ValueError("El PDF no contiene texto extraíble")
        self.docs=docs
        self.split_docs=RecursiveCharacterTextSplitter(chunk_size=CONFIG["chunk_size"],chunk_overlap=CONFIG["chunk_overlap"]).split_documents(docs)
        total=len(self.split_docs)
        if progreso: progreso(0,total)
        self.db=Chroma(embedding_function=servidor.embeddings(),collection_name="tam_"+uuid.uuid4().hex)
        try:
            for inicio in range(0,total,8):
                lote=self.split_docs[inicio:inicio+8]
                ids=[str(i) for i in range(inicio,inicio+len(lote))]
                for intento in range(3):
                    try:
                        self.db.add_documents(lote,ids=ids)
                        break
                    except (httpx.TimeoutException,httpx.TransportError):
                        if intento==2: raise
                        time.sleep(2**intento)
                if progreso: progreso(inicio+len(lote),total)
        except Exception:
            self.cerrar()
            raise
    def buscar(self,query):
        # Recuperación híbrida: significado y coincidencia de términos técnicos.
        sem=self.db.similarity_search(query,k=min(6,len(self.split_docs)))
        lexical=sorted(self.split_docs,key=lambda d:cobertura(query,d.page_content),reverse=True)
        candidatos=[]
        for d in lexical[:2]+sem:
            if d not in candidatos: candidatos.append(d)
        return candidatos[:4]
    def preguntar(self,query, progreso=None):
        if not entrada_valida(query): return {"respuesta":RECHAZO,"fuentes":[],"aceptada":False}
        if progreso: progreso("Recuperando fragmentos relevantes...")
        t=time.monotonic()
        docs=self.buscar(query)
        recuperacion=time.monotonic()-t
        if progreso: progreso("Seleccionando evidencia con Llama...")
        t=time.monotonic()
        resultado=arnes(query,docs,self.servidor.llm(),self.nombre)
        resultado["tiempos"]={"recuperacion":recuperacion,"seleccion":time.monotonic()-t}
        return resultado
    def cerrar(self): self.db.delete_collection()
