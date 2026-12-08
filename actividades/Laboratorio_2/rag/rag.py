import uuid, tempfile
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from modelo import CONFIG
from arnes import arnes, entrada_valida, RECHAZO
class RAG:
    def __init__(self, servidor, contenido, nombre):
        if not contenido.startswith(b"%PDF-") or len(contenido)>25*1024*1024: raise ValueError("PDF inválido o superior a 25 MB")
        self.servidor=servidor; self.nombre=Path(nombre).name
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"documento.pdf"; p.write_bytes(contenido)
            docs=PyPDFLoader(str(p)).load()
        docs=[d for d in docs if d.page_content.strip()]
        if not docs: raise ValueError("El PDF no contiene texto extraíble")
        self.docs=docs
        self.split_docs=RecursiveCharacterTextSplitter(chunk_size=CONFIG["chunk_size"],chunk_overlap=CONFIG["chunk_overlap"]).split_documents(docs)
        self.db=Chroma.from_documents(self.split_docs,servidor.embeddings(),collection_name="tam_"+uuid.uuid4().hex)
    def buscar(self,query):
        return self.db.similarity_search(query,k=min(CONFIG["k"],len(self.split_docs)))
    def preguntar(self,query):
        if not entrada_valida(query): return {"respuesta":RECHAZO,"fuentes":[],"aceptada":False}
        return arnes(query,self.buscar(query),self.servidor.llm(),self.nombre)
    def cerrar(self): self.db.delete_collection()
