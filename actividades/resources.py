"""Lectura de los resultados originales de Colab sin extraer rutas arbitrarias."""
from pathlib import Path
import io
import zipfile
import json
import numpy as np

NAMES = ("mnist_mlp", "mnist_cnn", "regresion_lineal", "regresion_coseno")
ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "resultados.zip"

def model_bytes(name, archive=ARCHIVE):
    if name not in NAMES:
        raise ValueError("Modelo desconocido")
    with zipfile.ZipFile(archive) as z:
        return z.read("resultados/" + name + ".keras")

def retie_resources(archive=ARCHIVE):
    with zipfile.ZipFile(archive) as z:
        raw = z.read("resultados/streamlit_seccion4.zip")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        index = json.loads(z.read("retie_dinamico.json"))
        info = json.loads(z.read("documento.json"))
        skill = z.read("skill.md").decode("utf-8")
        pdf_name = Path(info["archivo"]).name
        pdf = z.read("documentos/" + pdf_name)
    matrix = np.asarray(index["embeddings"], dtype=np.float32)
    docs, metas = index["documents"], index["metadatas"]
    if index["embedding_model"] != "nomic-embed-text" or matrix.shape != (len(docs), 768) or len(metas) != len(docs) or not len(docs) or not np.isfinite(matrix).all():
        raise ValueError("Índice RETIE incompatible")
    chunks = [{"name": Path(m.get("source", pdf_name)).name, "page": int(m.get("page", 0))+1, "text": d} for d,m in zip(docs,metas)]
    matrix /= np.maximum(np.linalg.norm(matrix,axis=1,keepdims=True),1e-12)
    return chunks,matrix,info,skill,pdf

def lexical_search(query, chunks, k=4):
    """Exploración sin LLM; no equivale a RAG semántico."""
    import re
    import unicodedata
    def tokens(s):
        s = unicodedata.normalize("NFKD", s.lower())
        s = "".join(c for c in s if not unicodedata.combining(c))
        return set(re.findall(r"[a-z0-9]{3,}",s)) - {"que","cual","como","del","las","los","una","para","por","con","sobre","esta","este","retie","establece"}
    q=tokens(query)
    if not q: return []
    scores=[len(q & tokens(c["text"])) for c in chunks]
    return [chunks[i] for i in sorted(range(len(chunks)),key=lambda i:scores[i],reverse=True)[:k] if scores[i]>0]
