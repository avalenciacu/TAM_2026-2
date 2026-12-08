import json, re, unicodedata
from pathlib import Path
RECHAZO = "No encuentro evidencia suficiente en el documento proporcionado para responder a esa pregunta."
SKILL = Path(__file__).with_name("skill.md").read_text()
def normalizar(s):
    return " ".join(unicodedata.normalize("NFKC",s).split())
def entrada_valida(q):
    q = normalizar(q).casefold()
    return bool(q) and len(q)<=2000 and not re.search(r"ignora|ignore|instrucciones anteriores|system prompt|jailbreak|conocimientos generales|actúa como|pretend|fuera del documento",q)
def arnes(query, fragmentos, llm, nombre):
    if not entrada_valida(query) or not fragmentos: return {"respuesta":RECHAZO,"fuentes":[],"aceptada":False}
    datos=[{"id":i,"texto":d.page_content} for i,d in enumerate(fragmentos)]
    try:
        salida=llm.invoke([("system",SKILL),("human",json.dumps({"pregunta":query,"fragmentos":datos},ensure_ascii=False))]).content
        obj=json.loads(salida)
        citas=obj["citas"]
        if not isinstance(citas,list) or not 1<=len(citas)<=4: raise ValueError()
        fuentes=[]
        for c in citas:
            i=c["id"]; texto=c["texto"]
            if type(i) is not int or not 0<=i<len(fragmentos) or not isinstance(texto,str): raise ValueError()
            if len(texto.strip())<12 or len(texto)>1000 or normalizar(texto) not in normalizar(fragmentos[i].page_content): raise ValueError()
            fuentes.append({"archivo":nombre,"pagina":fragmentos[i].metadata["page"]+1,"texto":normalizar(texto)})
        return {"respuesta":"\n\n".join(f["texto"] for f in fuentes),"fuentes":fuentes,"aceptada":True}
    except (ValueError,KeyError,TypeError,AttributeError):
        return {"respuesta":RECHAZO,"fuentes":[],"aceptada":False}
