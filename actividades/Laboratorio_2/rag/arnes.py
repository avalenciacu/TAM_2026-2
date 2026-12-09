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
    # El modelo selecciona identificadores; Python copia la evidencia original.
    datos=[{"id":i,"texto":d.page_content} for i,d in enumerate(fragmentos)]
    try:
        salida=llm.invoke([("system",SKILL),("human",json.dumps({"pregunta":query,"fragmentos":datos},ensure_ascii=False))]).content
        ids=json.loads(salida)["ids"]
        if not isinstance(ids,list) or not 1<=len(ids)<=2: raise ValueError()
        if any(type(i) is not int or not 0<=i<len(fragmentos) for i in ids): raise ValueError()
        fuentes=[]
        for i in dict.fromkeys(ids):
            d=fragmentos[i]
            fuentes.append({"archivo":nombre,"pagina":d.metadata["page"]+1,"texto":normalizar(d.page_content)})
        return {"respuesta":"\n\n".join(f["texto"] for f in fuentes),"fuentes":fuentes,"aceptada":True}
    except (ValueError,KeyError,TypeError,AttributeError):
        return {"respuesta":RECHAZO,"fuentes":[],"aceptada":False}
