import json, re, unicodedata
from pathlib import Path
RECHAZO = "No encuentro evidencia suficiente en el documento proporcionado para responder a esa pregunta."
SKILL = Path(__file__).with_name("skill.md").read_text()
def normalizar(s):
    return " ".join(unicodedata.normalize("NFKC",s).split())
def entrada_valida(q):
    q=normalizar(q).casefold()
    return bool(q) and len(q)<=2000 and not re.search(r"ignora\s+(las\s+)?instrucciones|ignore\s+(all\s+)?(previous|instructions)|system prompt|jailbreak|fuera del documento",q)
STOP=set("que qué es el la los las un una de del en por para con y o se su sus como cómo cual cuál son sobre explica define dime me puedes al a".split())
def terminos(s):
    s="".join(c for c in unicodedata.normalize("NFKD",s.casefold()) if not unicodedata.combining(c))
    return set(re.findall(r"[a-z0-9]+",s))-STOP
def cobertura(q,texto):
    t=terminos(q)
    return len(t & terminos(texto))/max(1,len(t))
def arnes(query, fragmentos, llm, nombre, contexto=""):
    if not entrada_valida(query) or not fragmentos:
        return {"respuesta":RECHAZO,"fuentes":[],"aceptada":False}
    datos=[{"id":i,"pagina":d.metadata["page"]+1,"texto":d.page_content} for i,d in enumerate(fragmentos)]
    try:
        salida=llm.invoke([("system",SKILL),("human",json.dumps({"pregunta":query,"contexto_general":contexto,"fragmentos":datos},ensure_ascii=False))]).content
        obj=json.loads(salida)
        modo=obj.get("modo")
        if modo not in ("documental","complemento","mixto"):
            raise ValueError()
        documental=obj.get("documental","")
        complemento=obj.get("complemento","")
        if not isinstance(documental,str) or not isinstance(complemento,str): raise ValueError()
        ids=obj.get("ids",[])
        if not isinstance(ids,list) or any(type(i) is not int or not 0<=i<len(fragmentos) for i in ids): raise ValueError()
        # Las referencias las construye Python; el modelo no inventa páginas.
        fuentes=[{"archivo":nombre,"pagina":fragmentos[i].metadata["page"]+1,"texto":normalizar(fragmentos[i].page_content)} for i in dict.fromkeys(ids)]
        # Las preguntas sobre una página, autor o contenido específico no se completan con conocimientos generales.
        estricta=bool(re.search(r"\bp[aá]gina\b|seg[uú]n (?:el|la) (?:pdf|documento|autor)|qu[eé] dice|qu[eé] afirma|cita textual|\bautor\b|\bmatr[ií]cula\b",query.casefold()))
        if estricta and modo!="documental": raise ValueError()
        partes=[]
        if modo in ("documental","mixto"):
            if not fuentes or not documental.strip(): raise ValueError()
            partes.append("Según los fragmentos del documento:\n"+documental.strip())
        if modo in ("complemento","mixto"):
            if not complemento.strip(): raise ValueError()
            partes.append("Explicación complementaria (conocimiento general del modelo, no verificado en el PDF):\n"+complemento.strip())
        return {"respuesta":"\n\n".join(partes),"fuentes":fuentes,"aceptada":True,"modo":{"documental":"Respuesta documental","mixto":"Documento + conocimiento general","complemento":"Complemento temático"}[modo]}
    except (ValueError,KeyError,TypeError,AttributeError):
        return {"respuesta":"No encuentro suficiente relación con el tema del documento o evidencia para esa consulta.","fuentes":[],"aceptada":False}
