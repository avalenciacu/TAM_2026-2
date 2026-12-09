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
def arnes(query, fragmentos, llm, nombre):
    if not entrada_valida(query) or not fragmentos: return {"respuesta":RECHAZO,"fuentes":[],"aceptada":False}
    datos=[{"id":i,"texto":d.page_content} for i,d in enumerate(fragmentos)]
    try:
        salida=llm.invoke([("system",SKILL),("human",json.dumps({"pregunta":query,"fragmentos":datos},ensure_ascii=False))]).content
        obj=json.loads(salida)
        ids=obj.get("ids",[])
        respuesta=obj.get("respuesta","")
        if isinstance(ids,list) and 1<=len(ids)<=3 and all(type(i) is int and 0<=i<len(fragmentos) for i in ids) and isinstance(respuesta,str) and respuesta.strip():
            # No se aceptan citas inventadas: cada cita se comprueba contra su fragmento.
            citas=obj.get("citas",[])
            if isinstance(citas,list) and len(citas)>0 and all(isinstance(c,dict) and type(c.get("id")) is int and c["id"] in ids and isinstance(c.get("texto"),str) and len(normalizar(c["texto"]))>=12 and normalizar(c["texto"]) in normalizar(fragmentos[c["id"]].page_content) for c in citas):
                fuentes=[{"archivo":nombre,"pagina":fragmentos[c["id"]].metadata["page"]+1,"texto":normalizar(c["texto"])} for c in citas]
                if cobertura(query," ".join(f["texto"] for f in fuentes))>=0.5:
                    return {"respuesta":respuesta.strip(),"fuentes":fuentes,"aceptada":True,"modo":"Síntesis con citas verificadas"}
    except (ValueError,KeyError,TypeError,AttributeError):
        pass
    # Respaldo extractivo para definiciones sencillas: nunca inventa texto.
    t=terminos(query)
    definicion=bool(re.match(r"^\W*(?:qu[eé]\s+(?:es|son)|define|definici[oó]n\s+de|explica\s+(?:qu[eé]\s+es))\b",query.casefold()))
    if definicion and t:
        candidatos=[]
        for d in fragmentos:
            for linea in re.split(r"\n+|(?<=[.!?])\s+",d.page_content):
                linea=normalizar(linea)
                if len(linea)>=40 and cobertura(query,linea)==1:
                    candidatos.append((len(t & terminos(linea)),linea,d))
        if candidatos:
            _,texto,d=max(candidatos,key=lambda x:(x[0],min(len(x[1]),250)))
            return {"respuesta":texto,"fuentes":[{"archivo":nombre,"pagina":d.metadata["page"]+1,"texto":texto}],"aceptada":True,"modo":"Extracto documental por coincidencia léxica"}
    return {"respuesta":RECHAZO,"fuentes":[],"aceptada":False}
