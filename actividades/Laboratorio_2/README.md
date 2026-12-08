# Laboratorio 2 — TAM 2026-II
Cinco secciones con ocho modelos Keras entrenados y RAG documental. No se reentrenan los modelos en la aplicación.

## Streamlit Community Cloud
Repositorio: avalenciacu/TAM_2026-2; rama main; archivo principal: actividades/Laboratorio_2/app.py. Selecciona Python 3.11 o 3.12 en Advanced settings. Las dependencias están junto al archivo principal.

## Ubuntu
Desde esta carpeta: python -m venv .venv; source .venv/bin/activate; pip install -r requirements.txt; streamlit run app.py.
Para RAG: bash rag/instalar_ollama.sh y bash rag/iniciar_ollama.sh. En ejecución local usa http://localhost:11434.
En Cloud, localhost apunta a la máquina de Cloud, no al usuario. Usa un túnel HTTPS autenticado autorizado: configura OLLAMA_ALLOWED_URLS y, si corresponde, OLLAMA_REMOTE_TOKEN mediante Secrets. No publiques Ollama sin autenticación. Las direcciones remotas no son arbitrarias; deben autorizarse. Solo usa servidores de confianza: reciben el texto del PDF y las consultas.
No se requiere Ollama para las primeras cuatro secciones. El arnés devuelve citas verificadas literalmente, no garantiza relevancia semántica perfecta. Los PDF no se guardan en GitHub.

Los modelos y los recursos originales extraídos están en modelos/ y rag/. Las curvas históricas de entrenamiento no estaban en el ZIP; las métricas mostradas se calculan en inferencia. 
