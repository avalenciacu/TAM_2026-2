# Laboratorio TAM — Streamlit

Primera versión: actividades 1, 2 y 4. La actividad 3 permanece pendiente y su código anterior se conserva. Los cuadernos originales no se modifican.

## Despliegue en Streamlit Community Cloud
Repositorio: avalenciacu/TAM_2026-2. Rama: main. Archivo principal: actividades/app.py. Python 3.11. El archivo actividades/resultados.zip ya está en el repositorio: no lo descomprimas ni vuelvas a subir. La aplicación lee los cuatro modelos Keras y el ZIP anidado de RETIE directamente. Se usa Keras 3.13.2 para los modelos guardados con esa versión; no se reentrenan.
Las pruebas MNIST descargan el dataset cuando se solicita un ejemplo. Si no hay acceso a la descarga, se puede subir una imagen propia. La escala 0–255 respeta el cuaderno original. El ECM mostrado es el de la malla de visualización, no una métrica de test guardada en Colab.

## Actividad 4
El modo Explorar documento funciona sin Ollama: muestra los 165 fragmentos, el PDF original, el skill y búsqueda por palabras (no RAG). El modo RAG restringido necesita servidor Ollama accesible con nomic-embed-text y el modelo seleccionado. En Secrets, configura OLLAMA_URL y OLLAMA_TOKEN (si usa proxy Bearer). No expongas el puerto 11434 sin autenticación. Para uso local instala Ollama y descarga llama3.2:1b, qwen2.5:1.5b, deepseek-r1:1.5b y nomic-embed-text. Los vectores originales se reutilizan; la pregunta necesita un embedding nuevo. Para PDF nuevo se generan embeddings. El arnés es experimental y no garantiza respuestas correctas.
El backend web usa NumPy/API Ollama en lugar de ejecutar LangChain y Chroma; no ejecuta código arbitrario.

## Ejecución local
```sh
python -m pip install -r actividades/requirements.txt
streamlit run actividades/app.py
python -m unittest discover -s actividades/tests
```
