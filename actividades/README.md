# Laboratorio TAM — Streamlit

Cuatro secciones del cuaderno integrado original. No se cambian los proyectos finales.

## Despliegue
En share.streamlit.io selecciona repositorio avalenciacu/TAM_2026-2, rama main, archivo actividades/app.py y Python 3.11. Los archivos de requisitos están en el mismo directorio. La app muestra avisos si faltan modelos. No entrena en la nube.

## Entrenamiento
Abre los cuadernos 01 y 02 desde GitHub en Colab, activa GPU si está disponible, ejecuta todas las celdas y extrae ambos ZIP. Sube los cuatro .keras y los cuatro .json a actividades/models. La escala de MNIST es 0–255 como en el original. Las métricas de prueba se guardan al entrenar. La CNN y MLP usan 30 épocas, regresiones 100. No se han generado pesos ni verificado precisión aún.

## Ollama
Para uso local instala Ollama desde https://ollama.com y ejecuta:
```sh
ollama pull llama3.2:1b
ollama pull qwen2.5:1.5b
ollama pull deepseek-r1:1.5b
ollama pull nomic-embed-text
```
Con Ollama activo, ejecuta desde la raíz:
```sh
python -m pip install -r actividades/requirements.txt
streamlit run actividades/app.py
```
En Streamlit Community Cloud, localhost no es el computador personal ni Colab. Necesitas un servidor Ollama externo con HTTPS y autenticación; en Secrets configura OLLAMA_URL y, si el proxy acepta Bearer, OLLAMA_TOKEN. No publiques el puerto 11434 sin autenticación. No subas pesos de Ollama al repo. Los cuadernos 03 y 04 prueban Ollama dentro de Colab, no ofrecen un endpoint permanente.

Sube los PDFs RETIE en la interfaz. El original menciona 2._Libro_1___Disposiciones_Generales.pdf y 4._Libro_3_-_Instalaciones.pdf, que no están adjuntos. Se extrae texto (no OCR), se divide en fragmentos de 1000 caracteres con solapamiento 150 y se recuperan 4 por similitud coseno. Se usa API Ollama y matrices NumPy en lugar de LangChain/Chroma para reducir dependencias. Agentic RAG requiere que el modelo soporte herramientas. El agente Pandas usa operaciones permitidas, no ejecución arbitraria. El arnés incorpora la pregunta real y devuelve la respuesta; es experimental.

## Pruebas
```sh
python -m unittest discover -s actividades/tests
```
No se ha realizado despliegue ni entrenamiento de extremo a extremo.

## Resultados recibidos
Los cuatro modelos .keras se recibieron y se probaron con Keras 3.13.2, backend Torch, fuera de Streamlit. Deben subirse a actividades/models; no es necesario reentrenarlos. No se recibieron JSON de métricas. Para la sección 4 se recibió un índice de 165 fragmentos, dimensión 768, y se añadió un lector en app.py; coloca el JSON en actividades/recursos/seccion_4/retie_dinamico.json y el PDF en su subcarpeta documentos. Queda pendiente subir binarios y el índice completo, recibir la sección 3 y probar el despliegue real.
