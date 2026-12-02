# Sigil Recognition V3
Aplicación unificada de los dos modelos existentes (no son entrenamientos nuevos).
- V1: Fuego △, Agua ∼, Tierra ◇, Aire ϟ, Otros.
- V2: Fuego △, Agua ∼, Tierra ○, Aire ×, Otros.

## Streamlit Community Cloud
Repositorio: avalenciacu/TAM_2026-2; rama main; archivo principal Proyecto_final_V3/app.py; Python 3.11 (o 3.12). Las dependencias están junto al archivo principal. No entrenar en Streamlit.
## Local
Desde la raíz del repositorio:
```sh
python -m pip install -r Proyecto_final_V3/requirements.txt
python -m streamlit run Proyecto_final_V3/app.py
```
## Colab
Los cuadernos notebooks/entrenar_v1.ipynb y notebooks/entrenar_v2.ipynb reproducen los entrenamientos originales. Ejecutar todas las celdas y reemplazar models/v1.keras o models/v2.keras según corresponda. No es necesario volver a entrenar para intentar abrir la app. No subir el dataset HASYv2.
## Pruebas
`python -m pip install pytest` y `python -m pytest Proyecto_final_V3/tests`.
La compatibilidad real de los modelos y el despliegue deben verificarse en ejecución. Los umbrales son provisionales. La comparación de predicciones no es una comparación de precisión porque los vocabularios difieren.
