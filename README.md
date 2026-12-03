# Teoría de Aprendizaje de Máquina (TAM) — 2026-2

Repositorio académico de actividades, talleres, parciales y proyecto final del curso.

## Contenido

| Sección | Material |
| --- | --- |
| [Actividades](actividades/) | [Cuaderno integrado de Jupyter](actividades/cuaderno_integrado_tam.ipynb) |
| [Parciales](parciales/) | [Parcial 1: solución manuscrita](parciales/parcial_01/solucion_manuscrita.pdf) — regresión, RKHS, MMD y Pearson |
| [Talleres](talleres/) | Taller 1: archivo original incompleto, pendiente de reemplazo |
| [Proyecto final](proyecto_final/) | Sigil Recognition: reconocimiento de símbolos dibujados a mano |

## Proyecto final

- [Versión 2](proyecto_final/v2/): versión más reciente del repositorio, con cinco clases, preprocesamiento de imágenes y rechazo mediante umbral y margen de puntuación.
- [Versión 1](proyecto_final/v1/): implementación anterior conservada para documentar la evolución.

### Ejecutar la aplicación V2

Desde la raíz, con Python 3.11 y un entorno virtual activo:

```bash
pip install -r proyecto_final/v2/requirements.txt
streamlit run proyecto_final/v2/app.py
```

El modelo Keras incluido debe permanecer junto a `app.py`. El script `entrenamiento.py` utiliza HASYv2 y está preparado para Google Colab; requiere también pandas, scikit-learn y matplotlib. Las puntuaciones softmax no garantizan aciertos.

## Organización

Nombres en minúsculas, sin espacios y con guiones bajos. Se conservan las versiones diferenciadas del proyecto y el historial de Git.
