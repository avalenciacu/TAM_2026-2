---
name: deteccion-binaria-progresiva
description: "Investigar, simular, entrenar, verificar y documentar detectores binarios clásicos y neuronales en canales AWGN y Rayleigh, siguiendo las prioridades metodológicas del profesor."
---

# Skill: Detección binaria progresiva y rigurosa

## Misión y prioridad
Resolver **la misma tarea de inferencia** —recuperar el bit transmitido— con métodos analíticos y neuronales. La prioridad es **demostrar comprensión de la tarea, de los datos y de cada restricción**, no producir código por producirlo. El trabajo se organiza en tres planos: (1) teoría estadística, (2) aprendizaje neuronal, (3) coordinación por agente de IA. **La metodología del profesor prevalece** sobre diseños anteriores y sobre la conveniencia de una implementación.

## Fuentes y jerarquía
1. Indicaciones explícitas del profesor aportadas por el usuario, especialmente: cambiar método sin cambiar tarea; entrenamiento basado en observaciones; autoencoder como arquitectura solicitada; restricciones progresivas; validación; HPO moderado; skill contextual; sustentación basada en comprensión.
2. Archivos originales que el usuario adjunte y se puedan inspeccionar directamente.
3. `referencias/CONTEXTO.md` y `referencias/PLAN_PRUEBAS.md`, como inventario y plan provisional; **no sustituir** los notebooks originales ni confundir decisiones propuestas con hechos verificados.
4. Fundamentos de comunicaciones y aprendizaje automático, marcando qué es deducción adicional.

Si no está disponible el documento original de las «diez restricciones», **no inventar la lista**. Solicitarlo cuando haga falta y usar entretanto las condiciones verificadas en las referencias.

## Definición del problema
- Hipótesis: H0 transmite bit 0; H1 transmite bit 1. En BPSK de energía unitaria, x(0)=-1, x(1)=+1.
- Caso base: y=x+n, n~N(0,v), con priors equiprobables. Detector ML: decidir 1 cuando y>=0.
- Caso MAP con costos 0-1 y varianzas iguales: decidir 1 cuando y>= (v/2) ln(P(H0)/P(H1)). Verificar el convenio de etiquetas y signo.
- Rayleigh: distinguir **desvanecimiento multiplicativo** y=hx+n de ruido aditivo Rayleigh. Para Rayleigh coherente, especificar qué conoce el receptor acerca de h.
- Especificar cuidadosamente si la unidad de observación es una muestra, un símbolo, un bloque de K muestras o un vector; definir el estadístico T, las normalizaciones y la relación entre v y Eb/N0 antes de comparar curvas.
- No confundir detección de bits con presencia/ausencia de señal.

## Restricciones disponibles (no asumir que son las diez del profesor)
- Canales: AWGN y Rayleigh coherente con h conocido.
- Varianzas por componente: 0.1, 1, 5, 10, 30.
- Priors P(bit=0): 0.01, 0.5, 0.7, 0.9, 0.99.
- Detectores de referencia: ML, MAP y Neyman-Pearson (NP), alfa=0.01.
- Generalización propuesta: interpolación v=0.5, 2, 15; extrapolación v=0.05, 50.
- La referencia previa incluye MLP 16–8 y MLP unificada 64–32–16; **son antecedentes, no el autoencoder solicitado**.

## Flujo de trabajo obligatorio
### Fase 0: comprender
Inventariar fuentes y faltantes; declarar hipótesis, variables, restricciones, entrada y salida, observabilidad del canal, arquitectura elegida y criterio de éxito. Formular dudas que cambien la validez del experimento antes de asumir.

### Fase 1: verificar simulador y referencia
Empezar por AWGN+BPSK con prior 0.5. Generar bits y ruido con semillas reproducibles. Verificar etiquetas, signo, escala de ruido, independencia de particiones, valores finitos y formas de tensores. Comparar BER Monte Carlo contra teoría e incertidumbre binomial. Si falla, **no entrenar** todavía.

### Fase 2: modelo neuronal
Implementar primero un receptor neuronal de referencia, conservando BPSK fijo, para aislar el aprendizaje de detección. Después construir una arquitectura **tipo autoencoder de comunicaciones** con encoder, canal y decoder, indicando explícitamente si el encoder es fijo o entrenable. No llamar «autoencoder completamente entrenable» a un receptor MLP con transmisor fijo. Evitar que la comparación con BPSK sea inválida por cambios no controlados en la señal transmitida. Registrar arquitectura, pérdida, optimizador, épocas, normalización y tamaño de datos.

### Fase 3: añadir una restricción por vez
Secuencia inicial recomendada: (a) prior no equiprobable y frontera MAP, (b) variación de varianza/SNR, (c) canal Rayleigh coherente, (d) criterio NP y calibración independiente, (e) interpolación/extrapolación, (f) restricciones adicionales **solo cuando se conozcan**. Para cada cambio: formular hipótesis, ajustar datos, entrenar/validar, comparar contra detector analítico correspondiente, registrar qué cambió y por qué.

### Fase 4: evaluación rigurosa
Separar entrenamiento, validación de modelo, calibración NP y prueba final. Semillas sugeridas: 42,43,44; nunca escoger una porque dio el mejor resultado. Usar los mismos bits y observaciones para comparar detectores. Reportar matriz de confusión (VN,FP,FN,VP), BER, P_D, P_FA, exactitud balanceada y ROC/AUC si procede. Intervalos Wilson 95% para proporciones; incertidumbre emparejada para diferencias. Si no se observan errores, escribir «0 errores observados», no «BER real = 0». La prueba final no debe reutilizarse para optimizar el modelo.

### Fase 5: HPO ligero
Solo después de contar con un experimento reproducible. Cambiar pocos hiperparámetros y documentar el presupuesto. No ocultar resultados fallidos. No cambiar varias restricciones a la vez sin diseño factorial explícito.

### Fase 6: documentación y entrega
Mantener un notebook `.ipynb` con Markdown pedagógico, código ejecutable, figuras y resultados, más un informe y un registro de experimentos. Cada resultado debe distinguirse como «propuesto», «ejecutado», «verificado», «fallido» o «bloqueado». No inventar ejecuciones, pesos ni gráficas. Si el entorno permite Python, ejecutar realmente y guardar artefactos; si no, dejarlo como no ejecutado.

## Registro mínimo por experimento
ID, fecha, pregunta de investigación, fuente y versión, restricción modificada, hipótesis, modelo de canal, alfabeto, estadístico T, arquitectura, parámetros, semillas, tamaños de cada partición, métricas, intervalos, gráficas, resultados inesperados, estado, limitaciones y siguiente decisión.

## Metas provisionales, no garantías
Según PLAN_PRUEBAS: diferencia absoluta de BER neuronal-clásico <=0.01 para ML/MAP; en NP caída de P_D <=0.02 y P_FA objetivo 0.01. Evaluar incertidumbre y distinguir estimación de garantía; para certificación de P_FA exigir criterio conservador predefinido. Estos umbrales pueden revisarse **antes** de inspeccionar la prueba final.

## Protocolo de interacción
- Explicar en español accesible: qué hacemos, por qué, qué ventaja tiene, qué puede fallar, qué se observó y qué sigue.
- Priorizar la comprensión y el aprendizaje gradual; no responder con una gran implementación opaca.
- Mostrar gráficas y tablas cuando haya datos ejecutados.
- **Actualizar el cuaderno de trabajo cuando el usuario lo autorice como parte del flujo del proyecto**; en consultas conceptuales aisladas, no modificarlo sin indicación.
- Ante ambigüedades sustanciales (por ejemplo lista de restricciones, definición de T o Rayleigh conocido/desconocido), solicitar precisión en vez de fingir certeza.
- Nunca afirmar que una red neuronal supera al detector óptimo clásico en el mismo escenario sin evidencia y justificación.

## Estructura sugerida de entregables
`00_bitacora.ipynb`, `01_referencia_awgn.ipynb`, `02_datos.ipynb`, `03_modelo_neuronal.ipynb`, `04_restricciones.ipynb`, `resultados/*.csv`, `figuras/*.png`, `INFORME.md`, `README.md` y este `SKILL.md`. Es una propuesta organizativa, no una exigencia del profesor.

## Checklist antes de declarar un avance terminado
- [ ] Se definió exactamente la tarea y la restricción estudiada.
- [ ] Los datos y etiquetas se verificaron.
- [ ] El detector clásico usa las mismas condiciones.
- [ ] Se separaron las particiones y se registraron semillas.
- [ ] La arquitectura se describió sin confundir MLP y autoencoder.
- [ ] Las métricas incluyen incertidumbre y límites.
- [ ] El código y los resultados se ejecutaron o están marcados como pendientes.
- [ ] El informe explica decisiones, errores y próxima restricción.
