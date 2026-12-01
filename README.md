# Creatives KPIs

App Streamlit que recibe los tags de una pieza (formato JSON de Studio AI) y entrega:

- **Creatives KPIs**: valor esperado de Impact, Power, Message y Persuasion, con intervalo del 80%, percentil Kantar estimado y probabilidad de superar un umbral.
- **Composición** de la pieza por categoría de tags (audio, marca, producto, ritual de consumo, mensaje, personas, escena y formato), comparada con el histórico CCU y con la marca.
- **Evidencia estadística** por tag, alertas y fortalezas.
- **Simulador** de cambios y **plan de mejora** optimizado según el peso de cada pilar.
- **Benchmark**: tipicidad de la composición, piezas históricas más parecidas y mapa creativo (PCA).

## Estructura

```
app.py                     Interfaz Streamlit
entrenar_modelo.py         Reentrenamiento por línea de comandos (local o Colab)
core/
  config.py                Pilares, parámetros y paleta
  taxonomia.py             Categorías, etiquetas en español y reglas de negocio
  preprocesamiento.py      Limpieza y validación de tags (histórico y pieza nueva)
  estadistica.py           Lasso con controles, CV agrupada, estabilidad, post-double-selection
  entrenamiento.py         Construcción del artefacto del modelo
  motor.py                 Cálculos de la app (KPIs, contribuciones, plan, benchmark)
  graficos.py              Figuras Plotly
modelo/artefacto_modelo.json   Modelo entrenado (lo lee la app)
ejemplos/pieza_ejemplo.json    Pieza de ejemplo
tests/                     Pruebas (python -m pytest -q)
.streamlit/config.toml     Tema visual
```

## Despliegue en Streamlit Community Cloud

1. Crea un repositorio **privado** en GitHub y sube todo el contenido de esta carpeta (incluida `.streamlit/`). Desde la web de GitHub: *Add file > Upload files* y arrastra las carpetas.
2. En [share.streamlit.io](https://share.streamlit.io): *Create app*, elige el repositorio, la rama `main` y el archivo `app.py`.
3. Python 3.11 o superior. Las dependencias se instalan desde `requirements.txt`.

**Confidencialidad.** `modelo/artefacto_modelo.json` contiene el histórico de piezas (nombres, tags y resultados Kantar) que usan los benchmarks. Por eso el repositorio debe ser privado. Las planillas fuente (`*.xlsx`) quedan excluidas por `.gitignore`.

## Formato de entrada

Un objeto JSON con un campo por tag, como `ejemplos/pieza_ejemplo.json`. La app tolera:

- nombres con espacios sobrantes (`"Real_ human_present"`);
- campos faltantes (se asume ausencia o la mediana histórica, con aviso);
- niveles categóricos no vistos (se informan y no tienen efecto estimado);
- una lista de piezas (se analiza la primera).

`Brand` y `Video_length` alimentan los controles de marca y duración. El contexto del test (tipo de film, plataforma, metodología y año) se fija en la barra lateral.

## Reentrenar el modelo

**Desde la app:** barra lateral, *Modelo y actualización*: sube la base Kantar (hoja `Library`) y la planilla de tags (hojas `REGISTRO TAGEO KANTAR` y `REGISTRO SUTIDO AI`), presiona *Reentrenar* y descarga el nuevo `artefacto_modelo.json`. Reemplázalo en `modelo/` en GitHub para dejarlo fijo.

**Desde Colab o terminal:**

```bash
pip install -r requirements.txt
python entrenar_modelo.py --library Base_de_dato_10-11-2026_1.xlsx --tags plop123_1.xlsx
```

## Metodología resumida

- **Pilares**: puntaje Impact, índice Power, promedio de Message Check MS y Persuasion MS.
- **Controles no penalizados**: marca (marcas con menos de 7 piezas en `Otras`), log de la duración, film rough, Instagram, metodología distinta de Link y período.
- **Predicción**: Lasso con controles y CV agrupada por Job Number. Por pilar se usa el modelo más simple cuyo R² fuera de muestra está a menos de 0,01 del mejor (solo controles, Lasso 1-SE o Lasso mínimo). Con la base actual, Power y Message quedan con el modelo de marca y contexto, porque los tags no mejoran su predicción fuera de muestra.
- **Evidencia**: selección por estabilidad (500 submuestras; penalización igual a la mediana del óptimo en 10 particiones de CV) y post-double-selection con errores estándar agrupados. La *lente de evidencia* suma estos efectos.
- **Incertidumbre**: errores de predicción fuera de muestra; percentil Kantar estimado por regresión isotónica.

Los efectos son asociaciones condicionales estimadas con alrededor de 130 piezas: sirven para priorizar hipótesis creativas, no como garantía causal.
