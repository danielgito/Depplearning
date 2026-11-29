# Follow Up 6 · Large Language Models

Entrega experimental basada en los archivos originales subidos a este repositorio, disponibles en el commit `2ac4381`. El ZIP adjunto superó el límite de transferencia de 32 MiB del entorno, por lo que su contenido sigue sin verificar. Las cuatro [copias de notebooks](notebooks) conservan las 56 celdas originales y añaden una sección al final. Los scripts generan la evidencia en [resultados](resultados).

| Punto | Estado |
|---|---|
| 1. Películas | Código preparado para Universal Sentence Encoder y TF-IDF. Pendientes el CSV y el notebook del profesor. |
| 2. Medicare | Se verificó que el notebook proporciona 13 preguntas. La inferencia hospedada requiere `HF_TOKEN`. También hace falta el corpus original de respuestas para recuperar respuestas. |
| 3. Traducción | Prueba CPU ejecutada con T5-small y `eng.csv`, con 64, 128 y 256 pares de entrenamiento. Los tamaños de 10.000, 20.000 y 30.000 quedan preparados. |
| 4. OWL-ViT | Ejecutado con `panorama.jpg` y cinco pares de términos equivalentes. El notebook original referencia `panorama2.jpg`. La comparación se limita a la imagen disponible. |
| 5. CLIP | Código preparado para los cuatro modelos, tres pares de prompts y seis umbrales. Pendientes `Faces.zip` y etiquetas verificables. |
| Bonus | Pendiente. Los encoders DistilBERT, RoBERTa y ELECTRA requieren una arquitectura generativa adicional para traducir. |

## Evidencia de las corridas

### Traducción

| Pares de ajuste | BLEU | chrF | Coincidencia exacta |
|---:|---:|---:|---:|
| 0 | 0,59 | 14,27 | 0/48 |
| 64 | 0,62 | 13,69 | 0/48 |
| 128 | 1,55 | 16,96 | 0/48 |
| 256 | 1,80 | 15,88 | 0/48 |

Se tomó una sola traducción por entrada inglesa normalizada antes de separar conjuntos, con semilla 42 y 48 ejemplos en cada conjunto de validación y prueba. Se mantuvieron el checkpoint, la tasa de aprendizaje, el lote de ocho y una época. El mayor tamaño implica más actualizaciones. El mejor BLEU fue el de 256 pares y el mayor chrF fue el de 128. Para 128 pares, el intervalo bootstrap pareado del cambio en chrF frente al preentrenado fue de +0,49 a +5,07 puntos. Este intervalo cuantifica la variación de los 48 ejemplos evaluados con una sola semilla. La corrida pequeña queda como evidencia preliminar y el barrido de tamaños grandes sigue pendiente.

El notebook original antepone `summarize:` a pares de traducción. Aquí el ajuste usa el prefijo de traducción de T5 y las salidas de `summarize:` quedan como [muestra cualitativa](resultados/traduccion/summarize_cualitativo.csv), porque el CSV contiene traducciones, sin resúmenes de referencia. Se conservó la arquitectura T5-small con implementación PyTorch para ejecutar el ajuste en este entorno. [Métricas](resultados/traduccion/metricas.json) · [Predicciones](resultados/traduccion/predicciones.csv) · [Figura](resultados/traduccion/comparacion.png)

### Detección de objetos

En `panorama.jpg`, los cinco términos ingleses tuvieron un puntaje máximo superior al de su equivalente en español. Con umbral 0,10 hubo cajas para *window*, *car*, *building* y *tree*. Los cinco términos en español quedaron por debajo del umbral. OWL-ViT usa un codificador de texto con supervisión de pares imagen-texto y el cambio de idioma altera los embeddings del prompt. La evidencia de una imagen permite describir esta diferencia de puntaje, sin estimar exactitud ni extenderla al modelo en general. [Puntajes y coordenadas](resultados/panorama/detecciones.csv) · [Comparación](resultados/panorama/comparacion.png) · [Inglés](resultados/panorama/panorama_en.jpg) · [Español](resultados/panorama/panorama_es.jpg)

## Reproducción

Desde `Entrega_FollowUp6`, instala `requirements.txt`. Abre los notebooks dentro del repositorio clonado y ejecuta la sección adicional. Los datos se leen desde la carpeta original para las corridas de traducción y visión. Los pesos públicos se descargan al cargar cada modelo.

```bash
python traduccion.py --sizes 64 128 256 --holdout 48
python panorama.py
python figuras.py
```

Para el barrido completo usa una GPU en Colab y guarda los checkpoints en un directorio persistente. Cada corrida reescribe los CSV y JSON del ejercicio.

```bash
python traduccion.py --sizes 10000 20000 30000 --checkpoints /ruta/persistente
```

- **Medicare.** Exporta `HF_TOKEN` o habilítalo como secreto del notebook en Colab. Ejecuta `python medicare.py` para consultar el proveedor con las preguntas del original. Comparte `estado.json`, el ranking de preguntas y los embeddings si se generan.
- **Películas.** Instala `tensorflow`, `tensorflow-hub` y `tf-keras`. Con el CSV original, ejecuta `python peliculas.py --csv RUTA --field title` agregando `--query "Título exacto"` al menos cinco veces. Conserva `ranking.csv` y `embeddings_use.npz`.
- **CLIP.** Instala `git+https://github.com/openai/CLIP.git` y ejecuta `python clasificacion.py RUTA_IMÁGENES etiquetas_faces.csv`. El CSV debe contener `file,label`, con 0 para sin gafas y 1 para con gafas, derivados del corpus original o de anotación verificable. La métrica final se calcula con predicciones de pliegues que no participaron en la selección de su configuración. El CSV de todas las configuraciones tiene un propósito descriptivo.
