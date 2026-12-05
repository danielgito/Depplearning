# Clasificación de células sanguíneas e interpretabilidad

**Estado de la corrida original.** La ejecución nueva del protocolo completo a 360 × 360 está pendiente porque el entorno de ejecución carece de GPU CUDA. Las métricas de Tesla T4 provienen del notebook recibido. Los pesos y mapas publicados en esta carpeta proceden de la ejecución exploratoria a 48 × 48 en CPU.

## Corrida original en GPU

[Notebook original](Clasificacion_celulas_interpretabilidad.ipynb). Conserva las salidas incluidas en el archivo recibido. La corrida previa usó una Tesla T4, imágenes de 360 × 360, semilla 0 y parada temprana. El entrenamiento duró 1 h 49 min. El archivo incluye evaluación en prueba y análisis de errores. Las celdas de interpretabilidad del original estaban sin ejecutar.

| Modelo | F1 macro en prueba | Exactitud en prueba | Errores de 2.562 |
| --- | ---: | ---: | ---: |
| CNN convencional | 0,9727 | 97,35 % | 68 |
| CNN + CBAM | 0,9614 | 96,17 % | 98 |
| CNN + Self-Attention | **0,9818** | **98,13 %** | **48** |
| CNN + Cross-Attention | 0,9730 | 97,27 % | 70 |

## Nueva ejecución en CPU

[Notebook ejecutado](Corrida_CPU.ipynb). Se usaron las 17.074 imágenes que quedaron tras la limpieza, una partición estratificada 70/15/15 con semilla 0, imágenes de 48 × 48 y tres épocas por arquitectura. El lote efectivo fue de 64 y el microlote de 16, con precisión FP32. Se eligió el checkpoint de cada modelo según el F1 macro en validación. Las métricas de esta ejecución corresponden a este protocolo reducido. La configuración y los pesos de 360 × 360 se necesitan para obtener mapas de interpretabilidad de la corrida original.

| Modelo | F1 macro en prueba | Exactitud en prueba | Errores de 2.562 |
| --- | ---: | ---: | ---: |
| CNN convencional | 0,8367 | 87,43 % | 322 |
| CNN + CBAM | 0,7826 | 82,67 % | 444 |
| CNN + Self-Attention | 0,8946 | 91,18 % | 226 |
| CNN + Cross-Attention | 0,8936 | 91,26 % | 224 |

### Atención uniforme

Se reemplazó la atención aprendida por atención uniforme en 128 imágenes de prueba. El cambio de pérdida es la media de la pérdida con atención uniforme menos la pérdida original. Un valor positivo indica que la intervención aumentó la pérdida media en la muestra.

| Modelo | Pérdida original | Pérdida uniforme | Cambio medio |
| --- | ---: | ---: | ---: |
| CNN + Cross-Attention | 0,2452 | 6,4708 | 6,2256 |
| CNN + CBAM | 0,4331 | 5,1428 | 4,7097 |
| CNN + Self-Attention | 0,2212 | 5,0652 | 4,8440 |

La corrida generó mapas Grad-CAM y mapas de atención para 16 imágenes, además de mapas de oclusión para dos ejemplos.

- [Métricas de prueba](resultados_cpu/tabla_comparativa.csv)
- [Pesos, predicciones, matrices de confusión y curvas](resultados_cpu/semilla_0)
- [Figuras y tablas de interpretabilidad](resultados_cpu/interpretabilidad_semilla_0)
- [ZIP de interpretabilidad](resultados_cpu/interpretabilidad_semilla_0.zip)

## Reproducción

Descarga y extrae el conjunto de imágenes en `dataset/` junto al notebook, o define `BLOOD_DATA_DIR` con la ruta de la carpeta extraída. Ejecuta todas las celdas de `Corrida_CPU.ipynb` desde esa ubicación. Se usaron Python 3.12, PyTorch 2.7.1 para CPU, NumPy, pandas, scikit-learn, Matplotlib, Pillow e IPython. El notebook guarda las versiones principales en `configuracion.json`.

Para ejecutar el protocolo original, usa el notebook original en Colab con GPU y suficiente disco para la caché de 6,19 GiB.

## Imágenes y licencia

Las imágenes proceden de *A dataset of microscopic peripheral blood cell images for development of automatic recognition systems* de Acevedo, Merino, Alférez, Molina, Boldú y Rodellar. Los ejemplos incluidos en las figuras se redimensionaron o recibieron superposiciones según el análisis. Las imágenes y sus adaptaciones se comparten bajo CC BY-SA 4.0. [Publicación original](https://doi.org/10.1016/j.dib.2020.105474) · [Conjunto en Kaggle](https://www.kaggle.com/datasets/unclesamulus/blood-cells-image-dataset) · [Licencia](https://creativecommons.org/licenses/by-sa/4.0/)
