# Challenge 2 - Segmentación de Ventrículos Cardíacos con UNET

Notebook del Challenge 2 de la asignatura **Inteligencia Artificial 2** de la Universidad Industrial de Santander. El objetivo es segmentar ventrículos cardíacos en imágenes médicas utilizando la arquitectura UNET.

## Contexto del problema

La segmentación automatizada de ventrículos cardíacos es una tarea importante en el ámbito clínico. Poder identificar y delimitar los ventrículos del corazón de forma precisa sirve para cuantificar trastornos cardíacos, detectar enfermedades y apoyar el diagnóstico médico. Hacerlo de forma manual es lento y propenso a errores, por lo que automatizar este proceso con redes neuronales tiene un impacto directo en la práctica clínica.

El dataset utilizado es el **ACDC Heart Segmentation**, que contiene imágenes de resonancia magnética cardíaca con sus correspondientes máscaras de segmentación binarias.

## Enfoque

### Arquitectura UNET

Se implementa la red UNET desde cero usando TensorFlow/Keras:
- `conv2d_block` para los pares de convoluciones con batch normalization
- `get_unet` para la arquitectura completa (encoder + bottleneck + decoder con skip connections)

### Configuración del modelo

Después de varias pruebas con diferentes hiperparámetros, la configuración final del modelo fue:
- **64 filtros base** (se probaron 16, 32 y 64 — el mejor resultado fue con 64)
- **Dropout de 0.2** (mejor que 0.1 y 0.15 en las pruebas realizadas)
- **Batch normalization** activada
- **Loss**: Binary Crossentropy
- **Métrica de monitoreo**: BinaryIoU (Intersection over Union)
- **EarlyStopping** con paciencia de 10 épocas y restauración de mejores pesos
- **ReduceLROnPlateau** para reducir el learning rate cuando val_loss se estanca

### Evaluación

Se generan gráficas de la evolución del loss y del BinaryIoU durante el entrenamiento, y se visualizan las predicciones sobre muestras del conjunto de entrenamiento comparando imagen original, máscara real y máscara predicha.

### Predicción sobre test

Se cargan las 80 imágenes de test, se predicen las máscaras de segmentación, se binarizan con umbral 0.5 y se exportan como un array numpy de forma `(80, 128, 128)` para evaluación en Moodle.

## Dataset

- **ACDC Heart Segmentation** — Imágenes de resonancia magnética cardíaca (128x128, 3 canales, rango [0,1])
- Train: imágenes + máscaras binarias
- Test: 80 imágenes sin máscara (para evaluación ciega)

## Herramientas

- Python 3
- TensorFlow / Keras
- NumPy
- Matplotlib
- OpenCV
- Kaggle Notebooks (se usó la GPU de Kaggle por ser más potente que la de Colab)

## Cómo ejecutar

1. Abrir `challenge2-ia2.ipynb` en Kaggle o Google Colab
2. Configurar GPU
3. Ejecutar las celdas en orden

Si se ejecuta en Colab en lugar de Kaggle, hay que cambiar las rutas de los archivos como se indica al inicio del notebook. Los datasets se descargan automáticamente desde Google Drive.

---

Challenge de la asignatura Inteligencia Artificial 2 - Universidad Industrial de Santander.
