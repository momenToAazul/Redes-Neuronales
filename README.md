# 🧠 Redes Neuronales — Proyecto MNIST

Este repositorio contiene el desarrollo del proyecto de la actividad **A3.2 Redes Neuronales**, donde se implementa, entrena y prueba una **red neuronal feedforward (densa)** para el reconocimiento de dígitos manuscritos utilizando el dataset **MNIST**, además de su integración con un script para **predicción en tiempo real** mediante cámara web.

---

## 📂 Contenido del repositorio

| Archivo | Descripción |
|----------|--------------|
| **A32_653602_notebook.ipynb** | Notebook principal con todo el proceso: preprocesamiento, construcción del modelo, entrenamiento y evaluación. |
| **modelo01.h5** | Modelo entrenado (red neuronal feedforward). |
| **real_time_prediction.py** | Script en Python para realizar predicciones en tiempo real con cámara web. |
| **28x28 (debug) ... .mp4** | Video donde se muestra la salida del preprocesamiento (imagen binarizada y redimensionada a 28×28 píxeles). |
| **Real-time prediction ... .mp4** | Video de la predicción en tiempo real. |
| **README.md** | Este archivo. |

---

## ⚙️ Descripción técnica

El proyecto implementa una red neuronal **Feedforward** con la siguiente arquitectura:

- Entrada: 28×28 píxeles (aplanada a 784 neuronas)
- Capa oculta 1: 128 neuronas, activación ReLU  
- Capa oculta 2: 64 neuronas, activación ReLU  
- Capa de salida: 10 neuronas, activación Softmax  
- Optimizador: Adam (learning_rate=0.0001)  
- Función de pérdida: *sparse_categorical_crossentropy*  
- Métrica: Accuracy  

---

## 🧩 Resultados

Durante el entrenamiento en el notebook (`A32_653602_notebook.ipynb`), el modelo alcanzó una **exactitud (accuracy)** de aproximadamente **78%** en el conjunto de validación.

En pruebas posteriores, al utilizar el modelo para predecir dígitos externos procesados (como los mostrados en el video *28x28 debug*), se observó que **el preprocesamiento funciona correctamente** —la imagen se limpia, se centra y se escala adecuadamente—, pero **el modelo tiende a clasificar todas las entradas como el dígito “8”**.

Esto sugiere que:
- El modelo requiere **más épocas de entrenamiento o regularización**, o  
- Que **la distribución de los datos de entrada externos** (contrastados con MNIST) afecta la generalización.

Aun así, se logró una ejecución estable y detección sin ruido, validando la integración completa del pipeline.

---

## 🎥 Predicción en tiempo real

El archivo `real_time_prediction.py` permite usar la **cámara web** para capturar la imagen, procesarla (binarización, centrado, escalado a 28×28) y predecir el dígito con el modelo entrenado.

Ejecución:
```bash
python real_time_prediction.py
