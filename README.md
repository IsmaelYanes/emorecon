# EmoRecon: Facial Emotion Recognition (PyTorch)

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%2C%20Learning-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**EmoRecon** es un proyecto de reconocimiento facial de emociones basado en una adaptación del conjunto de datos **FER2013**, implementado con **PyTorch** y utilizando aprendizaje por transferencia (**Transfer Learning**) con **ResNet18**.

---

## 📋 Características Principales

- **Reducción de Clases:** Adaptado para trabajar con **5 emociones** específicas (excluyendo disgusto y tristeza, correspondientes originalmente a las etiquetas 1 y 4).
- **Limpieza de Datos:** Eliminación previa de imágenes no aptas o ruidosas (imágenes completamente negras, iconos o muestras sin rostros claros).
- **Transfer Learning:** Aprovecha la arquitectura preentrenada `ResNet18` ajustando la capa totalmente conectada (`fc`) para la clasificación de 5 clases.
- **Rendimiento Sólido:** Alcanza una precisión de aproximadamente **~70%** en el conjunto de prueba (*Test*).

---

## 🗂️ Estructura del Dataset

El directorio de datos debe organizarse con la siguiente estructura (imágenes en escala de grises de 48x48 píxeles):

```text
ruta_de_data/
│
├── train/
│   ├── 0/
│   ├── 1/
│   ├── 2/
│   ├── 3/
│   └── 4/
│
├── val/
│   ├── 0/
│   ├── 1/
│   ├── 2/
│   ├── 3/
│   └── 4/
│
└── test/
    ├── 0/
    ├── 1/
    ├── 2/
    ├── 3/
    └── 4/
```

---

## ⚙️ Hiperparámetros y Configuración

- **Tamaño de Imagen:** $48 \times 48$ píxeles (convertidos a 3 canales para compatibilidad con ResNet18).
- **Tamaño de Lote (*Batch Size*):** 64
- **Épocas (*Epochs*):** 20
- **Tasa de Aprendizaje (*Learning Rate*):** $0.0004$
- **Optimizador:** Adam ($\beta_1 = 0.9, \beta_2 = 0.999$)
- **Planificador:** `LinearLR`
- **Semilla Aleatoria:** 42 (para reproducibilidad)

---

## 🚀 Requisitos e Instalación

Asegúrate de tener Python instalado junto con PyTorch y torchvision. Puedes instalarlos ejecutando:

```bash
pip install torch torchvision
```

---

## 💻 Uso

1. Configura la ruta de tu dataset en la variable `DATA_DIR` dentro de [emorecon.py](file:///C:/Users/fyqis/Desktop/emorecon/emorecon.py):
   ```python
   DATA_DIR = os.path.expanduser('tu/ruta/al/dataset')
   ```

2. Ejecuta el script de entrenamiento y evaluación:
   ```bash
   python emorecon.py
   ```

El script cargará automáticamente los conjuntos de datos, aplicará las transformaciones, entrenará el modelo con soporte para GPU (CUDA) si está disponible, y mostrará las métricas de pérdida (*Loss*) y precisión (*Accuracy*) por época, culminando con la evaluación final en el conjunto de prueba.

---

## 📊 Resultados

- **Precisión en Test (*Test Accuracy*):** ~70%
- **Pérdida en Test (*Test Loss*):** Monitoreada por época junto con validación cruzada.
