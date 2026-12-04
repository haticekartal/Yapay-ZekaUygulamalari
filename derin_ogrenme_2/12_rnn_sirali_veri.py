"""DERS 12 — RNN'e giriş: sıralı verinin biçimi."""
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

# 4 örnek, her birinde 5 zaman adımı ve her adımda 1 özellik.
X = np.array([[[1], [2], [3], [4], [5]],
              [[2], [3], [4], [5], [6]],
              [[3], [4], [5], [6], [7]],
              [[4], [5], [6], [7], [8]]], dtype="float32")
print("Sıralı verinin boyutu (örnek, zaman, özellik):", X.shape)
model = keras.Sequential([layers.Input((5, 1)), layers.SimpleRNN(8), layers.Dense(1)])
model.summary()
print("Eğitimsiz model çıktısı:", model.predict(X, verbose=0).flatten())
