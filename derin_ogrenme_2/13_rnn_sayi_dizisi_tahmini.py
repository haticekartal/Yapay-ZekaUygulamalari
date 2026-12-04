"""DERS 13 — SimpleRNN: sonraki sayıyı tahmin etme (sentetik veri)."""
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

keras.utils.set_random_seed(42)
# Dizi: 0,1,2,...; her örnekte 5 sayıdan sonrakini öğren.
X = np.array([np.arange(i, i+5) for i in range(100)], dtype="float32") / 100
y = np.array([i+5 for i in range(100)], dtype="float32") / 100
X = X[..., None]
model = keras.Sequential([layers.Input((5, 1)), layers.SimpleRNN(16), layers.Dense(1)])
model.compile(optimizer=keras.optimizers.Adam(0.01), loss="mse")
model.fit(X, y, epochs=40, batch_size=16, verbose=0)
yeni = np.array([[[0.20], [0.21], [0.22], [0.23], [0.24]]], dtype="float32")
tahmin = float(model.predict(yeni, verbose=0)[0, 0]) * 100
print("20, 21, 22, 23, 24 sonrasında beklenen sayı: 25")
print("RNN tahmini:", round(tahmin, 2))
print("Not: Küçük ağlarda tahmin tam 25 çıkmak zorunda değildir.")
