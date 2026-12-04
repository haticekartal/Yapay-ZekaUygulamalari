"""DERS 14 — LSTM ile sinüs dalgasında bir sonraki değer tahmini."""
import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers

keras.utils.set_random_seed(42)
t = np.linspace(0, 20 * np.pi, 650)
seri = np.sin(t).astype("float32")
pencere = 12
X = np.array([seri[i:i+pencere] for i in range(len(seri)-pencere)])
y = np.array([seri[i+pencere] for i in range(len(seri)-pencere)])
X = X[..., None]
ayrim = int(len(X)*0.8)  # zaman serisinde karıştırmadan böl.
model = keras.Sequential([layers.Input((pencere, 1)), layers.LSTM(16), layers.Dense(1)])
model.compile(optimizer="adam", loss="mse")
model.fit(X[:ayrim], y[:ayrim], epochs=15, batch_size=32, verbose=0,
          validation_data=(X[ayrim:], y[ayrim:]), shuffle=False)
tahmin = model.predict(X[ayrim:], verbose=0).flatten()
plt.plot(y[ayrim:ayrim+80], label="Gerçek")
plt.plot(tahmin[:80], label="LSTM tahmini")
plt.title("Zaman serisinde tahmin")
plt.legend()
plt.show()
