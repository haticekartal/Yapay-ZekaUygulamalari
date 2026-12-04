"""05 - Loss, optimizer ve metriklerin model eğitimindeki görevleri."""
import numpy as np
from tensorflow import keras

keras.utils.set_random_seed(42)
X = np.linspace(-1, 1, 100, dtype="float32").reshape(-1, 1)
y = (2 * X + 1).astype("float32")  # Regresyon: sayısal değer tahmini
model = keras.Sequential([keras.Input(shape=(1,)), keras.layers.Dense(1)])
model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.1),
              loss="mse", metrics=["mae"])
sonuc = model.fit(X, y, epochs=50, verbose=0)
print("İlk kayıp:", round(sonuc.history["loss"][0], 4))
print("Son kayıp:", round(sonuc.history["loss"][-1], 4))
print("Tahmin (x=0.5):", model.predict(np.array([[0.5]], dtype="float32"), verbose=0)[0, 0])
