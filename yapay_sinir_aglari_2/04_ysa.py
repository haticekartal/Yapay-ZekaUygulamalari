"""04 - Keras ile ilk ikili sınıflandırma modeli (hazır küçük veri)."""
import numpy as np
from tensorflow import keras

keras.utils.set_random_seed(42)
# [çalışma saati, tekrar sayısı] -> [başarı (0/1)]
X = np.array([[0, 0], [1, 0], [1, 1], [2, 0], [2, 1],
              [3, 1], [3, 2], [4, 1], [4, 2], [5, 2]], dtype="float32")
y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype="float32")
X = X / 5  # Basit ölçeklendirme
model = keras.Sequential([
    keras.Input(shape=(2,)),
    keras.layers.Dense(8, activation="relu"),
    keras.layers.Dense(1, activation="sigmoid")
])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.fit(X, y, epochs=100, verbose=0)
print("Tahmini olasılıklar:", model.predict(np.array([[3/5, 2/5]], dtype="float32"), verbose=0))
print("Not: 10 örnek eğitim mantığını göstermek içindir, güvenilir tahmin için yeterli değildir.")
