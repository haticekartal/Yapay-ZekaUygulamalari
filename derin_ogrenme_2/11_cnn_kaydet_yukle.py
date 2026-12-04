"""DERS 11 — CNN modelini .keras biçiminde kaydetme ve geri yükleme."""
from pathlib import Path
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

keras.utils.set_random_seed(42)
(x, y), (x_test, _) = keras.datasets.mnist.load_data()
x = x[:5000].astype("float32")[..., None] / 255
x_test = x_test[:3].astype("float32")[..., None] / 255
model = keras.Sequential([layers.Input((28, 28, 1)), layers.Conv2D(8, 3, activation="relu"),
                          layers.MaxPooling2D(), layers.Flatten(), layers.Dense(10, activation="softmax")])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(x, y[:5000], epochs=2, verbose=2)
yol = Path(__file__).resolve().parent / "cnn_rakam_modeli.keras"
model.save(yol)
yuklenen = keras.models.load_model(yol)
print("Model kaydedildi:", yol)
print("Tahmin edilen rakamlar:", np.argmax(yuklenen.predict(x_test, verbose=0), axis=1))
