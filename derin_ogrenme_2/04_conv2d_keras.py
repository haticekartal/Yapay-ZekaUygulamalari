"""DERS 04 — Keras Conv2D ve MaxPooling katmanları; henüz eğitim yok."""
from tensorflow import keras
from tensorflow.keras import layers

model = keras.Sequential([
    layers.Input(shape=(28, 28, 1)),  # gri tonlu 28x28 resim
    layers.Conv2D(8, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(10, activation="softmax"),
])
model.summary()
print("10 çıkış nöronu: 0-9 rakamlarının olasılıkları")
