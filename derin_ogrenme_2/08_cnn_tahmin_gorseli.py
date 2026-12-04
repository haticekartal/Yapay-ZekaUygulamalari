"""DERS 08 — CNN ile test örnekleri üzerinde tahmin ve görselleştirme."""
import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers

keras.utils.set_random_seed(42)
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
x_train = x_train[:7000].astype("float32")[..., None] / 255
x_test = x_test[:6].astype("float32")[..., None] / 255
model = keras.Sequential([layers.Input((28, 28, 1)), layers.Conv2D(8, 3, activation="relu"),
                          layers.MaxPooling2D(), layers.Flatten(), layers.Dense(10, activation="softmax")])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(x_train, y_train[:7000], epochs=2, verbose=2)
tahminler = np.argmax(model.predict(x_test, verbose=0), axis=1)
fig, eksenler = plt.subplots(1, 6, figsize=(12, 3))
for i, ax in enumerate(eksenler):
    ax.imshow(x_test[i, :, :, 0], cmap="gray")
    ax.set_title(f"Gerçek: {y_test[i]}\nTahmin: {tahminler[i]}")
    ax.axis("off")
plt.tight_layout()
plt.show()
