"""DERS 07 — Eğitim/doğrulama accuracy ve loss eğrileri."""
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers

keras.utils.set_random_seed(42)
(x, y), _ = keras.datasets.mnist.load_data()
x, y = x[:6000].astype("float32")[..., None] / 255, y[:6000]
model = keras.Sequential([layers.Input((28, 28, 1)), layers.Conv2D(8, 3, activation="relu"),
                          layers.MaxPooling2D(), layers.Flatten(),
                          layers.Dense(10, activation="softmax")])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
gecmis = model.fit(x, y, epochs=4, validation_split=0.2, verbose=2)
for metrik in ("accuracy", "loss"):
    plt.figure()
    plt.plot(gecmis.history[metrik], label="Eğitim")
    plt.plot(gecmis.history["val_" + metrik], label="Doğrulama")
    plt.xlabel("Epoch")
    plt.ylabel(metrik)
    plt.title("CNN: " + metrik)
    plt.legend()
    plt.grid(True)
    plt.show()
