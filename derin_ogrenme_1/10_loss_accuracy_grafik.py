"""10 - Eğitim/validasyon loss ve accuracy grafiklerini çizme."""
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers

keras.utils.set_random_seed(42)
(X_train, y_train), _ = keras.datasets.mnist.load_data()
X_train = X_train[:10000].astype("float32") / 255.0  # Daha hızlı ders uygulaması
y_train = y_train[:10000]
model = keras.Sequential([layers.Input(shape=(28, 28)), layers.Flatten(), layers.Dense(64, activation="relu"), layers.Dense(10, activation="softmax")])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
history = model.fit(X_train, y_train, epochs=6, batch_size=128, validation_split=0.2, verbose=2)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(history.history["loss"], label="Eğitim")
axes[0].plot(history.history["val_loss"], label="Doğrulama")
axes[0].set_title("Loss")
axes[1].plot(history.history["accuracy"], label="Eğitim")
axes[1].plot(history.history["val_accuracy"], label="Doğrulama")
axes[1].set_title("Accuracy")
for ax in axes:
    ax.set_xlabel("Epoch")
    ax.legend()
    ax.grid(True)
plt.tight_layout()
plt.show()
