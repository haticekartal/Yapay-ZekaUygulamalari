"""13 - İki öğrenme oranının eğitim kaybına etkisini görme."""
import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers

rng = np.random.default_rng(42)
X = rng.normal(size=(600, 2)).astype("float32")
y = (X[:, 0] > X[:, 1]).astype("float32")
for lr in [0.001, 0.05]:
    keras.utils.set_random_seed(42)
    model = keras.Sequential([layers.Input(shape=(2,)), layers.Dense(8, activation="relu"), layers.Dense(1, activation="sigmoid")])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr), loss="binary_crossentropy")
    history = model.fit(X, y, epochs=12, batch_size=32, verbose=0)
    plt.plot(history.history["loss"], label=f"Öğrenme oranı: {lr}")
plt.title("Öğrenme oranı ve eğitim kaybı")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.show()
