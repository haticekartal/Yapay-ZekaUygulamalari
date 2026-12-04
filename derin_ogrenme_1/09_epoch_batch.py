"""09 - Epoch ve batch size kavramını küçük bir örnekle keşfetme."""
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

keras.utils.set_random_seed(42)
rng = np.random.default_rng(42)
X = rng.normal(size=(400, 2)).astype("float32")
y = (X[:, 0] + X[:, 1] > 0).astype("float32")
model = keras.Sequential([layers.Input(shape=(2,)), layers.Dense(8, activation="relu"), layers.Dense(1, activation="sigmoid")])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
# 400 veri / batch_size 32 = her epoch yaklaşık 13 mini-batch
history = model.fit(X, y, epochs=5, batch_size=32, validation_split=0.2, verbose=2)
print("Epoch sayısı:", len(history.history["loss"]))
