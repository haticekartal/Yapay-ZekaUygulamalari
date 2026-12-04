"""08 - Batch size karşılaştırması."""
import numpy as np
from tensorflow import keras

X = np.linspace(-1, 1, 120, dtype="float32").reshape(-1, 1)
y = (2 * X + 0.25).astype("float32")
for batch in [8, 32, 120]:
    keras.utils.set_random_seed(42)
    model = keras.Sequential([keras.Input(shape=(1,)), keras.layers.Dense(1)])
    model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.05), loss="mse")
    sonuc = model.fit(X, y, epochs=30, batch_size=batch, verbose=0)
    print("Batch size:", batch, "son loss:", round(sonuc.history["loss"][-1], 5))
