"""07 - Learning rate değişince öğrenme nasıl etkileniyor?"""
import matplotlib.pyplot as plt
import numpy as np
from tensorflow import keras

X = np.linspace(-1, 1, 100, dtype="float32").reshape(-1, 1)
y = (3 * X - 0.5).astype("float32")
for oran in [0.001, 0.05, 0.2]:
    keras.utils.set_random_seed(42)  # Adil karşılaştırma
    model = keras.Sequential([keras.Input(shape=(1,)), keras.layers.Dense(1)])
    model.compile(optimizer=keras.optimizers.SGD(learning_rate=oran), loss="mse")
    gecmis = model.fit(X, y, epochs=30, verbose=0)
    plt.plot(gecmis.history["loss"], label="Öğrenme oranı=" + str(oran))
plt.xlabel("Epoch"); plt.ylabel("MSE kaybı"); plt.title("Learning rate karşılaştırması")
plt.legend(); plt.show()
