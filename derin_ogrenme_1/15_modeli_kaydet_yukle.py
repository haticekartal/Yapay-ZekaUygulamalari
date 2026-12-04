"""15 - Eğitilmiş Keras modelini kaydetme ve yeniden kullanma."""
from pathlib import Path
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

keras.utils.set_random_seed(42)
(X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()
X_train = X_train[:10000].astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0
y_train = y_train[:10000]
model = keras.Sequential([layers.Input(shape=(28, 28)), layers.Flatten(), layers.Dense(64, activation="relu"), layers.Dense(10, activation="softmax")])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(X_train, y_train, epochs=2, batch_size=128, verbose=0)
path = Path(__file__).resolve().parent / "mnist_model.keras"
model.save(path)
loaded = keras.models.load_model(path)
probabilities = loaded.predict(X_test[:1], verbose=0)[0]
print("Model kaydedildi:", path)
print("Tahmin edilen rakam:", np.argmax(probabilities))
print("Gerçek rakam:", y_test[0])
