"""DERS 06 — MNIST üzerinde küçük CNN eğitimi ve test doğruluğu."""
from tensorflow import keras
from tensorflow.keras import layers

keras.utils.set_random_seed(42)
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
x_train = x_train.astype("float32")[..., None] / 255
x_test = x_test.astype("float32")[..., None] / 255
# Dersi hızlandırmak için 10.000 örnek; istersen bu satırı kaldır.
x_train, y_train = x_train[:10000], y_train[:10000]
model = keras.Sequential([
    layers.Input(shape=(28, 28, 1)),
    layers.Conv2D(16, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(32, activation="relu"),
    layers.Dense(10, activation="softmax")
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(x_train, y_train, epochs=3, batch_size=64, validation_split=0.1, verbose=2)
loss, accuracy = model.evaluate(x_test[:2000], y_test[:2000], verbose=0)
print("Test accuracy:", round(float(accuracy), 4))
