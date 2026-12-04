"""08 - MNIST için ilk tam Dense modelini eğitme."""
from tensorflow import keras
from tensorflow.keras import layers

keras.utils.set_random_seed(42)
(X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()
X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0
model = keras.Sequential([
    layers.Input(shape=(28, 28)),
    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.Dense(10, activation="softmax"),
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(X_train, y_train, epochs=3, batch_size=128, validation_split=0.1, verbose=2)
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"Test doğruluğu: %{accuracy * 100:.2f}")
