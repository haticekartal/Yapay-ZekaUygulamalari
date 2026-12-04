"""14 - MNIST modelinde tahmin ve karışıklık matrisi."""
import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

keras.utils.set_random_seed(42)
(X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()
X_train = X_train[:12000].astype("float32") / 255.0
X_test = X_test[:1000].astype("float32") / 255.0
y_train = y_train[:12000]
y_test = y_test[:1000]
model = keras.Sequential([layers.Input(shape=(28, 28)), layers.Flatten(), layers.Dense(64, activation="relu"), layers.Dense(10, activation="softmax")])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(X_train, y_train, epochs=3, batch_size=128, verbose=0)
predictions = np.argmax(model.predict(X_test, verbose=0), axis=1)
print("İlk 10 tahmin:", predictions[:10])
print("Gerçek etiketler:", y_test[:10])
print(classification_report(y_test, predictions, zero_division=0))
ConfusionMatrixDisplay.from_predictions(y_test, predictions, cmap="Blues")
plt.title("MNIST Karışıklık Matrisi")
plt.show()
