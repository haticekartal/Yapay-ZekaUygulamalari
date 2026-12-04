"""DERS 15 — Mini proje: Fashion-MNIST kıyafet görsellerini CNN ile sınıflandırma."""
import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

keras.utils.set_random_seed(42)
isimler = ["Tişört", "Pantolon", "Kazak", "Elbise", "Mont", "Sandalet", "Gömlek", "Spor ayakkabı", "Çanta", "Bot"]
(x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()
x_train = x_train[:12000].astype("float32")[..., None] / 255
x_test = x_test[:2000].astype("float32")[..., None] / 255
y_train, y_test = y_train[:12000], y_test[:2000]
model = keras.Sequential([layers.Input((28, 28, 1)), layers.Conv2D(16, 3, activation="relu"),
                          layers.MaxPooling2D(), layers.Conv2D(32, 3, activation="relu"),
                          layers.MaxPooling2D(), layers.Flatten(), layers.Dense(32, activation="relu"),
                          layers.Dense(10, activation="softmax")])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(x_train, y_train, epochs=4, batch_size=64, validation_split=0.1, verbose=2)
loss, basari = model.evaluate(x_test, y_test, verbose=0)
print("Test doğruluğu:", round(float(basari), 4))
tahmin = np.argmax(model.predict(x_test, verbose=0), axis=1)
print(classification_report(y_test, tahmin, target_names=isimler, zero_division=0))
ConfusionMatrixDisplay.from_predictions(y_test, tahmin, display_labels=list(range(10)), cmap="Blues")
plt.title("Fashion-MNIST karışıklık matrisi (etiketler 0-9)")
plt.tight_layout()
plt.show()
