"""11 - Confusion matrix (karışıklık matrisi) görselleştirme."""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import ConfusionMatrixDisplay
from tensorflow import keras

keras.utils.set_random_seed(42)
iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(iris.data, iris.target,
    test_size=0.2, random_state=42, stratify=iris.target)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
model = keras.Sequential([keras.Input(shape=(4,)), keras.layers.Dense(12, activation="relu"),
                          keras.layers.Dense(3, activation="softmax")])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(X_train, y_train, epochs=80, verbose=0)
tahmin = np.argmax(model.predict(X_test, verbose=0), axis=1)
ConfusionMatrixDisplay.from_predictions(y_test, tahmin, display_labels=iris.target_names, cmap="Blues")
plt.title("Iris - Karışıklık Matrisi"); plt.tight_layout(); plt.show()
