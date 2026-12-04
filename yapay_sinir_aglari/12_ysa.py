"""12 - Iris veri setinde Keras ile çok sınıflı sınıflandırma."""
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from tensorflow import keras

keras.utils.set_random_seed(42)
iris = load_iris()
X, y = iris.data, iris.target
X_egitim, X_test, y_egitim, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
# Ölçeklemeyi yalnızca eğitim verisine göre öğreniyoruz.
olcek = StandardScaler()
X_egitim = olcek.fit_transform(X_egitim)
X_test = olcek.transform(X_test)

model = keras.Sequential([
    keras.layers.Input(shape=(4,)),
    keras.layers.Dense(12, activation="relu"),
    keras.layers.Dense(8, activation="relu"),
    keras.layers.Dense(3, activation="softmax")
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(X_egitim, y_egitim, epochs=100, batch_size=16, verbose=0)

olasiliklar = model.predict(X_test, verbose=0)
tahminler = np.argmax(olasiliklar, axis=1)
print("Test doğruluğu:", round(accuracy_score(y_test, tahminler), 3))
print(classification_report(y_test, tahminler, target_names=iris.target_names))
