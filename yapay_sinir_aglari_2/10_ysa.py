"""10 - Iris için çok katmanlı yapay sinir ağı eğitme ve test etme."""
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from tensorflow import keras
import numpy as np

keras.utils.set_random_seed(42)
iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, stratify=iris.target, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
model = keras.Sequential([keras.Input(shape=(4,)),
    keras.layers.Dense(16, activation="relu"),
    keras.layers.Dense(8, activation="relu"),
    keras.layers.Dense(3, activation="softmax")])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(X_train, y_train, epochs=100, batch_size=16, verbose=0)
olasilik = model.predict(X_test, verbose=0)
tahmin = np.argmax(olasilik, axis=1)
print("Test accuracy:", model.evaluate(X_test, y_test, verbose=0)[1])
print(classification_report(y_test, tahmin, target_names=iris.target_names))
