"""15 - Mini proje: Breast Cancer verisiyle YSA sınıflandırması."""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras

keras.utils.set_random_seed(42)
veri = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    veri.data, veri.target, test_size=0.2, random_state=42, stratify=veri.target)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
model = keras.Sequential([keras.Input(shape=(X_train.shape[1],)),
    keras.layers.Dense(16, activation="relu"),
    keras.layers.Dense(8, activation="relu"),
    keras.layers.Dense(1, activation="sigmoid")])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.fit(X_train, y_train, epochs=60, batch_size=16, verbose=0)
olasilik = model.predict(X_test, verbose=0).ravel()
tahmin = (olasilik >= 0.5).astype(int)
print("Test accuracy:", model.evaluate(X_test, y_test, verbose=0)[1])
print("Karışıklık matrisi:\n", confusion_matrix(y_test, tahmin))
print(classification_report(y_test, tahmin, target_names=veri.target_names))
print("Eğitim amaçlı bir modeldir; klinik karar için kullanılmaz.")
