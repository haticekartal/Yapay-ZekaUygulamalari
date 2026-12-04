"""14 - Iris üzerinde yeni bir çiçeğe tahmin yaptırma."""
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras

keras.utils.set_random_seed(42)
iris = load_iris()
X_egitim, X_test, y_egitim, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=42, stratify=iris.target
)
olcek = StandardScaler()
X_egitim = olcek.fit_transform(X_egitim)

model = keras.Sequential([
    keras.layers.Input(shape=(4,)),
    keras.layers.Dense(12, activation="relu"),
    keras.layers.Dense(3, activation="softmax")
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(X_egitim, y_egitim, epochs=100, verbose=0)

# Özellik sırası: sepal uzunluk, sepal genişlik, petal uzunluk, petal genişlik (cm)
yeni_cicek = np.array([[5.1, 3.5, 1.4, 0.2]])
yeni_olcekli = olcek.transform(yeni_cicek)
olasiliklar = model.predict(yeni_olcekli, verbose=0)[0]
sonuc = int(np.argmax(olasiliklar))
print("Tahmin edilen Iris türü:", iris.target_names[sonuc])
print("Sınıf olasılıkları:", np.round(olasiliklar, 3))
