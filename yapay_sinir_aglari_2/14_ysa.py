"""14 - Eğitilmiş modeli ve ölçekleyiciyi kaydetme/yükleme."""
from pathlib import Path
import joblib
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras

keras.utils.set_random_seed(42)
klasor = Path(__file__).resolve().parent / "kaydedilen_modeller"
klasor.mkdir(exist_ok=True)
iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(iris.data, iris.target,
    test_size=0.2, stratify=iris.target, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
model = keras.Sequential([keras.Input(shape=(4,)), keras.layers.Dense(12, activation="relu"),
                          keras.layers.Dense(3, activation="softmax")])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(X_train, y_train, epochs=100, verbose=0)
model.save(klasor / "iris_ysa.keras")
joblib.dump(scaler, klasor / "iris_scaler.joblib")
yuklenen = keras.models.load_model(klasor / "iris_ysa.keras")
yeni = np.array([[5.1, 3.5, 1.4, 0.2]])
yeni = scaler.transform(yeni)
olasiliklar = yuklenen.predict(yeni, verbose=0)[0]
print("Tahmin edilen tür:", iris.target_names[np.argmax(olasiliklar)])
print("Sınıf olasılıkları:", olasiliklar)
