"""13 - Epoch, batch size ve eğitim kaybını grafik üzerinde izleme."""
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras

keras.utils.set_random_seed(42)
X, y = load_iris(return_X_y=True)
X_egitim, X_test, y_egitim, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
olcek = StandardScaler()
X_egitim = olcek.fit_transform(X_egitim)
X_test = olcek.transform(X_test)

model = keras.Sequential([
    keras.layers.Input(shape=(4,)),
    keras.layers.Dense(12, activation="relu"),
    keras.layers.Dense(3, activation="softmax")
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
gecmis = model.fit(X_egitim, y_egitim, epochs=60, batch_size=16,
                    validation_split=0.2, verbose=0)

print("Test sonuçları (kayıp, doğruluk):", model.evaluate(X_test, y_test, verbose=0))
plt.plot(gecmis.history["loss"], label="Eğitim kaybı")
plt.plot(gecmis.history["val_loss"], label="Doğrulama kaybı")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Modelin Öğrenme Süreci")
plt.legend()
plt.grid(True)
plt.show()
