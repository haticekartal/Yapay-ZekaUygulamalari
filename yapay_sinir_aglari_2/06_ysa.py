"""06 - Epoch boyunca loss ve accuracy grafikleri (Iris)."""
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras

keras.utils.set_random_seed(42)
X, y = load_iris(return_X_y=True)
X_egitim, X_test, y_egitim, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(
    X_egitim, y_egitim, test_size=0.2, random_state=42, stratify=y_egitim)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)
model = keras.Sequential([keras.Input(shape=(4,)), keras.layers.Dense(12, activation="relu"),
                          keras.layers.Dense(3, activation="softmax")])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
history = model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=60, verbose=0)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(history.history["loss"], label="Eğitim")
ax[0].plot(history.history["val_loss"], label="Doğrulama")
ax[0].set_title("Kayıp (Loss)"); ax[0].legend()
ax[1].plot(history.history["accuracy"], label="Eğitim")
ax[1].plot(history.history["val_accuracy"], label="Doğrulama")
ax[1].set_title("Doğruluk (Accuracy)"); ax[1].legend()
plt.tight_layout(); plt.show()
print("Test başarımı:", model.evaluate(X_test, y_test, verbose=0))
