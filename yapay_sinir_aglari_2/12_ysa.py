"""12 - EarlyStopping ile aşırı öğrenmeyi izleme."""
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras

keras.utils.set_random_seed(42)
X, y = load_iris(return_X_y=True)
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
model = keras.Sequential([keras.Input(shape=(4,)),
    keras.layers.Dense(32, activation="relu"), keras.layers.Dense(16, activation="relu"),
    keras.layers.Dense(3, activation="softmax")])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
durdur = keras.callbacks.EarlyStopping(monitor="val_loss", patience=12,
                                      restore_best_weights=True)
history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                    epochs=200, callbacks=[durdur], verbose=0)
print("Gerçekleşen epoch sayısı:", len(history.history["loss"]))
plt.plot(history.history["loss"], label="Eğitim loss")
plt.plot(history.history["val_loss"], label="Doğrulama loss")
plt.legend(); plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.show()
print("Not: Aynı veri doğrulama ve test amacıyla kullanılmamalıdır; bu örnek yalnızca EarlyStopping içindir.")
