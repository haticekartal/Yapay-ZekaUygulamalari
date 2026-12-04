"""DERS 10 — Dropout ve EarlyStopping ile aşırı öğrenmeyi azaltma."""
from tensorflow import keras
from tensorflow.keras import layers

keras.utils.set_random_seed(42)
(x, y), _ = keras.datasets.mnist.load_data()
x, y = x[:5000].astype("float32")[..., None] / 255, y[:5000]
model = keras.Sequential([layers.Input((28, 28, 1)), layers.Conv2D(16, 3, activation="relu"),
                          layers.MaxPooling2D(), layers.Flatten(), layers.Dense(64, activation="relu"),
                          layers.Dropout(0.3), layers.Dense(10, activation="softmax")])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
durdur = keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
gecmis = model.fit(x, y, epochs=12, batch_size=64, validation_split=0.2,
                   callbacks=[durdur], verbose=2)
print("Gerçekleşen epoch sayısı:", len(gecmis.history["loss"]))
