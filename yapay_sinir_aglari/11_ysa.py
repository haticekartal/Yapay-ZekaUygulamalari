"""11 - Basit öğrenci geçme örneği: Keras ile eğitim ve tahmin.

Veriler sadece eğitim amaçlı yapay olarak üretilmiştir.
"""
import numpy as np
from tensorflow import keras

keras.utils.set_random_seed(42)
# X: çalışma saati, soru çözme süresi (ölçeklenmiş örnek değerler)
X = np.array([
    [0.1, 0.1], [0.2, 0.3], [0.3, 0.2], [0.4, 0.4],
    [0.6, 0.6], [0.7, 0.8], [0.8, 0.7], [0.9, 0.9]
], dtype="float32")
y = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype="float32")

model = keras.Sequential([
    keras.layers.Input(shape=(2,)),
    keras.layers.Dense(8, activation="relu"),
    keras.layers.Dense(1, activation="sigmoid")
])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.fit(X, y, epochs=100, batch_size=4, verbose=0)

ornek = np.array([[0.85, 0.80]], dtype="float32")
olasılık = float(model.predict(ornek, verbose=0)[0, 0])
print(f"Örnek geçme olasılığı: %{olasılık * 100:.1f}")
print("Tahmin edilen sınıf:", int(olasılık >= 0.5))
# Küçük yapay veriyle elde edilen sonuç gerçek öğrenciler için geçerli değildir.
