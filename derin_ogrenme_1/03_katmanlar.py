"""03 - Dense katmanlarla basit bir derin öğrenme mimarisi kurma."""
from tensorflow import keras
from tensorflow.keras import layers

# 4 özellik -> 16 nöron -> 8 nöron -> 3 sınıf
model = keras.Sequential([
    layers.Input(shape=(4,)),
    layers.Dense(16, activation="relu"),
    layers.Dense(8, activation="relu"),
    layers.Dense(3, activation="softmax"),
])
model.summary()  # Eğitim henüz yapılmadı
