"""10 - İlk Keras Sequential modeli ve model.summary()."""
from tensorflow import keras

model = keras.Sequential([
    keras.layers.Input(shape=(4,)),       # 4 özellik
    keras.layers.Dense(8, activation="relu"),
    keras.layers.Dense(3, activation="softmax")
])
model.summary()
# Model oluşturuldu ama henüz compile/fit ile eğitilmedi.
