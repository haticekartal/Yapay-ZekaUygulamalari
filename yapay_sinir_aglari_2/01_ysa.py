"""01 - Çok katmanlı ağın katmanlarını tanıyalım (henüz eğitim yok)."""
from tensorflow import keras

model = keras.Sequential([
    keras.Input(shape=(4,)),  # 4 giriş özelliği
    keras.layers.Dense(6, activation="relu"),  # 6 gizli nöron
    keras.layers.Dense(3, activation="softmax")  # 3 sınıf
])
model.summary()
print("Bu aşamada yalnızca model mimarisini oluşturduk.")
