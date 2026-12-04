"""13 - Dropout katmanı kullanarak düzenlileştirme."""
from tensorflow import keras

model = keras.Sequential([
    keras.Input(shape=(4,)),
    keras.layers.Dense(32, activation="relu"),
    keras.layers.Dropout(0.2),  # Eğitim sırasında bazı bağlantı çıktılarını rastgele sıfırlar
    keras.layers.Dense(16, activation="relu"),
    keras.layers.Dense(3, activation="softmax")
])
model.summary()
print("Dropout sadece eğitim sırasında etkindir; tek başına başarıyı garanti etmez.")
