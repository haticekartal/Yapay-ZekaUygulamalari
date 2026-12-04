"""05 - MNIST rakam görüntülerini yükleme ve inceleme."""
from tensorflow import keras

# İlk çalıştırmada MNIST internetten indirilebilir.
(X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()
print("Eğitim görüntüleri:", X_train.shape)
print("Test görüntüleri:", X_test.shape)
print("Piksel aralığı:", X_train.min(), "-", X_train.max())
print("İlk görüntünün etiketi:", y_train[0])
