"""07 - Görüntüleri 0-1 aralığına çekme ve Flatten mantığı."""
from tensorflow import keras

(X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()
X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0
print("Görüntü boyutu:", X_train[0].shape)  # (28, 28)
print("Düzleştirilmiş özellik sayısı:", X_train[0].reshape(-1).shape[0])
print("Normalize piksel aralığı:", X_train.min(), X_train.max())
