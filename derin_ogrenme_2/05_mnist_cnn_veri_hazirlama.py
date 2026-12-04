"""DERS 05 — MNIST verisinin CNN için hazırlanması. İlk seferde internet gerekir."""
from tensorflow import keras

(x_egitim, y_egitim), (x_test, y_test) = keras.datasets.mnist.load_data()
print("Ham eğitim görüntüleri:", x_egitim.shape)
print("İlk görüntünün etiketi:", y_egitim[0])
x_egitim = x_egitim.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0
# (N,28,28) -> (N,28,28,1); 1, tek renk kanalıdır.
x_egitim = x_egitim[..., None]
x_test = x_test[..., None]
print("CNN'e uygun eğitim boyutu:", x_egitim.shape)
print("Değer aralığı:", x_egitim.min(), x_egitim.max())
