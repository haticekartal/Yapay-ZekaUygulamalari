"""DERS 09 — Data augmentation: aynı görüntüden farklı varyasyonlar."""
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers

(x_train, _), _ = keras.datasets.mnist.load_data()
resim = x_train[0].astype("float32")[None, ..., None] / 255
artirma = keras.Sequential([layers.RandomRotation(0.1), layers.RandomTranslation(0.1, 0.1)])
fig, eksenler = plt.subplots(1, 5, figsize=(11, 3))
for ax in eksenler:
    yeni = artirma(resim, training=True).numpy()[0, :, :, 0]
    ax.imshow(yeni, cmap="gray")
    ax.axis("off")
plt.suptitle("Aynı görüntünün artırılmış örnekleri")
plt.show()
