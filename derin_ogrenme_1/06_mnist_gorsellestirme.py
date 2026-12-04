"""06 - MNIST içindeki ilk 9 görüntüyü gösterme."""
from tensorflow import keras
import matplotlib.pyplot as plt

(X_train, y_train), _ = keras.datasets.mnist.load_data()
fig, axes = plt.subplots(3, 3, figsize=(7, 7))
for i, ax in enumerate(axes.flat):
    ax.imshow(X_train[i], cmap="gray")
    ax.set_title(f"Etiket: {y_train[i]}")
    ax.axis("off")
plt.suptitle("MNIST veri setinden örnekler")
plt.tight_layout()
plt.show()
