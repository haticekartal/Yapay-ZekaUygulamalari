"""DERS 01 — Görüntüler sayılardan oluşur. TensorFlow gerekmez."""
import numpy as np
import matplotlib.pyplot as plt

# 8x8 boyutlu, siyah-beyaz basit bir desen.
gorsel = np.zeros((8, 8), dtype=np.uint8)
gorsel[2:6, 2:6] = 255
print("Görselin boyutu:", gorsel.shape)
print("Sol üst piksel:", gorsel[0, 0])
print("Orta piksel:", gorsel[3, 3])
plt.imshow(gorsel, cmap="gray", vmin=0, vmax=255)
plt.title("Piksellerden oluşan 8x8 görsel")
plt.colorbar(label="Piksel değeri")
plt.show()
