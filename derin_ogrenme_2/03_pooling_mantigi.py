"""DERS 03 — Max Pooling ile boyut azaltma."""
import numpy as np

harita = np.array([[1, 5, 2, 4], [8, 3, 6, 0],
                   [9, 2, 1, 7], [4, 6, 3, 5]])
sonuc = np.zeros((2, 2), dtype=int)
for i in range(2):
    for j in range(2):
        bolge = harita[i*2:i*2+2, j*2:j*2+2]
        sonuc[i, j] = bolge.max()
print("Özellik haritası:\n", harita)
print("2x2 MaxPooling sonucu:\n", sonuc)
print("Pooling, önemli yüksek değerleri koruyarak boyutu küçültür.")
