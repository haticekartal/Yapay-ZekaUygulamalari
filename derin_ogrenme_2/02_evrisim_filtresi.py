"""DERS 02 — Hazır CNN kullanmadan 2B evrişim (convolution) mantığı."""
import numpy as np

resim = np.array([[0, 0, 0, 0, 0],
                  [0, 1, 1, 1, 0],
                  [0, 1, 1, 1, 0],
                  [0, 1, 1, 1, 0],
                  [0, 0, 0, 0, 0]], dtype=float)
# Dikey kenarları vurgulayan 3x3 filtre.
filtre = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])
sonuc = np.zeros((3, 3))  # padding yok, stride=1: 5-3+1 = 3
for satir in range(3):
    for sutun in range(3):
        bolge = resim[satir:satir+3, sutun:sutun+3]
        sonuc[satir, sutun] = np.sum(bolge * filtre)
print("Başlangıç görüntüsü:\n", resim)
print("Filtre sonucu (özellik haritası):\n", sonuc)
