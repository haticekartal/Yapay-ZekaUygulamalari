"""08 - Perceptron'un AND örnekleriyle ağırlık öğrenmesi."""
import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([0, 0, 0, 1])
w = np.zeros(2)
bias = 0.0
ogrenme_orani = 0.2

def tahmin(x):
    return 1 if np.dot(x, w) + bias >= 0 else 0

for epoch in range(20):
    hata_sayisi = 0
    for x, hedef in zip(X, y):
        hata = hedef - tahmin(x)
        w += ogrenme_orani * hata * x
        bias += ogrenme_orani * hata
        hata_sayisi += abs(hata)
    print(f"Epoch {epoch + 1}: hata sayısı = {hata_sayisi}")
    if hata_sayisi == 0:
        break

print("Öğrenilen ağırlıklar:", w, "Bias:", round(bias, 2))
for x in X:
    print(f"{x.tolist()} => {tahmin(x)}")
