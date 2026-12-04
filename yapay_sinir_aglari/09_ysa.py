"""09 - İki katmanlı ağda ileri yayılımı NumPy ile hesaplama."""
import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# 2 girdi -> 3 gizli nöron -> 1 çıktı nöronu
x = np.array([0.7, 0.2])
W1 = np.array([[0.2, -0.1, 0.4], [0.5, 0.3, -0.2]])
b1 = np.array([0.1, 0.0, -0.1])
W2 = np.array([[0.6], [-0.4], [0.3]])
b2 = np.array([0.2])

gizli = sigmoid(x @ W1 + b1)
cikti = sigmoid(gizli @ W2 + b2)
print("Girdi:", x)
print("Gizli katman çıkışları:", np.round(gizli, 3))
print("Son katman çıkışı:", round(float(cikti[0]), 3))
# Bu sadece ileri yayılım örneğidir, ağırlıklar öğrenilmedi.
