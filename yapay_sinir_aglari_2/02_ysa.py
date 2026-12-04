"""02 - NumPy ile iki katmanlı ileri yayılımı adım adım hesaplama."""
import numpy as np

x = np.array([2.0, 1.0])  # İki giriş
W1 = np.array([[0.2, -0.1], [0.4, 0.3]])
b1 = np.array([0.1, 0.2])
W2 = np.array([[0.5], [-0.2]])
b2 = np.array([0.1])

relu = lambda z: np.maximum(0, z)
sigmoid = lambda z: 1 / (1 + np.exp(-z))

gizli_toplam = x @ W1 + b1
gizli_cikti = relu(gizli_toplam)
cikis = sigmoid(gizli_cikti @ W2 + b2)
print("Gizli katmanın ağırlıklı toplamı:", gizli_toplam)
print("Gizli katmanın çıktısı:", gizli_cikti)
print("Ağın son çıktısı:", cikis)
