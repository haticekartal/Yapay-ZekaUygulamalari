"""11 - NumPy ile iki katmanlı ağda ileri yayılımı adım adım hesaplama."""
import numpy as np

x = np.array([[0.2, 0.8]])  # 1 örnek, 2 özellik
W1 = np.array([[0.5, -0.3, 0.7], [0.1, 0.8, -0.2]])
b1 = np.array([0.0, 0.1, 0.0])
W2 = np.array([[0.4], [0.2], [-0.5]])
b2 = np.array([0.1])
hidden = np.maximum(0, x @ W1 + b1)
output = 1 / (1 + np.exp(-(hidden @ W2 + b2)))
print("Gizli katman çıktısı:", hidden)
print("Son olasılık:", output.round(3))
