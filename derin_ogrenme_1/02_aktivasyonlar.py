"""02 - Sigmoid, ReLU ve tanh fonksiyonlarının karşılaştırılması."""
import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(-5, 5, 200)
sigmoid = 1 / (1 + np.exp(-x))
relu = np.maximum(0, x)
tanh = np.tanh(x)
plt.plot(x, sigmoid, label="Sigmoid")
plt.plot(x, relu, label="ReLU")
plt.plot(x, tanh, label="Tanh")
plt.title("Aktivasyon fonksiyonları")
plt.xlabel("Girdi")
plt.ylabel("Çıktı")
plt.ylim(-1.5, 5.5)
plt.legend()
plt.grid(True)
plt.show()
