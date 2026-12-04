"""01 - Derin öğrenmenin temeli: tek nöron ve aktivasyon (NumPy)."""
import numpy as np

# Bir öğrencinin çalışma saati ve tekrar sayısı
x = np.array([3.0, 2.0])
w = np.array([0.6, 0.4])  # Öğrenilecek ağırlıkların örnek değerleri
bias = 0.5
z = np.dot(x, w) + bias
relu = max(0.0, z)
print("Girdiler:", x)
print("Ağırlıklı toplam:", z)
print("ReLU sonrası nöron çıktısı:", relu)
