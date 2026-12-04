"""03 - NumPy kullanarak yapay nöron hesabı."""
import numpy as np

girdiler = np.array([3.0, 2.0])
agirliklar = np.array([0.6, 0.4])
bias = 0.5

# dot: karşılıklı elemanları çarpıp sonuçları toplar.
z = np.dot(girdiler, agirliklar) + bias
print("Girdiler:", girdiler)
print("Ağırlıklar:", agirliklar)
print("Nöron sonucu:", z)









import numpy as np

# Girdi değerleri
x = np.array([3, 2])

# Ağırlık değerleri
w = np.array([0.5, 0.8])

# Bias değeri
b = 0.2

# Girdileri ağırlıklarla çarpıyoruz
carpim = x * w

# Çarpımları toplayıp bias ekliyoruz
z = np.sum(carpim) + b

print("Çarpım sonuçları:", carpim)
print("Z değeri:", round(z, 2))